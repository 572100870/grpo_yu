# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import operator
from typing import Any, Callable, Annotated

from .common import validate_hypotheses_items, format_validation_errors


def _call_openai_chat(
    client: Any,
    *,
    model: str,
    temperature: float,
    system: str,
    user: str,
) -> str:
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def generate_with_langgraph_reflection(
    *,
    client: Any,
    prompt: str,
    model: str,
    temperature: float,
    parse_json_array: Callable[[str], list[dict]],
    canon_fn: Callable[[str], str] | None,
    allowed_vars: set[str],
    target_y: str,
    expected_n: int,
    max_x: int,
    max_inter: int,
    max_conf: int,
    forbid_main: set[str],
    max_rounds: int = 3,
) -> tuple[list[dict], str, str]:
    """
    LangGraph backend:
    - generate once using the Step1 prompt
    - validate with Python
    - if invalid: ask the model to repair based on validator errors
    - loop for <= max_rounds

    Returns (items, final_raw_text, trace_text).
    """
    try:
        from langgraph.graph import StateGraph, START, END
        from typing_extensions import TypedDict
    except Exception as e:
        raise RuntimeError(
            "LangGraph 未安装。请先安装：pip install -U langgraph\n"
            f"原始错误: {type(e).__name__}: {e}"
        )

    class _S(TypedDict, total=False):
        prompt: str
        attempt: int
        raw: str
        items: list[dict]
        ok: bool
        errors: list[str]
        trace: Annotated[list[str], operator.add]

    def _validate(raw: str) -> tuple[list[dict], bool, list[str]]:
        try:
            items = parse_json_array(raw)
        except Exception as e:
            return [], False, [f"整体：JSON 解析失败：{type(e).__name__}: {e}"]
        ok, errs = validate_hypotheses_items(
            items,
            allowed_vars=allowed_vars,
            target_y=target_y,
            expected_n=expected_n,
            max_x=max_x,
            max_inter=max_inter,
            max_conf=max_conf,
            forbid_main=forbid_main,
            canon_fn=canon_fn,
            require_interaction=True,
        )
        return items, ok, errs

    def n_generate(state) -> dict:
        attempt = int(state.get("attempt") or 0) + 1
        raw = _call_openai_chat(
            client,
            model=model,
            temperature=temperature,
            system="你是严谨的科研助手，只输出要求的 JSON 数组，不要任何解释。",
            user=state["prompt"],
        )
        return {
            "attempt": attempt,
            "raw": raw,
            "trace": [f"=== LangGraph attempt {attempt}: generate ===\n{raw}\n"],
        }

    def n_validate(state) -> dict:
        raw = state.get("raw") or ""
        items, ok, errs = _validate(raw)
        blob = format_validation_errors(errs)
        return {
            "items": items,
            "ok": ok,
            "errors": errs,
            "trace": [f"=== LangGraph validate (ok={ok}) ===\n{blob}\n"],
        }

    def n_repair(state) -> dict:
        attempt = int(state.get("attempt") or 0) + 1
        raw = state.get("raw") or ""
        errs = state.get("errors") or []
        err_text = format_validation_errors(errs)
        repair_prompt = (
            "你需要把下面的候选假说 JSON 数组修复到完全满足约束。\n"
            "硬约束（必须满足）：\n"
            f"- 输出必须是 JSON 数组，长度必须为 {expected_n}。\n"
            f"- x 变量必须来自可用变量白名单（不要引入表外变量），且数量 <= {max_x}。\n"
            f"- 交互项必须至少 1 个，且只允许一阶 a:b，交互数量 <= {max_inter}。\n"
            f"- confounders 数量 <= {max_conf}。\n"
            f"- variables.y 必须是 '{target_y}'。\n"
            f"- 禁止变量不得作为 x 主效应或交互端点：{', '.join(sorted(forbid_main)) if forbid_main else '（无）'}。\n"
            "\nPython 校验错误如下（逐条修复）：\n"
            f"{err_text}\n\n"
            "候选输出（可能不合法）：\n"
            f"{raw}\n\n"
            "请只输出修复后的 JSON 数组（不要解释文字）。"
        )
        fixed = _call_openai_chat(
            client,
            model=model,
            temperature=max(0.1, float(temperature)),  # repair 更保守
            system="你是严格的 JSON 修复器。只输出 JSON 数组。",
            user=repair_prompt,
        )
        return {
            "attempt": attempt,
            "raw": fixed,
            "trace": [f"=== LangGraph attempt {attempt}: repair ===\n{fixed}\n"],
        }

    def _route_after_validate(state) -> str:
        ok = bool(state.get("ok"))
        attempt = int(state.get("attempt") or 0)
        if ok:
            return "end"
        if attempt >= max_rounds:
            return "end"
        return "repair"

    g = StateGraph(_S)
    g.add_node("generate", n_generate)
    g.add_node("validate", n_validate)
    g.add_node("repair", n_repair)

    g.add_edge(START, "generate")
    g.add_edge("generate", "validate")
    g.add_conditional_edges("validate", _route_after_validate, {"repair": "repair", "end": END})
    g.add_edge("repair", "validate")

    app = g.compile()
    out = app.invoke({"prompt": prompt, "attempt": 0, "trace": []})

    items = out.get("items") or []
    final_raw = (out.get("raw") or "").strip()
    trace = "\n".join(out.get("trace") or [])

    # Best-effort: if still invalid, at least return whatever we parsed last time.
    try:
        json.dumps(items, ensure_ascii=False)
    except Exception:
        items = []
    return items, final_raw, trace
