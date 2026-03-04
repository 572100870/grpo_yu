# -*- coding: utf-8 -*-
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from .common import validate_hypotheses_items, format_validation_errors


def _msg_text(m: Any) -> str:
    # AutoGen message objects typically have `.content`
    c = getattr(m, "content", None)
    if isinstance(c, str):
        return c.strip()
    if c is None:
        return str(m).strip()
    return str(c).strip()


def generate_with_autogen_agents(
    *,
    prompt: str,
    model: str,
    temperature: float,
    api_key: str,
    base_url: str,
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
    AutoGen backend (AgentChat):
    - Generator -> (Python validate) -> Critic -> Editor -> ... loop
    Returns (items, final_raw_text, trace_text).
    """
    try:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_ext.models.openai import OpenAIChatCompletionClient
        from autogen_core.models import ModelInfo
    except Exception as e:
        raise RuntimeError(
            "AutoGen 未安装。请先安装：\n"
            "  pip install -U \"autogen-agentchat\" \"autogen-ext[openai]\"\n"
            f"原始错误: {type(e).__name__}: {e}"
        )

    async def _run() -> tuple[list[dict], str, str]:
        trace_parts: list[str] = []

        # For OpenAI-compatible endpoints, explicitly pass model_info.
        model_info = ModelInfo(
            vision=False,
            function_calling=False,
            json_output=True,
            family="unknown",
            structured_output=False,
        )

        # Some versions accept temperature in ctor; keep it best-effort.
        mc_kwargs = dict(model=model, api_key=api_key, base_url=base_url, model_info=model_info)
        try:
            mc_kwargs["temperature"] = float(temperature)
            model_client = OpenAIChatCompletionClient(**mc_kwargs)
        except TypeError:
            model_client = OpenAIChatCompletionClient(
                model=model, api_key=api_key, base_url=base_url, model_info=model_info
            )

        generator = AssistantAgent(
            name="Generator",
            model_client=model_client,
            system_message="你是严谨的科研助理。你只输出用户要求的 JSON 数组，不要任何解释或 Markdown。",
        )
        critic = AssistantAgent(
            name="Critic",
            model_client=model_client,
            system_message=(
                "你是严格的审稿人 + JSON/schema 审查员。"
                "你只输出问题清单（bullet list），不要输出 JSON。"
            ),
        )
        editor = AssistantAgent(
            name="Editor",
            model_client=model_client,
            system_message="你是严格的 JSON 修复器。你只输出修复后的 JSON 数组，不要任何解释。",
        )

        raw = ""
        items: list[dict] = []
        errs: list[str] = []

        # Attempt 1: generate
        r1 = await generator.run(task=prompt)
        raw = _msg_text(r1.messages[-1]) if getattr(r1, "messages", None) else ""
        trace_parts.append("=== AutoGen attempt 1: generate ===\n" + raw + "\n")

        for attempt in range(1, max_rounds + 1):
            # validate
            try:
                items = parse_json_array(raw)
            except Exception as e:
                items = []
                ok = False
                errs = [f"整体：JSON 解析失败：{type(e).__name__}: {e}"]
            else:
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

            trace_parts.append(
                f"=== AutoGen validate (attempt {attempt}, ok={ok}) ===\n"
                + format_validation_errors(errs)
                + "\n"
            )

            if ok:
                break

            if attempt >= max_rounds:
                break

            err_text = format_validation_errors(errs)

            # critic
            critic_task = (
                "请作为审稿人，对候选假说 JSON 的问题进行逐条点评，并给出明确的修复指令。\n"
                "你必须覆盖这些硬约束：\n"
                f"- 输出必须是 JSON 数组，长度={expected_n}\n"
                f"- x 来自白名单，数量<={max_x}\n"
                f"- 至少 1 个交互项 a:b，交互数量<={max_inter}\n"
                f"- confounders 数量<={max_conf}\n"
                f"- y 必须是 '{target_y}'\n"
                f"- 禁止变量不得出现在 x/交互端点：{', '.join(sorted(forbid_main)) if forbid_main else '（无）'}\n\n"
                "Python 校验错误：\n"
                f"{err_text}\n\n"
                "候选输出：\n"
                f"{raw}\n\n"
                "请只输出 bullet list 问题清单（不要输出 JSON）。"
            )
            cr = await critic.run(task=critic_task)
            critique = _msg_text(cr.messages[-1]) if getattr(cr, "messages", None) else ""
            trace_parts.append(f"=== AutoGen critic (attempt {attempt}) ===\n{critique}\n")

            # editor
            edit_task = (
                "请根据以下审稿问题与 Python 校验错误，修复候选 JSON。\n"
                "要求：只输出修复后的 JSON 数组，不要解释文字。\n\n"
                "审稿问题：\n"
                f"{critique}\n\n"
                "Python 校验错误：\n"
                f"{err_text}\n\n"
                "候选输出：\n"
                f"{raw}\n"
            )
            er = await editor.run(task=edit_task)
            raw = _msg_text(er.messages[-1]) if getattr(er, "messages", None) else ""
            trace_parts.append(f"=== AutoGen attempt {attempt + 1}: edit ===\n{raw}\n")

        # Close client
        try:
            await model_client.close()
        except Exception:
            pass

        # Best-effort parse
        if not items and raw:
            try:
                items = parse_json_array(raw)
            except Exception:
                items = []

        trace = "\n".join(trace_parts)
        return items, raw, trace

    items, raw, trace = asyncio.run(_run())
    try:
        json.dumps(items, ensure_ascii=False)
    except Exception:
        items = []
    return items, raw, trace
