# -*- coding: utf-8 -*-
"""Shared helpers for Step1 alternative backends.

Goal: keep Step1's external contract unchanged (hypotheses.json schema/paths)
while allowing different "generation engines" to plug in.
"""

from __future__ import annotations

from typing import Callable, Iterable, Any


def _to_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        return str(x)
    except Exception:
        return ""


def _canon_list(xs: Iterable[Any], canon_fn: Callable[[str], str] | None) -> list[str]:
    out: list[str] = []
    for x in xs or []:
        s = _to_str(x).strip()
        if not s:
            continue
        out.append(canon_fn(s) if canon_fn else s)
    return out


def validate_hypotheses_items(
    items: Any,
    *,
    allowed_vars: set[str],
    target_y: str,
    expected_n: int | None,
    max_x: int,
    max_inter: int,
    max_conf: int,
    forbid_main: set[str] | None = None,
    canon_fn: Callable[[str], str] | None = None,
    spatiotemp_vars: tuple[str, ...] = ("year", "latitude", "longitude"),
    require_interaction: bool = True,
) -> tuple[bool, list[str]]:
    """
    Lightweight validator to support "generate -> (validate errors) -> repair" loops.

    Notes:
    - It is intentionally strict on structure and hard constraints (count, whitelist, complexity),
      but lenient on optional fields (scope/notes/id) because Step1's sanitizer will fill them.
    - If spatiotemp vars are not in allowed_vars (wide/multi mode may exclude them),
      the spatiotemp requirement is skipped.
    """
    errors: list[str] = []
    forbid_main = forbid_main or set()

    if not isinstance(items, list):
        return False, ["整体：输出不是 JSON 数组(list)。"]

    if expected_n is not None and len(items) != expected_n:
        errors.append(f"整体：期望输出 {expected_n} 条假说，但实际为 {len(items)} 条。")

    require_spatiotemp = any(v in allowed_vars for v in spatiotemp_vars)

    for idx, it in enumerate(items, start=1):
        tag = f"第{idx}条"
        if not isinstance(it, dict):
            errors.append(f"{tag}：不是 JSON 对象(dict)。")
            continue

        var = it.get("variables") or {}
        if not isinstance(var, dict):
            errors.append(f"{tag}：缺少 variables 对象。")
            continue

        y = var.get("y")
        if y is not None:
            y2 = canon_fn(_to_str(y).strip()) if canon_fn else _to_str(y).strip()
            if y2 and y2 != target_y:
                errors.append(f"{tag}：variables.y='{y2}' 与 target_y='{target_y}' 不一致。")

        x = var.get("x") or []
        if not isinstance(x, list):
            errors.append(f"{tag}：variables.x 不是数组。")
            continue

        x2 = _canon_list(x, canon_fn)
        if not x2:
            errors.append(f"{tag}：variables.x 为空。")
            continue

        # forbid_main: do not allow as main predictors
        bad_forbid = [v for v in x2 if v in forbid_main]
        if bad_forbid:
            errors.append(f"{tag}：x 包含禁止主效应变量：{', '.join(sorted(set(bad_forbid)))}。")

        # whitelist
        outside = [v for v in x2 if (v not in allowed_vars and v != target_y)]
        if outside:
            errors.append(f"{tag}：x 出现表外变量：{', '.join(sorted(set(outside)))}。")

        if len(x2) > max_x:
            errors.append(f"{tag}：x 变量数 {len(x2)} 超过上限 {max_x}。")

        if require_spatiotemp and not any(v in spatiotemp_vars for v in x2):
            errors.append(f"{tag}：缺少时空变量(可选其一：{', '.join(spatiotemp_vars)})。")

        conf = it.get("confounders") or []
        if conf is not None and not isinstance(conf, list):
            errors.append(f"{tag}：confounders 不是数组。")
            conf = []
        conf2 = _canon_list(conf, canon_fn)
        if len(conf2) > max_conf:
            errors.append(f"{tag}：confounders 数量 {len(conf2)} 超过上限 {max_conf}。")
        outside_conf = [v for v in conf2 if (v not in allowed_vars and v != target_y)]
        if outside_conf:
            errors.append(f"{tag}：confounders 出现表外变量：{', '.join(sorted(set(outside_conf)))}。")

        es = it.get("expected_sign") or {}
        if not isinstance(es, dict):
            errors.append(f"{tag}：expected_sign 不是对象。")
            es = {}

        inter_cnt = 0
        for k, s in es.items():
            kk = canon_fn(_to_str(k).strip()) if canon_fn else _to_str(k).strip()
            sv = _to_str(s).strip()
            if sv not in {"+", "-"}:
                errors.append(f"{tag}：expected_sign['{kk}']='{sv}' 非法（仅允许 + 或 -）。")
                continue
            if ":" in kk:
                inter_cnt += 1
                a, b = [t.strip() for t in kk.split(":", 1)]
                if a in forbid_main or b in forbid_main:
                    errors.append(f"{tag}：交互项包含禁止主效应变量：{kk}。")
                if a not in allowed_vars or b not in allowed_vars:
                    errors.append(f"{tag}：交互项 {kk} 含表外变量。")
            else:
                if kk not in allowed_vars:
                    errors.append(f"{tag}：expected_sign 变量 '{kk}' 不在可用变量列表。")

        if inter_cnt > max_inter:
            errors.append(f"{tag}：交互项数量 {inter_cnt} 超过上限 {max_inter}。")
        if require_interaction and inter_cnt < 1:
            errors.append(f"{tag}：缺少交互项（expected_sign 至少包含 1 个 a:b）。")

    return (len(errors) == 0), errors


def format_validation_errors(errors: list[str], max_lines: int = 30) -> str:
    if not errors:
        return "（无）"
    trimmed = errors[:max_lines]
    more = "" if len(errors) <= max_lines else f"\n...（其余 {len(errors) - max_lines} 条已省略）"
    return "\n".join(f"- {e}" for e in trimmed) + more

