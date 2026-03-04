# -*- coding: utf-8 -*-
"""
step1_orchestrated.py — Step1 可替换入口（LangGraph / AutoGen），保持 Step2-9 输出契约不变。

设计原则：
- 不改动下游读取的文件路径与 JSON schema（hypotheses.json / data_requirements.json / epoch_* 快照等）
- 复用现有 step1_make_hypotheses.py 的数据探测、KB、落盘逻辑
- 仅替换“生成环节”：legacy / langgraph / autogen 三选一
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import time
from pathlib import Path

import step1_make_hypotheses as legacy


def _write_prompt_snapshot(prompt: str, backend: str) -> None:
    legacy.EVO_PROMPT_MD.write_text(
        "\n".join(
            [
                f"# Step1 Prompt Snapshot ({backend})",
                "",
                "```text",
                prompt,
                "```",
            ]
        ),
        encoding="utf-8",
    )


def _sanitize_item(
    item: dict,
    forbid_main_set: set[str],
    max_x: int,
    max_inter: int,
    max_conf: int,
    available_vars_set: set[str],
) -> dict:
    """Mirror the legacy in-main sanitizer to keep behavior consistent."""
    item = dict(item or {})
    var = item.get("variables", {}) or {}
    x = list(var.get("x") or [])
    conf = list(item.get("confounders") or [])
    sign = dict(item.get("expected_sign") or {})

    moved: list[str] = []
    x_kept: list[str] = []
    for v in x:
        if v in forbid_main_set:
            conf.append(v)
            moved.append(v)
            sign.pop(v, None)
        else:
            x_kept.append(v)
    x = x_kept

    # Drop interactions that touch forbidden vars
    for k in [k for k in list(sign.keys()) if ":" in str(k)]:
        a, b = str(k).split(":", 1)
        if a in forbid_main_set or b in forbid_main_set:
            sign.pop(k, None)

    # Complexity caps
    if len(x) > max_x:
        x = x[:max_x]

    kept_inter = [k for k in sign.keys() if ":" in str(k)]
    if len(kept_inter) > max_inter:
        for k in kept_inter[max_inter:]:
            sign.pop(k, None)

    if len(conf) > max_conf:
        conf = conf[:max_conf]

    # Space/time variable: only if available (wide/multi may exclude them)
    if legacy.SPATIOTEMP_PRIORITY and any(v in available_vars_set for v in legacy.SPATIOTEMP_PRIORITY):
        if not any(v in legacy.SPATIOTEMP_PRIORITY for v in x):
            for cand in legacy.SPATIOTEMP_PRIORITY:
                if cand in available_vars_set and cand not in x:
                    x.append(cand)
                    break
            if len(x) > max_x:
                x = x[:max_x]

    # If all soil-heavy vars, try add one non-soil var
    if x and all(v in legacy.SOIL_HEAVY_VARS for v in x):
        for cand in legacy.NON_SOIL_PRIORITY:
            if cand in available_vars_set and cand not in x:
                x.append(cand)
                break
        if len(x) > max_x:
            x = x[:max_x]

    if not x:
        x = ["slope"]
        sign.setdefault("slope", "+")

    var["x"] = x
    item["variables"] = var
    item["confounders"] = conf
    item["expected_sign"] = sign

    note = item.get("notes") or ""
    if moved:
        note = (note + " | auto-fix: moved from x to confounders -> " + ",".join(moved)).strip(" |")
    item["notes"] = note
    return item


def _load_forbid_set(s: str) -> set[str]:
    return {t.strip() for t in (s or "").split(",") if t.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["legacy", "langgraph", "autogen"], default="langgraph")

    # Keep Step1 CLI aligned with legacy for seamless run_all.py integration
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--theme", type=str, default="黄土高原水土流失机理与气候-地形影响")
    ap.add_argument("--model", type=str, default=legacy.DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--target-y", type=str, default="soil_loss_rate")
    ap.add_argument(
        "--auto-complement",
        dest="auto_complement",
        action="store_true",
        help="缺列时自动补齐（仅宽表模式）",
    )
    ap.add_argument(
        "--no-auto-complement",
        dest="auto_complement",
        action="store_false",
        help="禁用缺列自动补齐（仅宽表模式）",
    )
    ap.set_defaults(auto_complement=None)
    ap.add_argument("--max-x", type=int, default=8)
    ap.add_argument("--max-inter", type=int, default=5)
    ap.add_argument("--max-conf", type=int, default=6)
    ap.add_argument("--forbid-main", type=str, default="", help="逗号分隔，禁止作为 x 主效应的变量")

    # Backend-specific knobs
    ap.add_argument("--max-rounds", type=int, default=3, help="生成->校验->修复 最大轮数")
    ap.add_argument("--trace", dest="trace", action="store_true", default=True,
                    help="输出后端 trace 到 step1_backend_trace.txt（默认开启）")
    ap.add_argument("--no-trace", dest="trace", action="store_false",
                    help="不输出后端 trace 文件")

    args = ap.parse_args()

    DATA_MODE = os.getenv("DATA_MODE", "multi")
    WIDE_CSV = os.getenv("WIDE_CSV", "")
    env_auto_complement = os.getenv("AUTO_COMPLEMENT", "0").lower() in {"1", "true", "yes", "y"}
    AUTO_COMPLEMENT = env_auto_complement if args.auto_complement is None else bool(args.auto_complement)
    print(f"[CFG] backend={args.backend}, DATA_MODE={DATA_MODE}, WIDE_CSV={WIDE_CSV}, AUTO_COMPLEMENT={AUTO_COMPLEMENT}")

    # Discover variables
    if DATA_MODE == "wide":
        if not WIDE_CSV:
            raise SystemExit("DATA_MODE=wide 但未提供 WIDE_CSV。")
        available_vars, meta = legacy.discover_available_vars_from_wide(WIDE_CSV)
    else:
        available_vars, meta = legacy.discover_available_vars_from_fake()

    target_y = legacy.auto_select_target_y(available_vars, meta, args.target_y)
    print(f"[AUTO-Y] target_y 选择为: {target_y} （输入参数={args.target_y}）")

    # Per-target output bucket
    legacy.set_paths_for_target(target_y)
    legacy.OUT_REQ.parent.mkdir(parents=True, exist_ok=True)
    legacy.OUT_RAW.parent.mkdir(parents=True, exist_ok=True)

    trace_path = legacy.TARGET_OUT_DIR / "step1_backend_trace.txt"

    target_available = target_y in available_vars

    # Wide: auto complement if y missing
    if DATA_MODE == "wide" and (not target_available) and AUTO_COMPLEMENT:
        print(f"[INFO] 目标变量 '{target_y}' 缺失，开始自动补列并构造 Y 代理 …")
        enhanced = legacy.run_auto_complement(WIDE_CSV, target_y)
        os.environ["WIDE_CSV"] = str(enhanced)
        WIDE_CSV = str(enhanced)
        available_vars, meta = legacy.discover_available_vars_from_wide(WIDE_CSV)
        target_available = target_y in available_vars
        print(f"[INFO] 重新探测：目标 '{target_y}' 是否存在 = {target_available}")

    # Load KB + seeds
    kb, seeds = legacy.load_knowledge()
    kb_signs = legacy.kb_to_sign_map(kb, target_y=target_y)
    kb_bullets = legacy.compress_kb_as_bullets(kb, target_y=target_y)
    seed_examples = json.dumps(seeds[:6], ensure_ascii=False, indent=2) if seeds else "（无）"

    # Data readiness report (same as legacy)
    data_report = {
        "data_source": meta.get("source"),
        "path": meta.get("path"),
        "raw_columns": meta.get("raw_columns", []),
        "available_vars": sorted(available_vars),
        "target_y": target_y,
        "target_available": target_available,
        "aliases": legacy.ALIASES,
    }
    legacy.OUT_REQ.write_text(json.dumps(data_report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not target_available:
        print(f"[WARN] 当前数据源未发现目标列 '{target_y}'。已写入 {legacy.OUT_REQ} 。")

    print(f"[INFO] 数据源: {meta.get('source')} -> {meta.get('path')}")
    print(f"[INFO] 可用变量（规范名）: {sorted(available_vars)}")
    print(f"[INFO] 目标变量: {target_y}  (存在={target_available})")

    vars_for_llm = sorted((available_vars - {target_y}))
    forbid = _load_forbid_set(args.forbid_main)

    coverage_hint_text, coverage_ratio = legacy.compute_coverage_hint(kb, vars_for_llm, target_y)
    data_profile, slice_hint = legacy.summarize_wide_profile_for_prompt(meta, vars_for_llm, target_y)
    conflict_hint = legacy.load_conflict_alerts()
    legacy_hint = legacy.load_recent_accepts()

    if coverage_ratio < 0.3:
        explore_ratio = 0.7
    elif coverage_ratio < 0.7:
        explore_ratio = 0.5
    else:
        explore_ratio = 0.3
    diversity_hint = legacy.build_diversity_hint(args.n, explore_ratio)

    proxy_hint = (
        "（未启用代理黑名单，可自由组合；仍需至少1个非代理自变量）"
        if not forbid
        else "下列变量请勿作为 x 或交互，可放入 confounders：" + ", ".join(sorted(forbid))
    )
    spatiotemp_hint = ", ".join([v for v in legacy.SPATIOTEMP_PRIORITY if v in vars_for_llm]) or "year/latitude/longitude"

    # Build prompt (same template as legacy.llm_generate)
    prompt = legacy.PROMPT_TEMPLATE.format(
        theme=args.theme,
        n=args.n,
        target_y=target_y,
        available_vars=", ".join(vars_for_llm),
        knowledge_hints=kb_bullets or "（无）",
        seed_examples=seed_examples or "[]",
        coverage_hint=coverage_hint_text or "（无）",
        data_profile=data_profile or "（暂无变量概况）",
        slice_hint=slice_hint or "（样本窗口信息不足）",
        conflict_hint=conflict_hint or "（暂无冲突诊断）",
        legacy_hint=legacy_hint or "（暂无近期通过方案）",
        diversity_hint=diversity_hint or "- 保持多样性与数量约束。",
        spatiotemp_hint=spatiotemp_hint or "year/latitude/longitude",
        max_x=args.max_x,
        max_inter=args.max_inter,
        max_conf=args.max_conf,
        proxy_hint=proxy_hint or "（未启用代理黑名单，可自由组合）",
    )
    _write_prompt_snapshot(prompt, args.backend)

    # ---------- Generation (backend switch) ----------
    items: list[dict] = []
    raw_text: str = ""
    trace_text: str = ""

    if args.backend == "legacy":
        raw_text = legacy.llm_generate(
            n=args.n,
            theme=args.theme,
            available_vars=vars_for_llm,
            target_y=target_y,
            model=args.model,
            temperature=args.temperature,
            _evo_policy_ignored=None,
            knowledge_hints=kb_bullets,
            seed_examples=seed_examples,
            coverage_hint=coverage_hint_text,
            data_profile=data_profile,
            slice_hint=slice_hint,
            conflict_hint=conflict_hint,
            legacy_hint=legacy_hint,
            diversity_hint=diversity_hint,
            spatiotemp_hint=spatiotemp_hint,
            proxy_hint=proxy_hint,
            max_x=args.max_x,
            max_inter=args.max_inter,
            max_conf=args.max_conf,
            forbid_main=sorted(forbid) if forbid else None,
        )
        try:
            items = legacy.extract_json_array(raw_text)
        except json.JSONDecodeError as e:
            ts = time.strftime("%Y%m%d-%H%M%S")
            dump = Path("outputs") / f"hypotheses_raw_error_{ts}.txt"
            Path("outputs").mkdir(exist_ok=True)
            dump.write_text(raw_text, encoding="utf-8")
            start = max(e.pos - 60, 0)
            end = min(e.pos + 60, len(raw_text))
            context = raw_text[start:end].replace("\n", "\\n")
            print(f"[ERROR] LLM 返回的 JSON 解析失败（pos={e.pos}）。原文已保存：{dump}")
            print(f"[HINT] 出错附近片段：...{context}...")
            raise
    elif args.backend == "langgraph":
        from step1_backends.langgraph_backend import generate_with_langgraph_reflection

        try:
            items, raw_text, trace_text = generate_with_langgraph_reflection(
                client=legacy.client,
                prompt=prompt,
                model=args.model,
                temperature=args.temperature,
                parse_json_array=legacy.extract_json_array,
                canon_fn=legacy.canon,
                allowed_vars=set(vars_for_llm),
                target_y=target_y,
                expected_n=args.n,
                max_x=args.max_x,
                max_inter=args.max_inter,
                max_conf=args.max_conf,
                forbid_main=forbid,
                max_rounds=max(1, int(args.max_rounds)),
            )
        except RuntimeError as e:
            raise SystemExit(str(e))
    else:  # autogen
        from step1_backends.autogen_backend import generate_with_autogen_agents

        api_key = os.getenv("API_KEY", legacy.API_KEY)
        base_url = os.getenv("BASE_URL", legacy.BASE_URL)
        try:
            items, raw_text, trace_text = generate_with_autogen_agents(
                prompt=prompt,
                model=args.model,
                temperature=args.temperature,
                api_key=api_key,
                base_url=base_url,
                parse_json_array=legacy.extract_json_array,
                canon_fn=legacy.canon,
                allowed_vars=set(vars_for_llm),
                target_y=target_y,
                expected_n=args.n,
                max_x=args.max_x,
                max_inter=args.max_inter,
                max_conf=args.max_conf,
                forbid_main=forbid,
                max_rounds=max(1, int(args.max_rounds)),
            )
        except RuntimeError as e:
            raise SystemExit(str(e))

    # Write raw + trace (trace is optional and does not affect downstream)
    legacy.OUT_RAW.write_text(raw_text or "", encoding="utf-8")
    if trace_text and (args.trace or os.getenv("STEP1_TRACE", "1") not in {"0", "false", "no"}):
        trace_path.write_text(trace_text, encoding="utf-8")

    # ---------- Post sanitize + KB enforcement + emit ----------
    sanitized = [
        _sanitize_item(it, forbid, args.max_x, args.max_inter, args.max_conf, available_vars)
        for it in (items or [])
        if isinstance(it, dict)
    ]

    # Append start index
    start_idx = 1
    if args.append and legacy.OUT_JSON.exists():
        old = json.loads(legacy.OUT_JSON.read_text(encoding="utf-8"))
        max_id = 0
        for it in old:
            m = re.match(r"H(\d+)$", str(it.get("id", "")))
            if m:
                max_id = max(max_id, int(m.group(1)))
        start_idx = max_id + 1

    cleaned = legacy.sanitize_items(sanitized, available_vars, start_idx=start_idx, target_y=target_y)
    if len(cleaned) != args.n:
        raise SystemExit(
            f"[ERROR] Step1({args.backend}) 输出条数异常：期望 {args.n}，实际 {len(cleaned)}。"
            "请检查后端 trace 与提示词约束。"
        )

    # KB sign enforcement (same as legacy)
    ku_logs = legacy.post_enforce_with_knowledge(cleaned, kb_signs)
    if ku_logs:
        legacy.EVO_ACTION_MD.write_text("# Step1 KB actions\n\n" + "\n".join(ku_logs) + "\n", encoding="utf-8")
        print(f"[KB][Step1] wrote {legacy.EVO_ACTION_MD} with {len(ku_logs)} change(s)")
    else:
        print("[KB][Step1] 无需根据知识库调整 expected_sign。")

    all_items = legacy.merge_or_overwrite(cleaned, append=args.append)

    # Snapshot (same layout as legacy)
    epoch = os.getenv("EPOCH", "").strip()
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_dir = legacy.TARGET_OUT_DIR / (f"epoch_{epoch}" if epoch else f"epoch_ts_{ts}")
    snap_dir.mkdir(parents=True, exist_ok=True)

    (snap_dir / "hypotheses.json").write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    (snap_dir / "hypotheses_all.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        (snap_dir / "hypotheses_raw.txt").write_text(legacy.OUT_RAW.read_text(encoding="utf-8"), encoding="utf-8")
    except Exception:
        pass
    if trace_text:
        try:
            (snap_dir / trace_path.name).write_text(trace_text, encoding="utf-8")
        except Exception:
            pass
    for p in [legacy.EVO_PROMPT_MD, legacy.EVO_ACTION_MD, legacy.OUT_REQ]:
        try:
            if p.exists():
                (snap_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass

    legacy.sync_global_artifacts(target_y)

    print(f"[SNAP] wrote per-epoch hypotheses to {snap_dir}")
    print(f"[OK] hypotheses.json 已写入，共 {len(all_items)} 条（本次新增 {len(cleaned)} 条）。")
    if not target_available:
        print(f".[NOTE] 要执行回归与评审，请在数据中补齐 '{target_y}' 列或改 --target-y。")


if __name__ == "__main__":
    main()
