#### step8_log_and_summarize.py
# -*- coding: utf-8 -*-
"""
Step8: 记录本轮产物到 outputs/round_xxx/ 并追加全局台账/时间线/生存表

- 读取 outputs/metrics_*.json, final_scores_all.csv(优先)/final_scores.csv(回退), fdr_*.json（若存在）
- 复制关键文件到 outputs/round_XXX/
- 追加 ledger/hypotheses_ledger.jsonl
- 维护 evolution/rounds_timeline.csv 和 survival_sankey.csv

注意：
- 只做“复制 & 记录”，不删除 outputs 下任何文件。
- Step9 会基于 outputs/round_* + 当前 outputs 重新聚合知识库，保证纵向累积。
"""

import os, re, json, csv, glob, hashlib, shutil
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
OUT  = Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
LEDGER_DIR   = OUT / "ledger"
EVOL_DIR     = OUT / "evolution"
ROUND_CUR_TXT= OUT / "round_current.txt"

LEDGER_DIR.mkdir(parents=True, exist_ok=True)
EVOL_DIR.mkdir(parents=True, exist_ok=True)


def _next_round_id() -> int:
    rounds = sorted([p for p in OUT.glob("round_*") if p.is_dir()])
    if not rounds:
        return 1
    mx = 0
    for p in rounds:
        m = re.search(r"round_(\d+)", p.name)
        if m:
            mx = max(mx, int(m.group(1)))
    return mx + 1


def _hash(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:10]


def _load_final_scores():
    """
    优先读取全量 final_scores_all.csv；若不存在则回退 final_scores.csv。
    返回: {plan_id -> row(dict)}
    """
    for fname in ("final_scores_all.csv", "final_scores.csv"):
        p = OUT / fname
        if p.exists():
            out = {}
            with p.open("r", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    pid = row.get("plan_id") or row.get("id") or ""
                    if pid:
                        out[pid] = row
            return out
    return {}


def _load_fdr(plan_id: str):
    pj = OUT / f"fdr_{plan_id}.json"
    if not pj.exists():
        return None
    try:
        data = json.loads(pj.read_text(encoding="utf-8"))
        # 取最小 q（去掉 const）
        qmap = {k: v for k, v in (data.get("q_values") or {}).items() if k != "const"}
        if not qmap:
            return None
        return float(min(qmap.values()))
    except Exception:
        return None


def _append_jsonl(path: Path, obj: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False))
        f.write("\n")


def _append_csv(path: Path, header: list, row: list):
    write_header = (not path.exists())
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerow(row)


def _compact_bindings(bindings: dict) -> dict:
    """保留对演化追踪最关键的字段，避免 ledger 过于庞大。"""
    if not bindings:
        return {}
    keep = [
        "target_y", "predictors_x", "confounders", "moderators",
        "interactions", "expected_sign", "where", "data_mode",
        "cluster", "slice_bins", "slice_labels", "formula"
    ]
    snap = {}
    for k in keep:
        v = bindings.get(k)
        if v not in (None, "", []):
            snap[k] = v
    return snap


def _infer_ops(prev: dict | None, curr: dict, prev_formula: str, curr_formula: str) -> list[str]:
    """根据绑定快照推断每轮修改，填充 ledger.operators。"""
    if not prev:
        return ["seed"]
    ops = []

    def _set(seq):
        return set(seq or [])

    prev_preds = _set(prev.get("predictors_x"))
    curr_preds = _set(curr.get("predictors_x"))
    for v in sorted(curr_preds - prev_preds):
        ops.append(f"add_predictor:{v}")
    for v in sorted(prev_preds - curr_preds):
        ops.append(f"drop_predictor:{v}")

    prev_mods = _set(prev.get("moderators"))
    curr_mods = _set(curr.get("moderators"))
    for v in sorted(curr_mods - prev_mods):
        ops.append(f"add_moderator:{v}")
    for v in sorted(prev_mods - curr_mods):
        ops.append(f"drop_moderator:{v}")

    prev_inters = _set(prev.get("interactions"))
    curr_inters = _set(curr.get("interactions"))
    for v in sorted(curr_inters - prev_inters):
        ops.append(f"add_interaction:{v}")
    for v in sorted(prev_inters - curr_inters):
        ops.append(f"drop_interaction:{v}")

    if prev.get("where") != curr.get("where"):
        ops.append("update_filter")
    if prev.get("target_y") != curr.get("target_y"):
        ops.append("change_target")

    if prev_formula and curr_formula and prev_formula != curr_formula:
        ops.append("rewrite_formula")

    if not ops:
        ops.append("carry_over")
    return ops


# ===== 记录“平均复杂度 vs 接受率”的趋势线 =====
def _append_complexity_trend():
    try:
        import time
        OUT = Path("outputs")
        OUT.mkdir(exist_ok=True)

        # 1) 读 plans.json（本轮）
        plans_p = Path("plans.json")
        if not plans_p.exists():
            return
        plans = json.loads(plans_p.read_text(encoding="utf-8"))

        # 2) 读 eval_index.json（本轮）
        eval_p = OUT / "eval_index.json"
        if not eval_p.exists():
            return
        evals = json.loads(eval_p.read_text(encoding="utf-8"))

        # 平均变量数 / 平均交互数
        def _n_x(p):
            return len(((p.get("predictors") or {}).get("x"))
                       or ((p.get("variables") or {}).get("x") or []))

        def _n_inter(p):
            s = set()
            for k in ("interactions_planned", "interactions_explore", "interactions"):
                vs = p.get(k) or []
                for t in (vs if isinstance(vs, list) else []):
                    s.add(str(t).strip())
            return len(s)

        avg_x = sum(_n_x(p) for p in plans) / max(len(plans), 1)
        avg_i = sum(_n_inter(p) for p in plans) / max(len(plans), 1)

        # 接受率(>= weak-accept)
        DEC_RANK = {"reject": 0, "revise": 1, "weak-accept": 2, "accept": 3}
        decs = [(ev.get("decision") or "reject") for ev in evals.values()]
        acc = sum(1 for d in decs if DEC_RANK.get(d, 0) >= 2) / max(len(decs), 1)

        row = {
            "ts": int(time.time()),
            "avg_predictors": round(avg_x, 3),
            "avg_interactions": round(avg_i, 3),
            "accept_rate": round(acc, 4)
        }
        csv_p = OUT / "complexity_trend.csv"
        write_header = not csv_p.exists()
        with csv_p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["ts", "avg_predictors", "avg_interactions", "accept_rate"])
            if write_header:
                w.writeheader()
            w.writerow(row)
        print("[OK][Step8] 已更新 outputs/complexity_trend.csv")
    except Exception as e:
        print(f"[WARN][Step8] 记录复杂度趋势失败：{type(e).__name__}: {e}")


# ===== KB 覆盖度快照（供上游 Step1 做软约束参考，不影响现有流程）=====
def _update_kb_coverage_snapshot():
    """
    若存在 outputs/knowledge_base.json，则计算一个简单覆盖度指标并写入
    outputs/kb_coverage_snapshot.json，供 Step1 可选读取使用。

    覆盖度定义（当前实现）：
      coverage = KU 中涉及到的 direction 键对应的 x 变量数 / 去重后的总 x 变量数
    这里只做增量信息记录，不改变任何既有逻辑。
    """
    try:
        kb_path = OUT / "knowledge_base.json"
        if not kb_path.exists():
            return

        kb = json.loads(kb_path.read_text(encoding="utf-8"))
        kus = kb.get("knowledge_units") or []
        if not kus:
            return

        vars_all = set()
        vars_by_y = {}

        for ku in kus:
            y = (ku.get("y") or "").strip() or "y"
            direction = ku.get("direction") or {}
            for k in direction.keys():
                key = str(k).strip()
                if not key or key.lower() in ("const", "intercept"):
                    continue
                # 拆交互
                if ":" in key:
                    a, b = [t.strip() for t in key.split(":", 1)]
                    if a: vars_all.add(a)
                    if b: vars_all.add(b)
                    vars_by_y.setdefault(y, set()).update([a, b])
                else:
                    vars_all.add(key)
                    vars_by_y.setdefault(y, set()).add(key)

        if not vars_all:
            return

        # 简单总覆盖度（不区分 y）
        uniq_vars = sorted(v for v in vars_all if v)
        coverage = len(uniq_vars)  # 实际上是“涉及到的 distinct x 个数”，上下游按需解释

        snap = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "total_distinct_x": len(uniq_vars),
            "by_y": {y: sorted(list(s)) for y, s in vars_by_y.items()}
        }

        (OUT / "kb_coverage_snapshot.json").write_text(
            json.dumps(snap, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        print("[OK][Step8] 已更新 outputs/kb_coverage_snapshot.json")
    except Exception as e:
        print(f"[WARN][Step8] 记录 KB 覆盖度失败：{type(e).__name__}: {e}")


def main():
    # 1) 决定轮次
    rid = _next_round_id()
    round_dir = OUT / f"round_{rid:03d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    ROUND_CUR_TXT.write_text(str(rid), encoding="utf-8")

    # 2) 读取本轮成果
    final_scores = _load_final_scores()     # plan_id -> row
    metric_files = sorted(OUT.glob("metrics_*.json"))

    # 3) ledger 需要“父版本”信息（同 root_id 上一条）
    ledger_path = LEDGER_DIR / "hypotheses_ledger.jsonl"
    history = {}  # root_id -> last rec
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                root = rec.get("root_id") or rec.get("id")
                if root:
                    history[root] = rec  # 最后一次覆盖即为最近
            except Exception:
                pass

    # 4) 复制关键文件到 round_xxx（包括知识库快照）
    copy_globs = [
        # 指标与评估
        "metrics_*.json", "metrics_index.json",
        "eval_*.json", "eval_*.md", "eval_index.json",
        "fdr_*.json", "fdr_index.json",
        # 结果总览
        "final_scores.csv", "final_scores_all.csv", "final_summary.md",
        # 解释&计划
        "llm_explain_*.md", "llm_explain_overview.md",
        "plan_*_analysis_plan.md", "plans.json",
        # 规则&演化/知识
        "scoring_policy.json",
        "complexity_policy.json",
        "evolution_guidance.json",
        "knowledge_base.json",
        "conflicts.json",
        "kb_coverage_snapshot.json",
    ]
    for patt in copy_globs:
        for p in OUT.glob(patt):
            try:
                shutil.copy2(p, round_dir / p.name)
            except Exception:
                pass

    # 5) 逐计划写入 ledger / timeline / survival
    for mf in metric_files:
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue

        pid = data.get("plan_id") or ""
        if not pid:
            continue

        root = pid.split("_")[0] if "_" in pid else pid
        round_id = f"{pid}_r{rid}"

        prev_rec = history.get(root)
        parent_id = prev_rec.get("id") if prev_rec else None

        formula = (data.get("formula") or "").strip()
        formula_hash = _hash(formula) if formula else ""
        curr_bindings = (data.get("bindings") or {}) or {}
        scope_hash = _hash(json.dumps(curr_bindings.get("where", ""), ensure_ascii=False))
        curr_bind_snap = _compact_bindings(curr_bindings)
        prev_bind_snap = (prev_rec or {}).get("bindings_snapshot")
        operators = _infer_ops(prev_bind_snap, curr_bind_snap, (prev_rec or {}).get("formula", ""), formula)

        # 指标
        n = (data.get("ols") or {}).get("n")
        r2 = (data.get("ols") or {}).get("r2")
        loyo = data.get("sign_consistency")
        lolo = None  # 目前未计算
        fdr_q = _load_fdr(pid)

        # 决策（来自 Step7）
        decision = None
        if pid in final_scores:
            fr = final_scores[pid]
            decision = (fr.get("decision")
                        or fr.get("final_decision")
                        or fr.get("status")
                        or "unknown")

        # 6) ledger 记录
        ledger_rec = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "round": rid,
            "id": round_id,
            "parent_id": parent_id,
            "root_id": root,
            "operators": operators,
            "statement": curr_bindings.get("statement", ""),
            "formula": formula,
            "scope": {
                "where": curr_bindings.get("where", ""),
                "data_mode": curr_bindings.get("data_mode", ""),
            },
            "bindings_snapshot": curr_bind_snap,
            "metrics": {
                "n": n, "R2": r2, "FDR_q": fdr_q,
                "LOYO": loyo, "LOLO": lolo
            },
            "decision": decision,
            "notes": ""
        }
        _append_jsonl(ledger_path, ledger_rec)
        history[root] = ledger_rec

        # 7) timeline 记录
        timeline_csv = EVOL_DIR / "rounds_timeline.csv"
        _append_csv(
            timeline_csv,
            header=["root_id", "round", "id",
                    "n", "R2", "FDR_q", "LOYO", "LOLO",
                    "decision", "scope_hash", "formula_hash"],
            row=[root, rid, round_id,
                 n, r2, fdr_q, loyo, lolo,
                 decision, scope_hash, formula_hash]
        )

        # 8) survival 记录
        survival_csv = EVOL_DIR / "survival_sankey.csv"
        _append_csv(
            survival_csv,
            header=["round", "id", "status"],
            row=[rid, pid, (decision or "unknown")]
        )

    print(f"[OK][Step8] 已归档到 {round_dir}，并更新 ledger/timeline/survival。")

    # 9) 更新复杂度趋势
    try:
        _append_complexity_trend()
    except Exception as _e:
        print(f"[WARN] complexity trend append failed: {_e}")

    # 10) 更新 KB 覆盖度快照（若当前轮已有 knowledge_base.json）
    try:
        _update_kb_coverage_snapshot()
    except Exception as _e:
        print(f"[WARN] kb coverage snapshot failed: {_e}")


if __name__ == "__main__":
    main()
