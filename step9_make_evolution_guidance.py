# -*- coding: utf-8 -*-
"""
step9_make_evolution_guidance.py

目标（精简版）：
- 只产出：knowledge_base.json（累积全历史）、complexity_policy.json、conflicts.json
- 不再写 ban/boost/under_explored，不再写 hypotheses_seed.json
- 自动聚合：遍历 outputs/round_* 以及当前 outputs/，用所有可用的 metrics_*.json + eval_*.json
  来累计证据，形成稳定的 Knowledge Units（KUs）。

使用建议：
- 每轮完整流程：Step1..7 -> Step8(归档) -> Step9(知识库)
- 即使顺序偶尔颠倒，Step9 也会从当前 outputs/ 中读取最近一轮结果，尽量不丢信息。
"""

import json
import pathlib
import argparse
import re
import time
import math
import os
from typing import Dict, Any, List, Tuple, Set
from pathlib import Path

ROOT = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)

DEC_RANK = {"reject": 0, "revise": 1, "weak-accept": 2, "accept": 3}


# ----------------------------- 名称规范化 -----------------------------
def _canon_param_name(s: str) -> str:
    # 去掉 C() / category 展开，保留变量本名，交互保留 a:b 结构
    s = re.sub(r"C\((.*?)\)\[T\.[^\]]+\]", r"\1", s)
    s = re.sub(r"C\((.*?)\)", r"\1", s)
    return s


def _param_to_vars(param: str) -> Tuple[str, ...]:
    p = _canon_param_name(str(param))
    parts = [t.strip() for t in p.split(":") if t.strip()]
    return tuple(parts)


def _decision_buckets(evals: Dict[str, dict]) -> Dict[str, List[str]]:
    buck = {"accept": [], "weak-accept": [], "revise": [], "reject": []}
    for pid, ev in evals.items():
        d = (ev.get("decision") or "reject").lower()
        if d not in buck:
            d = "reject"
        buck[d].append(pid)
    return buck


# ----------------------------- 多轮数据收集 -----------------------------
def _load_round_evals(base: Path) -> Dict[str, dict]:
    """从某个目录读取 eval_index.json / eval_*.json 为 {plan_id: eval}。"""
    idx = base / "eval_index.json"
    if idx.exists():
        try:
            return json.loads(idx.read_text(encoding="utf-8"))
        except Exception:
            pass

    ev = {}
    for p in base.glob("eval_*.json"):
        if p.name == "eval_index.json":
            continue
        pid = p.stem.replace("eval_", "")
        try:
            ev[pid] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return ev


def _load_metrics_from_dir(base: Path, pid: str) -> dict:
    p = base / f"metrics_{pid}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _collect_all_sources() -> List[Tuple[Dict[str, dict], Path]]:
    """
    返回 [(evals, base_dir), ...]
    - 包含所有 outputs/round_* 的评估结果
    - 再加上当前 outputs/（用于最近一轮尚未归档的情况）
    """
    sources: List[Tuple[Dict[str, dict], Path]] = []

    # 1) 历史轮次（round_*）
    for rdir in sorted(OUT.glob("round_*")):
        if not rdir.is_dir():
            continue
        ev = _load_round_evals(rdir)
        if ev:
            sources.append((ev, rdir))

    # 2) 当前 outputs（兜底/追加最新一轮）
    cur = _load_round_evals(OUT)
    if cur:
        sources.append((cur, OUT))

    if not sources:
        raise SystemExit("Step9: 未在 outputs/ 或 outputs/round_* 中找到任何 eval_*.json / eval_index.json。")

    return sources


# ----------------------------- 构建候选池（跨轮次） -----------------------------
def _build_pool_from_all_rounds(alpha: float) -> Dict[Tuple[str, str], dict]:
    """
    遍历所有轮次的 eval + metrics，构建以“参数键”（单变量或交互）为索引的汇总池：
      key: (y, "x") 或 (y, "a:b")
      条目记录：正负号计数、支持轮数、总样本量、稳定性等
    """
    pool: Dict[Tuple[str, str], dict] = {}

    sources = _collect_all_sources()

    for evs, base in sources:
        for pid, ev in evs.items():
            m = _load_metrics_from_dir(base, pid)
            if not m:
                continue

            bind = (m.get("bindings") or {})
            vars_info = (bind.get("variables") or {})
            y = (bind.get("target_y")
                 or (bind.get("target") or {}).get("y")
                 or vars_info.get("y")
                 or "soil_loss_proxy")

            ols = (m.get("ols") or {})
            coef = (ols.get("coef") or {})
            pval = (ols.get("p_value") or {})
            n = int(ols.get("n", 0) or 0)

            decision = (ev.get("decision") or "reject").lower()
            dec_rank = DEC_RANK.get(decision, 0)

            for param, c in coef.items():
                pname = str(param).lower()
                if pname in ("const", "intercept"):
                    continue

                toks = _param_to_vars(param)
                if not toks:
                    continue

                key_x = ":".join(sorted(toks)) if len(toks) >= 2 else toks[0]
                pool_key = (y, key_x)
                pv_raw = pval.get(param, None)
                try:
                    pv = float(pv_raw) if pv_raw is not None else None
                except Exception:
                    pv = None

                rec = pool.setdefault(pool_key, {
                    "y": y,
                    "plus": 0,
                    "minus": 0,
                    "support": 0,
                    "contradict": 0,
                    "n": 0,
                    "dec_rank_max": 0,
                    "vars": set(),  # 主效应集合
                    "interactions": [],
                    "by": []
                })

                # 方向计数
                try:
                    cval = float(c)
                    if cval > 0:
                        rec["plus"] += 1
                    elif cval < 0:
                        rec["minus"] += 1
                except Exception:
                    pass

                # 支持 / 反证 规则（非常保守）
                supported = (
                    decision in ("accept", "weak-accept")
                    and pv is not None and pv < alpha
                )
                contrad = (
                    decision == "reject"
                    and pv is not None and pv >= alpha
                )

                if supported:
                    rec["support"] += 1
                    rec["n"] += max(n, 0)
                    rec["dec_rank_max"] = max(rec["dec_rank_max"], dec_rank)
                if contrad:
                    rec["contradict"] += 1

                # 记录结构信息
                if len(toks) == 1:
                    rec["vars"].add(toks[0])
                else:
                    a, b = sorted([toks[0], toks[1]])  # 稳定交互排序
                    inter = f"{a}:{b}"
                    if inter not in rec["interactions"]:
                        rec["interactions"].append(inter)

                rec["by"].append({
                    "plan_id": pid,
                    "round": base.name,
                    "coef": c,
                    "p": pv,
                    "decision": decision
                })

    # 收尾：派生 sign_consistency / stability / direction / decision
    for (y, key_x), rec in pool.items():
        total_dir = rec["plus"] + rec["minus"]
        if total_dir > 0:
            maj_sign = "+" if rec["plus"] >= rec["minus"] else "-"
            sign_cons = max(rec["plus"], rec["minus"]) / float(total_dir)
        else:
            maj_sign = "+"
            sign_cons = 0.0

        stab = rec["support"] / (rec["support"] + rec["contradict"] + 1e-9)

        direction = {key_x: maj_sign}

        # 取历史中“最好”的决策等级作为该关系的整体决策
        inv_rank = {v: k for k, v in DEC_RANK.items()}
        decision_best = inv_rank.get(rec["dec_rank_max"], "reject")

        rec.update({
            "y": y,
            "x": (sorted(list(rec["vars"])) if rec["vars"]
                  else ([key_x] if ":" not in key_x else [])),
            "direction": direction,
            "decision": decision_best,
            "sign_consistency": sign_cons,
            "stability": stab
        })

    return pool


# ----------------------------- 池 -> KUs -----------------------------
def _pool_to_kus(pool: Dict[str, dict], *,
                 min_decision="weak-accept",
                 min_n=1000,
                 min_sign_cons=0.66,
                 min_stability=0.66,
                 proxy_tag=False) -> List[dict]:
    need_rank = DEC_RANK.get(min_decision, 2)
    kus: List[dict] = []

    for it in pool.values():
        dec = it.get("decision", "reject")
        n = int(it.get("n", 0) or 0)
        sign_cons = float(it.get("sign_consistency", 0) or 0.0)
        stab = float(it.get("stability", 0) or 0.0)

        if DEC_RANK.get(dec, 0) < need_rank:
            continue
        if n < min_n:
            continue
        if sign_cons < min_sign_cons:
            continue
        if stab < min_stability:
            continue

        ku = {
            "y": it.get("y") or "soil_loss_proxy",
            "x": it.get("x") or [],
            "interactions": it.get("interactions") or [],
            "direction": it.get("direction") or {},
            "evidence": {
                "decision": dec,
                "n": n,
                "sign_consistency": sign_cons,
                "stability": stab,
                "overall_score_0_100": it.get("overall_score_0_100", None),
            },
            "tags": [],
            "notes": ""
        }
        if proxy_tag:
            ku["tags"].append("proxy-based")
        kus.append(ku)

    kus.sort(
        key=lambda k: (
            DEC_RANK.get(k["evidence"]["decision"], 0),
            k["evidence"]["sign_consistency"],
            k["evidence"]["stability"],
            k["evidence"]["n"]
        ),
        reverse=True,
    )
    return kus


def _emit_kb(kus: List[dict]) -> dict:
    kb = {
        "version": 1,
        "generated_at": int(time.time()),
        "knowledge_units": kus
    }

    # 写全局
    out_path = OUT / "knowledge_base.json"
    out_path.write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 写出 {out_path}")

    return kb


def _emit_per_target_kb(kus: List[dict]) -> None:
    """按 y 分桶写入 outputs/<y>/knowledge_base.json，方便下游读取。"""
    by_y: Dict[str, List[dict]] = {}
    for ku in kus:
        y = (ku.get("y") or "y").strip()
        if not y:
            y = "y"
        by_y.setdefault(y, []).append(ku)

    for y, items in by_y.items():
        tgt_dir = OUT / y
        # 若输出根已经是该 y，则不再嵌套一层
        if OUT.name == y:
            tgt_dir = OUT
        tgt_dir.mkdir(parents=True, exist_ok=True)
        kb_obj = {"version": 1, "generated_at": int(time.time()), "knowledge_units": items}
        (tgt_dir / "knowledge_base.json").write_text(
            json.dumps(kb_obj, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] 写出 {tgt_dir / 'knowledge_base.json'}")


# ----------------------------- 复杂度策略 -----------------------------
def _make_complexity_policy(evals: Dict[str, dict],
                            metrics: Dict[str, dict]) -> dict:
    """
    依据所有 accept/weak-accept 的模型，给出保守的复杂度建议。
    输入 evals/metrics 应已整合多轮，key 任意一致即可。
    """
    buckets = _decision_buckets(evals)
    good_pids = set(buckets.get("accept", []) + buckets.get("weak-accept", []))

    xs, inters = [], []

    for pid in good_pids:
        m = metrics.get(pid) or {}
        bind = (m.get("bindings") or {})
        preds = (bind.get("variables") or {}).get("x") or []
        xs.append(len(preds))

        exp = (bind.get("expected_sign") or {}) or {}
        inters.append(sum(1 for k in exp.keys() if ":" in str(k)))

    def _safe_avg(lst, default=0.0):
        return (sum(lst) / max(len(lst), 1)) if lst else default

    avg_x = _safe_avg(xs, 2.0)
    avg_i = _safe_avg(inters, 0.0)

    max_predictors = int(max(2, min(6, math.ceil(avg_x + 1))))
    max_interactions = int(max(0, min(4, math.ceil(avg_i + 1))))

    return {
        "max_predictors": max_predictors,
        "max_interactions": max_interactions,
        "free_explore_ratio": 0.15,
    }


def _collect_all_evals_and_metrics_for_policy():
    """
    基于 _collect_all_sources，构造 evals_all / metrics_all，
    key 使用 "pid@dirname" 保证唯一性。
    """
    evals_all: Dict[str, dict] = {}
    metrics_all: Dict[str, dict] = {}

    sources = _collect_all_sources()
    for evs, base in sources:
        tag = base.name
        for pid, ev in evs.items():
            key = f"{pid}@{tag}"
            evals_all[key] = ev
            metrics_all[key] = _load_metrics_from_dir(base, pid)

    return evals_all, metrics_all


# ----------------------------- 冲突对 -----------------------------
def _emit_conflicts(evals_all: Dict[str, dict],
                    metrics_all: Dict[str, dict],
                    alpha: float):
    """
    若同一 (lhs, y) 在历史中既有显著正向又有显著负向，记为冲突对。
    """
    conflicts_map: Dict[Tuple[str, str], Dict[str, int]] = {}

    for pid, ev in evals_all.items():
        m = metrics_all.get(pid) or {}
        ols = (m.get("ols") or {})
        coef = (ols.get("coef") or {})
        pval = (ols.get("p_value") or {})
        bind = (m.get("bindings") or {})
        vars_info = (bind.get("variables") or {})
        y = (vars_info.get("y")
             or bind.get("target_y")
             or (bind.get("target") or {}).get("y")
             or "y")

        for k, b in coef.items():
            pname = str(k).lower()
            if pname in ("const", "intercept"):
                continue

            kk = _canon_param_name(k)
            parts = [t.strip() for t in kk.split(":") if t.strip()]
            if not parts:
                continue
            lhs = parts[0] if len(parts) == 1 else ":".join(sorted(parts[:2]))

            pv_raw = pval.get(k, None)
            try:
                pv = float(pv_raw) if pv_raw is not None else None
            except Exception:
                pv = None
            if pv is None or pv >= alpha:
                continue

            try:
                bval = float(b)
            except Exception:
                continue
            if bval == 0:
                continue

            sgn = "+" if bval > 0 else "-"

            pole = conflicts_map.setdefault((lhs, y), {"+": 0, "-": 0})
            pole[sgn] = pole.get(sgn, 0) + 1

    conflicts = []
    for (lhs, y), cnt in conflicts_map.items():
        if cnt.get("+", 0) > 0 and cnt.get("-", 0) > 0:
            conflicts.append({
                "lhs": lhs,
                "rhs": y,
                "pos_support": int(cnt.get("+", 0)),
                "neg_support": int(cnt.get("-", 0)),
            })

    conflicts.sort(key=lambda x: (-(x["pos_support"] + x["neg_support"]), x["lhs"]))

    (OUT / "conflicts.json").write_text(
        json.dumps({"pairs": conflicts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[OK] 写出 outputs/conflicts.json")


# ----------------------------- 主入口 -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=None)

    # 显著性阈值（用于构建候选池 & 冲突对）
    ap.add_argument("--alpha", type=float, default=0.05)

    # 知识库筛选门槛
    ap.add_argument("--ku-min-decision", default="weak-accept",
                    choices=["reject", "revise", "weak-accept", "accept"])
    ap.add_argument("--ku-min-n", type=int, default=1000)
    ap.add_argument("--ku-min-sign-consistency", type=float, default=0.66)
    ap.add_argument("--ku-min-stability", type=float, default=0.66)
    ap.add_argument("--ku-tag-proxy", action="store_true")

    args = ap.parse_args()

    # 1) 聚合所有轮次，构建候选池
    pool = _build_pool_from_all_rounds(alpha=args.alpha)

    # 2) 池 -> 知识库（全历史）
    kus = _pool_to_kus(
        pool,
        min_decision=args.ku_min_decision,
        min_n=args.ku_min_n,
        min_sign_cons=args.ku_min_sign_consistency,
        min_stability=args.ku_min_stability,
        proxy_tag=args.ku_tag_proxy,
    )
    kb = _emit_kb(kus)
    _emit_per_target_kb(kus)

    # 3) 若指定 epoch，则在对应目录再写一份快照（方便离线对比）
    if args.epoch is not None:
        ep_dir = OUT / f"epoch_{args.epoch}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "knowledge_base.json").write_text(
            json.dumps(kb, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] 写出 {ep_dir / 'knowledge_base.json'}")

    # 4) 复杂度策略：基于全历史 accept/weak-accept
    evals_all, metrics_all = _collect_all_evals_and_metrics_for_policy()
    comp = _make_complexity_policy(evals_all, metrics_all)
    (OUT / "complexity_policy.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[OK] 写出 outputs/complexity_policy.json")

    # 5) 冲突对（全历史）
    _emit_conflicts(evals_all, metrics_all, alpha=args.alpha)

    print("[DONE] Step9 已完成：全历史知识库 + 复杂度策略 + 冲突诊断。")


if __name__ == "__main__":
    main()
