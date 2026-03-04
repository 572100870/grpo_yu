# -*- coding: utf-8 -*-
"""
analyze_iterations.py  —— 适配新版流水线（Step9 仅产出 knowledge_base.json）
离线诊断脚本：把每一轮( round_XXX )的 ①假说 ②建模方案(plans) ③（若存在）演化反馈
④评审分数 ⑤知识库（knowledge_base.json） 汇总到 Debug_and_Improve/，便于排错复盘。

输入（尽量鲁棒）：
- outputs/round_001/final_scores_all.csv
- outputs/round_001/plans.json                （若无则尝试从 epoch_* 或根目录兜底）
- outputs/round_001/evolution_guidance.json   （新版 step9 可能不存在；若无则写空）
- outputs/epoch_*/hypotheses.json             （若无则按 mtime 邻近兜底）
- outputs/epoch_*/knowledge_base.json         （若无则用 outputs/knowledge_base.json 兜底）
  * 兼容两种 KB 结构：
    1) {"knowledge_units":[{"direction":{..}, ...}, ...]}
    2) {"variable_directions": {...}, "interaction_directions": {...}, "kus":[...]}

输出（与 outputs 同级，缺失也会生成空表头）：
- Debug_and_Improve/scores_per_round.csv
- Debug_and_Improve/hypotheses_per_round.csv
- Debug_and_Improve/plans_per_round.csv
- Debug_and_Improve/merge_hypo_plan_score.csv
- Debug_and_Improve/evo_per_round.csv
- Debug_and_Improve/evo_per_round_brief.csv
- Debug_and_Improve/evo_diff_vs_prev.csv
- Debug_and_Improve/kb_per_round.csv
- Debug_and_Improve/kb_diff_vs_prev.csv
- Debug_and_Improve/kb_coverage_per_round.csv
- Debug_and_Improve/evo_usage_per_round.csv
- Debug_and_Improve/rounds_overview.md
- Debug_and_Improve/round_xxx/（每轮快照）
"""

import re, json, shutil
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any, Set
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT  = ROOT / "outputs"
DBG  = ROOT / "Debug_and_Improve"
DBG.mkdir(exist_ok=True, parents=True)

# -------------------- 基础工具 --------------------

def _safe_json(p: Path) -> Optional[dict]:
    try:
        if p and p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None

def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except Exception:
        return 0.0

def _round_dirs() -> List[Tuple[str, Path]]:
    """返回形如 [("round_001", Path(...)), ...] 按编号升序"""
    if not OUT.exists():
        return []
    rounds = []
    for p in sorted(OUT.glob("round_*")):
        if p.is_dir() and re.fullmatch(r"round_\d{3}", p.name):
            rounds.append((p.name, p))
    rounds.sort(key=lambda x: x[0])
    return rounds

def _find_epoch_dir_for_round(rid: str, round_dir: Path) -> Optional[Path]:
    """
    选择“与该轮最接近”的 epoch 目录：
    1) 若有 outputs/epoch_<rid>/，直接用；
    2) 否则在 outputs/epoch_* / outputs/epoch_ts_* 中，按与 round 目录 mtime 的“时间距离”最小者选择。
       - 优先 mtime <= round 的候选（即先发生者）；若无，再取绝对差最小者。
    """
    direct = OUT / f"epoch_{rid}"
    if direct.exists():
        return direct

    t_round = _mtime(round_dir)
    epochs: List[Tuple[float, Path]] = []
    later:  List[Tuple[float, Path]] = []

    for ep in OUT.glob("epoch*_*"):  # 覆盖 epoch_* 与 epoch_ts_*
        if not ep.is_dir():
            continue
        dt = t_round - _mtime(ep)
        # 名称包含 rid 给个偏置（更倾向匹配名）
        bias = -1000.0 if rid in ep.name else 0.0
        if dt >= 0:
            epochs.append((bias + dt, ep))
        else:
            later.append((bias + abs(dt), ep))

    if epochs:
        epochs.sort(key=lambda x: x[0])
        return epochs[0][1]
    if later:
        later.sort(key=lambda x: x[0])
        return later[0][1]
    return None

def _copy_if_exists(src: Optional[Path], dst_dir: Path):
    if not src or not src.exists():
        return
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir/src.name)
    except Exception:
        pass

def _canon(v: str) -> str:
    return str(v).strip()

def _json_to_dict(s: str) -> Dict[str, Any]:
    try:
        return json.loads(s) if s else {}
    except Exception:
        return {}

def _flatten_pairs(pairs: List[List[str]] | None) -> List[str]:
    out: List[str] = []
    if not pairs:
        return out
    for pr in pairs:
        if isinstance(pr, (list, tuple)) and len(pr) == 2:
            a, b = _canon(pr[0]), _canon(pr[1])
            a2, b2 = sorted([a, b])
            out.append(f"{a2}:{b2}")
    return out

def _diff_sets(new: List[str], old: List[str]) -> Tuple[str, str]:
    s_new, s_old = set([_canon(x) for x in (new or []) if x]), set([_canon(x) for x in (old or []) if x])
    added   = ",".join(sorted(s_new - s_old))
    removed = ",".join(sorted(s_old - s_new))
    return added, removed

# -------------------- 读取每轮对象 --------------------

def _load_scores(round_dir: Path) -> Optional[pd.DataFrame]:
    p = round_dir / "final_scores_all.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    # 常见列名兼容
    df = df.rename(columns={"plan_id":"plan_id",
                            "decision":"decision",
                            "overall_score_0_100":"overall_score_0_100"})
    return df

def _load_plans(round_dir: Path, epoch_dir: Optional[Path]) -> Optional[List[dict]]:
    for p in [round_dir/"plans.json",
              (epoch_dir/"plans.json" if epoch_dir else None),
              ROOT/"plans.json"]:
        if p and p.exists():
            obj = _safe_json(p)
            if isinstance(obj, list):
                return obj
    return None

def _load_hypotheses(epoch_dir: Optional[Path]) -> Optional[List[dict]]:
    if not epoch_dir:
        return None
    p = epoch_dir / "hypotheses.json"
    if p.exists():
        obj = _safe_json(p)
        if isinstance(obj, list):
            return obj
    return None

def _load_evo(round_dir: Path) -> Optional[dict]:
    """
    新版 step9 可能没有 evolution_guidance.json；若不存在则返回 None。
    """
    p1 = round_dir / "evolution_guidance.json"
    if p1.exists():
        return _safe_json(p1)
    p2 = OUT / "evolution_guidance.json"
    if p2.exists():
        return _safe_json(p2)
    return None

def _load_kb(epoch_dir: Optional[Path]) -> Optional[dict]:
    """
    优先 epoch 目录，其次 outputs 根目录。
    """
    if epoch_dir:
        p = epoch_dir / "knowledge_base.json"
        kb = _safe_json(p)
        if kb:
            return kb
    p2 = OUT / "knowledge_base.json"
    return _safe_json(p2)

# -------------------- EVO 汇总与差分 --------------------

def _summarize_evo_json(evo: dict | None) -> Dict[str, Any]:
    # 统一 schema（即使没有 evo 也保证所有列存在）
    base = {
        "has_evo": 0,
        "ban_vars_n": 0, "ban_pairs_n": 0,
        "boost_vars_n": 0, "boost_pairs_n": 0,
        "under_vars_n": 0, "rules_n": 0,
        "accept_n": 0, "weak_accept_n": 0, "revise_n": 0, "reject_n": 0,
        "ban_vars": "", "ban_pairs": "",
        "boost_vars": "", "boost_pairs": "",
        "under_vars": "", "rules": "",
        "accept_ids": "", "weak_accept_ids": "", "revise_ids": "", "reject_ids": "",
        "seed_top": None, "alpha": None, "effect_min": None, "min_count": None,
    }
    if not evo:
        return base

    ban_vars   = list(map(_canon, (evo.get("ban_list", {}) or {}).get("variables", []) or []))
    ban_pairs  = _flatten_pairs((evo.get("ban_list", {}) or {}).get("pairs", []) or [])
    boost_vars = list(map(_canon, (evo.get("boost_list", {}) or {}).get("variables", []) or []))
    boost_pairs= _flatten_pairs((evo.get("boost_list", {}) or {}).get("pairs", []) or [])
    under_vars = list(map(_canon, (evo.get("under_explored", {}) or {}).get("variables", []) or []))
    rules      = list(map(_canon, evo.get("must_include_rules", []) or []))
    summ       = evo.get("summary", {}) or {}
    acc, wacc, rev, rej = map(lambda k: list(map(_canon, summ.get(k, []) or [])),
                              ["accept", "weak_accept", "revise", "reject"])

    base.update({
        "has_evo": 1,
        "ban_vars_n": len(ban_vars),   "ban_pairs_n": len(ban_pairs),
        "boost_vars_n": len(boost_vars), "boost_pairs_n": len(boost_pairs),
        "under_vars_n": len(under_vars), "rules_n": len(rules),
        "accept_n": len(acc), "weak_accept_n": len(wacc),
        "revise_n": len(rev), "reject_n": len(rej),
        "ban_vars": ",".join(ban_vars),
        "ban_pairs": ",".join(ban_pairs),
        "boost_vars": ",".join(boost_vars),
        "boost_pairs": ",".join(boost_pairs),
        "under_vars": ",".join(under_vars),
        "rules": " | ".join(rules),
        "accept_ids": ",".join(acc),
        "weak_accept_ids": ",".join(wacc),
        "revise_ids": ",".join(rev),
        "reject_ids": ",".join(rej),
        "seed_top": (evo.get("policy",{}) or {}).get("seed_top"),
        "alpha":    (evo.get("policy",{}) or {}).get("alpha"),
        "effect_min": (evo.get("policy",{}) or {}).get("effect_min"),
        "min_count":  (evo.get("policy",{}) or {}).get("min_count"),
    })
    return base


def build_evo_tables(outputs_dir: Path, dbg_dir: Path, rounds: List[str]) -> None:
    rows: List[Dict[str, Any]] = []
    evo_snapshots: Dict[str, dict] = {}

    for rid in rounds:
        rdir = outputs_dir / rid
        evo_p = rdir / "evolution_guidance.json"
        evo = _safe_json(evo_p)
        # 归档
        dst_round = dbg_dir / rid
        dst_round.mkdir(parents=True, exist_ok=True)
        if evo and evo_p.exists():
            shutil.copy2(evo_p, dst_round / "evolution_guidance.json")

        row = _summarize_evo_json(evo)
        row["round_id"] = rid
        rows.append(row)
        evo_snapshots[rid] = evo or {}

    df = pd.DataFrame(rows).sort_values("round_id")

    brief_cols = [
        "round_id","ban_vars_n","ban_pairs_n","boost_vars_n","boost_pairs_n",
        "under_vars_n","seed_top","alpha","effect_min","min_count"
    ]
    # 保险起见：若某列仍缺失，则补上默认值
    for c in brief_cols:
        if c not in df.columns:
            df[c] = 0 if c.endswith("_n") else None

    df[brief_cols].to_csv(dbg_dir / "evo_per_round_brief.csv", index=False)

    # 与上一轮做差异
    diff_rows: List[Dict[str, Any]] = []
    prev = None
    for rid in rounds:
        cur = _summarize_evo_json(evo_snapshots.get(rid) or {})
        line: Dict[str, Any] = {"round_id": rid}
        if not cur.get("has_evo") or prev is None:
            for key in ["ban_vars","ban_pairs","boost_vars","boost_pairs","under_vars","rules"]:
                line[f"{key}_added"] = ""
                line[f"{key}_removed"] = ""
        else:
            for key in ["ban_vars","ban_pairs","boost_vars","boost_pairs","under_vars","rules"]:
                add, rm = _diff_sets((cur.get(key,"") or "").split(","), (prev.get(key,"") or "").split(","))
                line[f"{key}_added"]   = add
                line[f"{key}_removed"] = rm
        diff_rows.append(line)
        prev = cur
    pd.DataFrame(diff_rows).sort_values("round_id").to_csv(dbg_dir / "evo_diff_vs_prev.csv", index=False)

# -------------------- 知识库（KB）汇总与差分 --------------------

def _kb_collect_dirs(kb: dict) -> Tuple[Dict[str,str], Dict[str,str], Dict[str,int]]:
    """
    返回 (var_dir_map, inter_dir_map, status_counter)
    var_dir_map: {"NDVI_mean":"+","slope":"+"...}
    inter_dir_map: {"NDVI_mean:soil_type":"+" ...} 统一用 a:b（不加 C()）
    status_counter: {"accepted":n1,"conflicting":n2,"rejected":n3}
    """
    var_dir: Dict[str, str] = {}
    inter_dir: Dict[str, str] = {}
    status_counter = {"accepted":0,"conflicting":0,"rejected":0}
    if not kb:
        return var_dir, inter_dir, status_counter

    # 形态 1：聚合字段
    v1 = kb.get("variable_directions") or {}
    i1 = kb.get("interaction_directions") or {}
    for k, s in v1.items():
        var_dir[_canon(k)] = s
    for k, s in i1.items():
        inter_dir[_canon(k)] = s

    # 形态 2：KUs 列表
    kus = kb.get("knowledge_units") or kb.get("kus") or []
    for ku in kus:
        st = str(ku.get("status","")).strip().lower()
        if st in status_counter:
            status_counter[st] += 1

        # 兼容 3 种写法：direction / directions / canonical.direction
        directions = ku.get("direction") or ku.get("directions") or {}
        if not directions:
            canonical = ku.get("canonical") or {}
            if isinstance(canonical, dict):
                directions = canonical.get("direction") or {}

        for k, s in (directions or {}).items():
            k2 = _canon(k)
            if ":" in k2:
                # 统一成 a:b 的升序
                a, b = [t.strip() for t in k2.split(":", 1)]
                k2 = ":".join(sorted([a, b]))
                inter_dir.setdefault(k2, s)
            else:
                var_dir.setdefault(k2, s)
    return var_dir, inter_dir, status_counter

def build_kb_tables_full(rounds_kv: List[Tuple[str,Path]]) -> Tuple[Dict[str,dict], pd.DataFrame, pd.DataFrame]:
    """
    读取每轮的 KB（epoch 目录优先，后根目录兜底），写：
      - kb_per_round.csv
      - kb_diff_vs_prev.csv
    同时返回：rid -> kb结构，用于覆盖率统计。
    """
    kb_by_round: Dict[str,dict] = {}
    rows: List[Dict[str, Any]] = []
    for rid, rdir in rounds_kv:
        epoch_dir = _find_epoch_dir_for_round(rid, rdir)
        kb = _load_kb(epoch_dir)
        kb_by_round[rid] = kb or {}
        var_dir, inter_dir, status_counter = _kb_collect_dirs(kb or {})
        rows.append({
            "round_id": rid,
            "kb_vars_n": len(var_dir),
            "kb_inters_n": len(inter_dir),
            "accepted_n": status_counter.get("accepted",0),
            "conflicting_n": status_counter.get("conflicting",0),
            "rejected_n": status_counter.get("rejected",0),
            "vars": ",".join(sorted(var_dir.keys())),
            "inters": ",".join(sorted(inter_dir.keys())),
        })
        # 归档 json
        if epoch_dir and (epoch_dir/"knowledge_base.json").exists():
            snap = DBG / rid
            _copy_if_exists(epoch_dir/"knowledge_base.json", snap)

    df_kb = pd.DataFrame(rows).sort_values("round_id")
    df_kb.to_csv(DBG/"kb_per_round.csv", index=False)

    # 差分
    diff_rows: List[Dict[str, Any]] = []
    prev_vars: Set[str] = set()
    prev_inters: Set[str] = set()
    for rid in df_kb["round_id"].tolist():
        cur_row = df_kb[df_kb["round_id"] == rid].iloc[0]
        cur_vars  = set([x for x in (cur_row["vars"] or "").split(",") if x])
        cur_inters= set([x for x in (cur_row["inters"] or "").split(",") if x])
        add_v, rm_v = _diff_sets(list(cur_vars), list(prev_vars))
        add_i, rm_i = _diff_sets(list(cur_inters), list(prev_inters))
        diff_rows.append({
            "round_id": rid,
            "kb_vars_added": add_v,
            "kb_vars_removed": rm_v,
            "kb_inters_added": add_i,
            "kb_inters_removed": rm_i
        })
        prev_vars, prev_inters = cur_vars, cur_inters
    df_kb_diff = pd.DataFrame(diff_rows).sort_values("round_id")
    df_kb_diff.to_csv(DBG/"kb_diff_vs_prev.csv", index=False)
    return kb_by_round, df_kb, df_kb_diff

# -------------------- 表结构化：plans / hypos --------------------

def _plans_to_df(plans: List[dict], rid: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for p in plans:
        pid = p.get("plan_id") or p.get("hypothesis_id") or p.get("id")
        tgt = (p.get("target") or {}).get("y") or p.get("target_y") or ""
        preds = (p.get("predictors") or {})
        x = preds.get("x") or p.get("predictors_x") or p.get("x") or []
        conf = p.get("confounders") or []
        inter = p.get("interactions_planned") or p.get("interactions") or []
        where = p.get("where") or ""
        winsor = p.get("winsorize_p", None)
        robust = p.get("robust", "")
        zcols = p.get("zscore_cols") or []
        es = p.get("expected_sign") or {}
        rows.append({
            "round_id": rid,
            "plan_id": pid,
            "target_y": tgt,
            "x_vars": ",".join(map(str, x)),
            "confounders": ",".join(map(str, conf)),
            "interactions": ",".join(map(str, inter)),
            "expected_sign": json.dumps(es, ensure_ascii=False, separators=(",",":")),
            "where": where,
            "winsorize_p": winsor,
            "robust": robust,
            "zscore_cols": ",".join(map(str, zcols)),
            "x_len": len(x or []),
            "conf_len": len(conf or []),
            "inter_len": len(inter or [])
        })
    return pd.DataFrame(rows)

def _hypos_to_df(hypos: List[dict], rid: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for h in hypos:
        hid = h.get("id") or h.get("hypothesis_id") or h.get("plan_id")
        v = h.get("variables") or {}
        xs = v.get("x") or []
        es = h.get("expected_sign") or {}
        rows.append({
            "round_id": rid,
            "hypothesis_id": hid,
            "statement": h.get("statement",""),
            "x_vars": ",".join(map(str, xs)),
            "confounders": ",".join(map(str, h.get("confounders") or [])),
            "interactions": ",".join([k for k in es.keys() if ":" in str(k)]),
            "expected_sign": json.dumps(es, ensure_ascii=False, separators=(",",":")),
            "notes": h.get("notes",""),
            "scope_space": ((h.get("scope") or {}).get("space") or ""),
            "scope_time": ((h.get("scope") or {}).get("time") or ""),
            "x_len": len(xs or []),
            "conf_len": len(h.get("confounders") or []),
            "inter_len": sum(1 for k in (es or {}) if ":" in str(k))
        })
    return pd.DataFrame(rows)

# -------------------- 覆盖与使用统计 --------------------

def _collect_used_sets(df_plans: pd.DataFrame, df_hypos: pd.DataFrame) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    """
    返回：
    - used_x_vars：在 plans/hypos 的 x 中出现过的变量集合
    - used_interactions：在 plans/hypos 的交互集合（既来自 interactions 字段，也来自 expected_sign 的 a:b 键）
    - es_var_keys：expected_sign 中的单变量键集合
    - es_inter_keys：expected_sign 中的交互键集合
    """
    used_x, used_inter = set(), set()
    es_var, es_inter = set(), set()

    for df in [df_plans, df_hypos]:
        if df is None or df.empty:
            continue
        if "x_vars" in df.columns:
            for xs in df["x_vars"].fillna(""):
                for x in [t.strip() for t in xs.split(",") if t.strip()]:
                    used_x.add(x)
        if "interactions" in df.columns:
            for ints in df["interactions"].fillna(""):
                for k in [t.strip() for t in ints.split(",") if t.strip()]:
                    used_inter.add(k)
        if "expected_sign" in df.columns:
            for js in df["expected_sign"].fillna(""):
                d = _json_to_dict(js)
                for k in d.keys():
                    if ":" in k:
                        used_inter.add(k)
                        es_inter.add(k)
                    else:
                        es_var.add(k)
    return used_x, used_inter, es_var, es_inter

def _coverage_row(rid: str, kb: dict,
                  df_plans_r: pd.DataFrame,
                  df_hypos_r: pd.DataFrame) -> Dict[str, Any]:
    var_dir, inter_dir, _ = _kb_collect_dirs(kb or {})
    kb_vars, kb_inters = set(var_dir.keys()), set(inter_dir.keys())
    used_x, used_inter, es_var, es_inter = _collect_used_sets(df_plans_r, df_hypos_r)

    cov = {
        "round_id": rid,
        "kb_vars_n": len(kb_vars),
        "kb_inters_n": len(kb_inters),
        "used_x_n": len(used_x),
        "used_inter_n": len(used_inter),
        "es_var_n": len(es_var),
        "es_inter_n": len(es_inter),
        # 覆盖率
        "kb_var_in_x_n": len(kb_vars & used_x),
        "kb_var_in_x_rate": (len(kb_vars & used_x) / len(kb_vars)) if kb_vars else 0.0,
        "kb_var_in_es_n": len(kb_vars & es_var),
        "kb_var_in_es_rate": (len(kb_vars & es_var) / len(kb_vars)) if kb_vars else 0.0,
        "kb_inter_in_used_n": len(kb_inters & used_inter),
        "kb_inter_in_used_rate": (len(kb_inters & used_inter) / len(kb_inters)) if kb_inters else 0.0,
        "kb_inter_in_es_n": len(kb_inters & es_inter),
        "kb_inter_in_es_rate": (len(kb_inters & es_inter) / len(kb_inters)) if kb_inters else 0.0,
        # 未覆盖清单
        "kb_vars_not_in_x": ",".join(sorted(kb_vars - used_x)),
        "kb_vars_not_in_es": ",".join(sorted(kb_vars - es_var)),
        "kb_inters_not_in_used": ",".join(sorted(kb_inters - used_inter)),
        "kb_inters_not_in_es": ",".join(sorted(kb_inters - es_inter)),
    }
    return cov

def _evo_usage_row(rid: str, evo: dict,
                   df_plans_r: pd.DataFrame, df_hypos_r: pd.DataFrame) -> Dict[str, Any]:
    boost_vars = set(map(_canon, ((evo or {}).get("boost_list",{}) or {}).get("variables",[]) or []))
    boost_pairs= set(_flatten_pairs(((evo or {}).get("boost_list",{}) or {}).get("pairs",[]) or []))
    ban_vars   = set(map(_canon, ((evo or {}).get("ban_list",{}) or {}).get("variables",[]) or []))

    used_x, used_inter, es_var, es_inter = _collect_used_sets(df_plans_r, df_hypos_r)

    row = {
        "round_id": rid,
        "boost_vars_n": len(boost_vars),
        "boost_pairs_n": len(boost_pairs),
        "ban_vars_n": len(ban_vars),
        "boost_vars_used_n": len(boost_vars & used_x),
        "boost_vars_used_rate": (len(boost_vars & used_x)/len(boost_vars)) if boost_vars else 0.0,
        "boost_pairs_used_n": len(boost_pairs & used_inter),
        "boost_pairs_used_rate": (len(boost_pairs & used_inter)/len(boost_pairs)) if boost_pairs else 0.0,
        "ban_vars_in_x_n": len(ban_vars & used_x),   # 若>0 说明违规使用
        "boost_vars_unused": ",".join(sorted(boost_vars - used_x)),
        "boost_pairs_unused": ",".join(sorted(boost_pairs - used_inter)),
        "ban_vars_in_x_list": ",".join(sorted(ban_vars & used_x)),
    }
    return row

# -------------------- 主流程 --------------------

def main():

    rounds_kv = _round_dirs()                # [(round_id, Path(...)), ...]
    if not rounds_kv:
        print("[WARN] 未发现 outputs/round_*** 目录。")
        return
    round_ids = [rid for rid, _ in rounds_kv]

    # 1) 进化反馈（总会写文件；新版无 evo 时写 0/空）
    build_evo_tables(outputs_dir=OUT, dbg_dir=DBG, rounds=round_ids)
    print("[OK] 进化反馈已汇总：evo_per_round.csv、evo_per_round_brief.csv、evo_diff_vs_prev.csv，并归档每轮 evolution_guidance.json（若存在）")

    # 2) 知识库（总会写文件；返回 kb_by_round 供覆盖率用）
    kb_by_round, df_kb, df_kb_diff = build_kb_tables_full(rounds_kv)
    print("[OK] 知识库已汇总：kb_per_round.csv、kb_diff_vs_prev.csv（若某轮无 KB 将显示 0/空行）")

    # 3) 聚合每轮 scores / plans / hypos，并生成覆盖/使用度表
    all_scores: List[pd.DataFrame] = []
    all_plans:  List[pd.DataFrame] = []
    all_hypos:  List[pd.DataFrame] = []
    evo_rows:   List[Dict[str, Any]] = []
    kb_cov_rows:List[Dict[str, Any]] = []
    evo_use_rows:List[Dict[str, Any]] = []

    for rid, rdir in rounds_kv:
        print(f"[SCAN] {rid} ...")
        epoch_dir = _find_epoch_dir_for_round(rid, rdir)

        # 评分
        df_score = _load_scores(rdir)
        if df_score is not None:
            df_score = df_score.copy()
            df_score["round_id"] = rid
            cols = ["round_id"] + [c for c in df_score.columns if c != "round_id"]
            df_score = df_score[cols]
            all_scores.append(df_score)

        # plans
        plans = _load_plans(rdir, epoch_dir)
        if plans:
            dfp = _plans_to_df(plans, rid)
            all_plans.append(dfp)
        else:
            dfp = pd.DataFrame(columns=["round_id","plan_id","x_vars","interactions","expected_sign"])

        # hypos
        hypos = _load_hypotheses(epoch_dir)
        if hypos:
            dfh = _hypos_to_df(hypos, rid)
            all_hypos.append(dfh)
        else:
            dfh = pd.DataFrame(columns=["round_id","hypothesis_id","x_vars","interactions","expected_sign"])

        # evo 指导摘要 & 使用情况（若新版无 evo，则不会追加）
        evo = _load_evo(rdir)
        if evo:
            bl = (evo or {}).get("ban_list",{}) or {}
            bo = (evo or {}).get("boost_list",{}) or {}
            ue = (evo or {}).get("under_explored",{}) or {}
            evo_rows.append({
                "round_id": rid,
                "ban_vars_cnt": len(bl.get("variables") or []),
                "ban_pairs_cnt": len(bl.get("pairs") or []),
                "boost_vars_cnt": len(bo.get("variables") or []),
                "boost_pairs_cnt": len(bo.get("pairs") or []),
                "under_vars_cnt": len(ue.get("variables") or []),
                "seed_top": (evo.get("policy",{}) or {}).get("seed_top"),
                "alpha":    (evo.get("policy",{}) or {}).get("alpha"),
                "effect_min":(evo.get("policy",{}) or {}).get("effect_min"),
                "min_count": (evo.get("policy",{}) or {}).get("min_count"),
            })
            evo_use_rows.append(_evo_usage_row(rid, evo, dfp, dfh))

        # KB 覆盖情况
        kb = kb_by_round.get(rid) or {}
        kb_cov_rows.append(_coverage_row(rid, kb, dfp, dfh))

        # 每轮快照拷贝
        snap = DBG / rid
        _copy_if_exists(rdir/"evolution_guidance.json", snap)
        _copy_if_exists(rdir/"final_scores_all.csv",  snap)
        if epoch_dir:
            for name in ["hypotheses.json","hypotheses_all.json","step1_evo_prompt.md","step1_evo_actions.md","plans.json","knowledge_base.json"]:
                _copy_if_exists(epoch_dir/name, snap)
        _copy_if_exists(rdir/"plans.json", snap)

    # --- 写 CSV ---
    df_scores = pd.concat(all_scores, ignore_index=True) if all_scores else pd.DataFrame()
    df_plans  = pd.concat(all_plans,  ignore_index=True) if all_plans  else pd.DataFrame()
    df_hypos  = pd.concat(all_hypos,  ignore_index=True) if all_hypos  else pd.DataFrame()
    if not df_scores.empty: df_scores.to_csv(DBG/"scores_per_round.csv", index=False)
    if not df_plans.empty:  df_plans.to_csv(DBG/"plans_per_round.csv", index=False)
    if not df_hypos.empty:  df_hypos.to_csv(DBG/"hypotheses_per_round.csv", index=False)

    if evo_rows:
        pd.DataFrame(evo_rows).to_csv(DBG/"evo_per_round_addon.csv", index=False)  # 附加摘要
    if kb_cov_rows:
        pd.DataFrame(kb_cov_rows).to_csv(DBG/"kb_coverage_per_round.csv", index=False)
    if evo_use_rows:
        pd.DataFrame(evo_use_rows).to_csv(DBG/"evo_usage_per_round.csv", index=False)

    # --- 三表合并（plan_id≈假说 id 对齐） ---
    if not df_scores.empty:
        merged = df_scores.rename(columns={"plan_id":"id_for_join"})
        if not df_plans.empty:
            merged = merged.merge(
                df_plans.rename(columns={"plan_id":"id_for_join"}),
                on=["round_id","id_for_join"], how="left", suffixes=("","_plan")
            )
        if not df_hypos.empty:
            merged = merged.merge(
                df_hypos.rename(columns={"hypothesis_id":"id_for_join"}),
                on=["round_id","id_for_join"], how="left", suffixes=("","_hypo")
            )
        merged = merged.rename(columns={"id_for_join":"plan_or_hypo_id"})
        merged.to_csv(DBG/"merge_hypo_plan_score.csv", index=False)

    # --- 每轮概览 Markdown（含 KB/EVO 提要） ---
    md_lines = ["# Rounds Overview\n"]
    if not df_scores.empty:
        kb_cov_df = pd.DataFrame(kb_cov_rows) if kb_cov_rows else pd.DataFrame(columns=["round_id"])
        kb_cov_df = kb_cov_df.set_index("round_id") if not kb_cov_df.empty else kb_cov_df
        evo_use_df = pd.DataFrame(evo_use_rows) if evo_use_rows else pd.DataFrame(columns=["round_id"])
        evo_use_df = evo_use_df.set_index("round_id") if not evo_use_df.empty else evo_use_df

        for rid, g in df_scores.groupby("round_id"):
            n = len(g)
            acc = (g["decision"].astype(str)=="accept").sum()
            wac = (g["decision"].astype(str)=="weak-accept").sum()
            rej = (g["decision"].astype(str)=="reject").sum()
            avg_score = g.get("overall_score_0_100",[pd.NA]).mean()
            avg_sig   = g.get("significance",[pd.NA]).mean()

            cov_row = kb_cov_df.loc[rid].to_dict() if (not kb_cov_df.empty and rid in kb_cov_df.index) else {}
            use_row = evo_use_df.loc[rid].to_dict() if (not evo_use_df.empty and rid in evo_use_df.index) else {}

            md_lines += [
                f"## {rid}",
                f"- N={n}, accept={acc}, weak-accept={wac}, reject={rej}",
                f"- mean(score) = {avg_score:.2f}" if pd.notna(avg_score) else "- mean(score)=NA",
                f"- mean(significance) = {avg_sig:.4f}" if pd.notna(avg_sig) else "- mean(significance)=NA",
                f"- KB: vars {cov_row.get('kb_vars_n','?')} (in_x {cov_row.get('kb_var_in_x_rate',0):.2%}, in_es {cov_row.get('kb_var_in_es_rate',0):.2%}); "
                f"inters {cov_row.get('kb_inters_n','?')} (in_used {cov_row.get('kb_inter_in_used_rate',0):.2%}, in_es {cov_row.get('kb_inter_in_es_rate',0):.2%})",
                f"- EVO boost 使用率：vars {use_row.get('boost_vars_used_rate',0):.2%}, inters {use_row.get('boost_pairs_used_rate',0):.2%}; "
                f"ban 误用数：{use_row.get('ban_vars_in_x_n',0)}",
                ""
            ]
    DBG.joinpath("rounds_overview.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[OK] 诊断产物已写入：{DBG}")

if __name__ == "__main__":
    main()
