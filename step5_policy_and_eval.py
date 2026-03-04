# -*- coding: utf-8 -*-
"""
step5_policy_and_eval.py
功能：
1) --init-policy  : 首次根据当前 metrics 自动给出【计分规则草案】并写 outputs/scoring_policy.json
                    （状态 draft=true）；脚本会退出，请人工确认/修改后将 draft 改为 false 即表示“冻结”。
2) 无参数运行     : 读取已冻结的 scoring_policy.json（draft=false），对 outputs/metrics_*.json
                    进行确定性打分与解释，生成：
                    - outputs/eval_<PLAN_ID>.json
                    - outputs/eval_index.json
                    - outputs/eval_report.md

评分完全本地计算（确定性），不再调用大模型，避免漂移。
"""

import json, pathlib, sys, statistics, os
import re
from alias_utils import canon_var

ROOT = pathlib.Path(".").resolve()
OUT  = pathlib.Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
POLICY_PATH = OUT / "scoring_policy.json"

def load_metrics(selected=None):
    """读取 outputs/ 下所有 metrics_*.json，并按可选的 plan_id 集合过滤"""
    files = sorted(OUT.glob("metrics_*.json"))
    items = []
    for p in files:
        if p.name == "metrics_index.json":
            continue
        pid = p.stem.replace("metrics_", "")
        if selected and pid not in selected:
            continue
        items.append((pid, json.loads(p.read_text(encoding="utf-8"))))
    return items

# ---------------- 规则草案（首轮自动生成） ----------------
def propose_policy_from_metrics(metrics_list):
    """根据现有 metrics 给出阈值建议（草案），便于人工确认后冻结。"""
    # 经验默认
    default = {
        "version": 1,
        "draft": True,           # 人工改为 False 即“冻结”
        "weights": {"direction": 0.34, "significance": 0.33, "stability": 0.33},
        "direction":    {"min_pass_ratio": 0.50},
        "significance": {"p_lt": 0.05, "target_vars": "predictors_x"},  # 对关键自变量检验
        "stability":    {"loyo_min": 0.70},
        "decision_rule": {
            # 解释：overall>=80 且三项全部达标 -> accept；>=65 -> weak-accept；>=50 -> revise；否则 reject
            "accept":      {"overall_ge": 80, "require_all_pass": True},
            "weak_accept": {"overall_ge": 65},
            "revise":      {"overall_ge": 50}
        }
    }
    # 用已跑过的 sign_consistency 的分布做一个 sanity check（可选）
    sc = [m.get("sign_consistency") for _, m in metrics_list if m.get("sign_consistency") is not None]
    if len(sc) >= 3:
        q80 = sorted(sc)[int(0.8*len(sc))-1]
        # 如果整体偏低，降低稳定性及格线一点点
        if q80 < 0.8:
            default["stability"]["loyo_min"] = round(max(0.6, q80), 2)
    return default


CAT_SET = {"soil_type", "landuse", "geological_lithology"}

def _detect_empty_slices(spearman: dict | None) -> list[str]:
    """寻找 Spearman 分层里 n=0 的区间，方便提示“空桶”问题。"""
    if not isinstance(spearman, dict):
        return []
    empties = []
    for slice_label, stats in spearman.items():
        if slice_label == "all":
            continue
        n = None
        if isinstance(stats, dict):
            first = next(iter(stats.values()), None)
            if isinstance(first, dict):
                n = first.get("n")
        if n == 0:
            empties.append(str(slice_label))
    return empties

def _is_cat_part_of(part: str, cat: str) -> bool:
    """是否是某分类变量 cat 的任一哑变量/部件。"""
    # 形如 C(cat)[T.xxx]
    if re.fullmatch(rf"C\({re.escape(cat)}\)\[T\..+\]", part):
        return True
    # 兼容写法：cat_xxx
    if re.fullmatch(rf"{re.escape(cat)}_[^:]+", part):
        return True
    # 偶见形态：C(cat)
    if part == f"C({cat})":
        return True
    return False

def _family_keys(param_names, key: str):
    """
    给定“期望键” key（如 'soil_type' 或 'bulk_density:soil_type'），
    返回在 OLS 系数名集合 param_names 中与之对应的一组列（家族）。
    """
    out = []
    key = key.strip()
    names = list(param_names)

    # 单变量（主效应）
    if ":" not in key:
        for p in names:
            if p in ("Intercept", "const"):
                continue
            # 数值主效应：精确命中
            if p == key:
                out.append(p); continue
            # 类别主效应：任一哑变量均算“出现”
            if key in CAT_SET:
                # 整列匹配 （交互里也可能出现，下面交互逻辑会再覆盖）
                parts = p.split(":")
                if any(_is_cat_part_of(part, key) for part in parts):
                    out.append(p); continue
        return out

    # 交互：两侧都要“出现”
    a, b = [t.strip() for t in key.split(":", 1)]
    for p in names:
        if p in ("Intercept", "const"):
            continue
        parts = p.split(":")
        def has(side: str) -> bool:
            # 数值侧：直接匹配；类别侧：任一哑变量匹配
            return any(part == side or _is_cat_part_of(part, side) for part in parts)
        if has(a) and has(b):
            out.append(p)
    return out

def _dir_ok(values, expect_sign: str) -> bool:
    """家族方向判断：全部系数同号才算通过（保守）。"""
    if not values:
        return False
    if expect_sign == "+":
        return all(v > 0 for v in values)
    if expect_sign == "-":
        return all(v < 0 for v in values)
    return False


# ---------------- 评分实现（确定性） ----------------
def canon_name(name: str) -> str:
    """轻量别名归一（模板处已做一次，这里再稳一层）"""
    return canon_var(name)

# 放在 step5_policy_and_eval.py 里，替换原来的 _canon_param_name

def _canon_param_name(s: str) -> str:
    """
    把 statsmodels 的系数名还原成“变量基名”，并保留交互冒号。
    兼容以下形式：
      - C(soil_type)[T.Chernozem]
      - C(soil_type, Treatment(reference='Loess-derived Soil'))[T.Cinnamon Soil]
      - bulk_density:C(soil_type)[T.xxx]
      - bulk_density:C(soil_type, Treatment(...))[T.xxx]
    """
    parts = [p.strip() for p in str(s).split(":")]
    out = []
    for p in parts:
        # 若以 C( 开头，取第一个括号内的变量名，忽略后续参数（如 Treatment(...)）
        m = re.match(r"C\(\s*([A-Za-z_]\w*)", p)
        if m:
            out.append(m.group(1))
        else:
            # 去掉可能残留的 [T.xxx]
            out.append(re.sub(r"\[T\.[^\]]+\]", "", p))
    return ":".join(out)


def _param_family_tuple(param: str):
    """把系数名映射成一个“家族键”元组，交互按无序二元组归一，如 ('bulk_density','soil_type')。"""
    base = _canon_param_name(param)
    parts = [canon_name(t.strip()) for t in base.split(":") if t.strip()]
    if not parts:
        return tuple()
    if len(parts) == 1:
        return (parts[0],)
    # 交互用无序键，避免 'x:z' 与 'z:x' 不一致
    return tuple(sorted(parts))


def compute_scores_one(m: dict, policy: dict) -> dict:
    b = m.get("bindings", {}) or {}
    y = b.get("target_y", "soil_loss_rate")
    warnings: list[str] = []

    def _canon_key(term: str) -> str:
        if ":" not in term:
            return canon_name(term)
        return ":".join(canon_name(t.strip()) for t in term.split(":") if t.strip())

    es_raw = (b.get("expected_sign") or {})
    es = {_canon_key(k): v for k, v in es_raw.items()}
    key_vars = list(es.keys()) or list((b.get("predictors_x") or [])[:])
    key_vars = [canon_name(v) for v in key_vars]

    # --- 确认性 OLS ---
    coef = (m.get("ols") or {}).get("coef", {}) or {}
    pval = (m.get("ols") or {}).get("p_value", {}) or {}

    fam_coefs, fam_pvals = {}, {}
    for name, c in coef.items():
        nm = str(name).lower()
        if nm in ("const", "intercept"):
            continue
        fam = _param_family_tuple(name)
        if not fam:
            continue
        fam_coefs.setdefault(fam, []).append(c)
        if name in pval:
            fam_pvals.setdefault(fam, []).append(pval[name])

    # --- 探索性 OLS（仅用于“对齐性存在性”判断，方向/显著性仍看确认性） ---
    coef_ex = (m.get("ols_explore") or {}).get("coef", {}) or {}
    fam_coefs_any = {k: v[:] for k, v in fam_coefs.items()}  # 拷贝
    for name, c in coef_ex.items():
        fam = _param_family_tuple(name)
        if not fam:
            continue
        fam_coefs_any.setdefault(fam, []).append(c)

    # 家族存在性的便捷判断（确认性）
    def family_present(var: str) -> bool:
        fam1 = (canon_name(var),)
        return fam1 in fam_coefs or (var in coef or var in pval)

    def interaction_present(v: str) -> bool:
        if ":" not in v:
            return False
        a, b = [canon_name(x) for x in v.split(":", 1)]
        return tuple(sorted((a, b))) in fam_coefs

    # 家族存在性（对齐性：确认性+探索性联合）
    def family_present_align(var: str) -> bool:
        fam1 = (canon_name(var),)
        return fam1 in fam_coefs_any or family_present(var)

    def interaction_present_align(v: str) -> bool:
        if ":" not in v:
            return False
        a, b = [canon_name(x) for x in v.split(":", 1)]
        fam2 = tuple(sorted((a, b)))
        return fam2 in fam_coefs_any

    # -------- 方向性（只看确认性）--------
    def var_direction_pass(v: str) -> bool:
        exp = es.get(v, "+")
        if ":" in v:
            a, b = [canon_name(x) for x in v.split(":", 1)]
            fam = tuple(sorted((a, b)))
            cs = fam_coefs.get(fam, [])
            if not cs:
                return False
            pos = sum(1 for c in cs if c is not None and c > 0)
            neg = sum(1 for c in cs if c is not None and c < 0)
            return (pos > len(cs)/2.0) if exp == "+" else (neg > len(cs)/2.0)
        else:
            if v in coef:
                c = coef[v]
                return (c > 0 and exp == "+") or (c < 0 and exp == "-")
            cs = fam_coefs.get((v,), [])
            if cs:
                pos = sum(1 for c in cs if c is not None and c > 0)
                neg = sum(1 for c in cs if c is not None and c < 0)
                return (pos > len(cs)/2.0) if exp == "+" else (neg > len(cs)/2.0)
            return False

    dir_hits = 0
    dir_total = 0
    for v in key_vars:
        present = family_present(v) or interaction_present(v)
        if present:
            dir_total += 1
            if var_direction_pass(v):
                dir_hits += 1
    pass_ratio = (dir_hits / dir_total) if dir_total else (m.get("sign_consistency") or 0.0)
    thr = policy["direction"]["min_pass_ratio"]
    direction_pass = (pass_ratio + 1e-9) >= thr
    direction_score = round(100 * pass_ratio, 1)
    display_pass_ratio = pass_ratio

    # -------- 对齐性守门（联合模型判断存在性）--------
    X = [canon_name(x) for x in (b.get("predictors_x") or [])]
    mods = [canon_name(z) for z in (b.get("moderators") or [])]
    reasons_alignment, red_alignment = [], []

    missing_core = [x for x in X if not family_present_align(x)]
    if missing_core:
        warnings.append(f"关键变量缺失：{', '.join(missing_core)}")

    exp_interactions = [k for k in es.keys() if ":" in k]
    need_interactions = bool(exp_interactions) or bool(mods)
    has_inter_family = any(
        interaction_present_align(k) for k in exp_interactions
    ) or any(
        tuple(sorted((canon_name(x), canon_name(z)))) in fam_coefs_any
        for x in X for z in mods
    )

    alignment_ok = (len(missing_core) == 0) and (not need_interactions or has_inter_family)

    if exp_interactions and not any(interaction_present_align(k) for k in exp_interactions):
        reasons_alignment.append(f"对齐性不足：缺少交互 {exp_interactions}")
        if "misaligned-hypothesis" not in red_alignment:
            red_alignment.append("misaligned-hypothesis")
        alignment_ok = False

    if not alignment_ok:
        # 保守处理：对齐性失败时，方向置 0
        direction_pass = False
        direction_score = 0.0
        display_pass_ratio = 0.0
        reasons_alignment.append(
            f"对齐性不足：主变量缺失 {missing_core or '无'}；需要交互={need_interactions}，交互存在={has_inter_family}，分层存在={bool((m.get('stratified') or {}))}"
        )
        if "misaligned-hypothesis" not in red_alignment:
            red_alignment.append("misaligned-hypothesis")

    # -------- 显著性（只看确认性）--------
    alpha = policy["significance"]["p_lt"]
    sig_hits = []
    for v in key_vars:
        hit = False
        if ":" in v:
            a, b = [canon_name(x) for x in v.split(":", 1)]
            ps = fam_pvals.get(tuple(sorted((a, b))), [])
            hit = any((p is not None) and (p < alpha) for p in ps)
        else:
            if v in pval and pval[v] is not None:
                hit = pval[v] < alpha
            else:
                ps = fam_pvals.get((v,), [])
                hit = any((p is not None) and (p < alpha) for p in ps)
        if hit:
            sig_hits.append(v)

    significance_pass = len(sig_hits) >= 1
    sig_ratio = len(sig_hits) / max(1, len(key_vars))
    significance_score = round(100 * sig_ratio, 1)

    # -------- 稳定性 --------
    sc = m.get("sign_consistency")
    stability_pass = (sc is not None) and (sc >= policy["stability"]["loyo_min"])
    stability_score = round(100 * (sc if sc is not None else 0.0), 1)
    if sc is None:
        warnings.append("LOYO 一致率缺失（sign_consistency=None）")
    loyo_strategy = m.get("loyo_strategy")
    if loyo_strategy == "location":
        warnings.append("LOYO 回退至 leave-one-location（年份一致率不足）")
    elif loyo_strategy == "none":
        warnings.append("LOYO 未执行，可能样本不足")

    # -------- 汇总与决策 --------
    w = policy["weights"]
    overall = round(w["direction"]*direction_score +
                    w["significance"]*significance_score +
                    w["stability"]*stability_score, 1)

    rule = policy["decision_rule"]
    decision = "reject"
    if overall >= rule["accept"]["overall_ge"] and direction_pass and significance_pass and stability_pass:
        decision = "accept"
    elif overall >= rule["weak_accept"]["overall_ge"]:
        decision = "weak-accept"
    elif overall >= rule["revise"]["overall_ge"]:
        decision = "revise"

    # -------- 文案与旗帜 --------
    reasons = []
    if direction_pass:
        reasons.append(f"方向性通过：关键系数与期望方向一致率 {display_pass_ratio:.2f}")
    else:
        reasons.append(f"方向性欠佳：一致率 {display_pass_ratio:.2f} < 阈值 {policy['direction']['min_pass_ratio']}")
    reasons.extend(reasons_alignment)

    if significance_pass:
        reasons.append(f"显著性通过：至少 1 个关键变量 p<{alpha}")
    else:
        reasons.append(f"显著性不足：关键变量均未达 p<{alpha}")

    if stability_pass:
        reasons.append(f"稳定性通过：LOYO 一致率 {sc:.2f} ≥ 阈值 {policy['stability']['loyo_min']}")
    else:
        reasons.append(f"稳定性不足：LOYO 一致率 {sc if sc is not None else 0.0:.2f} < 阈值 {policy['stability']['loyo_min']}")

    green, red = [], []
    if (m.get("ols") or {}).get("r2") is not None:
        r2 = m["ols"]["r2"]
        (green if r2 >= 0.3 else red).append(f"R²={r2:.2f}")
    if significance_pass:
        green.append("存在显著的关键变量")
    if not direction_pass:
        red.append("关键变量方向与假设不一致或缺失")
    if not stability_pass:
        red.append("跨年份稳定性较弱")
    empty_slices = _detect_empty_slices(m.get("spearman"))
    if empty_slices:
        warnings.append(f"分层样本为空：{', '.join(empty_slices)}")
    # 去重
    for flag in red_alignment:
        if flag not in red:
            red.append(flag)

    result = {
        "plan_id": m.get("plan_id"),
        "overall_score_0_100": overall,
        "decision": decision,
        "subscores": {
            "direction": direction_score,
            "significance": significance_score,
            "stability": stability_score
        },
        "passes": {
            "direction": direction_pass,
            "significance": significance_pass,
            "stability": stability_pass
        },
        "reasons": reasons,
        "green_flags": green,
        "red_flags": red,
        "_refs": {
            "pass_ratio": pass_ratio,
            "sig_hits": sig_hits,
            "sign_consistency": sc,
            "n": (m.get("ols") or {}).get("n"),
            "r2": (m.get("ols") or {}).get("r2"),
            "alignment_ok": alignment_ok,
            "missing_core": missing_core,
            "mods": mods,
            "has_interaction": has_inter_family,
            "has_strata": bool((m.get("stratified") or {})),
        }
    }
    if warnings:
        result["warnings"] = warnings
    return result




def write_reports(results):
    """写出单个计划 eval_*、汇总 eval_index.json 与简易人读版 md"""
    for r in results:
        (OUT / f"eval_{r['plan_id']}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    idx = {r["plan_id"]: r for r in results}
    (OUT / "eval_index.json").write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Evaluation Report (frozen policy)\n"]
    for r in results:
        lines += [
            f"## {r['plan_id']}",
            f"- decision: **{r['decision']}**, score: **{r['overall_score_0_100']}**",
            f"- subscores: direction={r['subscores']['direction']:.1f}, "
            f"significance={r['subscores']['significance']:.1f}, "
            f"stability={r['subscores']['stability']:.1f}",
            f"- reasons: {'；'.join(r['reasons'])}",
            f"- green_flags: {', '.join(r['green_flags']) or '-'}",
            f"- red_flags: {', '.join(r['red_flags']) or '-'}",
            f"- warnings: {', '.join(r.get('warnings', [])) or '-'}",
            ""
        ]
    (OUT / "eval_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] 写入 {len(results)} 个 eval_* 与 eval_index.json / eval_report.md")

def main():
    # 选择要评审的计划
    selected = None
    for a in sys.argv[1:]:
        if not a.startswith("-"):
            selected = set(a.split(","))

    if "--init-policy" in sys.argv:
        metrics_list = load_metrics(selected)
        if not metrics_list:
            # 检查是否有 metrics_index.json 但为空
            index_path = OUT / "metrics_index.json"
            empty_index = False
            if index_path.exists():
                try:
                    index_content = json.loads(index_path.read_text(encoding="utf-8"))
                    if isinstance(index_content, dict) and len(index_content) == 0:
                        empty_index = True
                except Exception:
                    pass
            
            # 如果没有 metrics 文件，使用默认策略（允许工作流继续）
            if empty_index:
                print(f"[WARN] 未找到 metrics 文件。Step3 的 runner 脚本可能执行失败，导致 metrics_index.json 为空（0 个条目）。")
                print(f"       将使用默认计分规则。请检查 {OUT}/scripts/*_runner.py 的执行日志。")
            else:
                print(f"[WARN] 未找到 outputs/metrics_*.json（在 {OUT} 目录下）。")
                print(f"       将使用默认计分规则。请先完成 Step3（确保 runner 脚本成功执行并生成 metrics 文件）。")
            
            # 使用空列表创建默认策略
            policy = propose_policy_from_metrics([])
        else:
            policy = propose_policy_from_metrics(metrics_list)
        POLICY_PATH.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] 已生成计分规则草案：{POLICY_PATH}")
        print("请人工检查/修改后，将 draft 改为 false 即完成“冻结”。之后再运行本脚本（不带 --init-policy）开始评分。")
        return

    # 正常评分流程
    if not POLICY_PATH.exists():
        raise SystemExit("缺少 outputs/scoring_policy.json。请先运行：python step5_policy_and_eval.py --init-policy")

    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    if policy.get("draft", True):
        print("[WARN] 当前计分规则仍是 draft=true（未冻结）。为避免漂移，建议确认后改为 false。")

    metrics_list = load_metrics(selected)
    if not metrics_list:
        raise SystemExit("未找到需要评分的 metrics_*.json。")

    results = [compute_scores_one(m, policy) for _, m in metrics_list]
    write_reports(results)

if __name__ == "__main__":
    main()
