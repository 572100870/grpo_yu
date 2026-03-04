# -*- coding: utf-8 -*-
"""
step6_llm_explain.py
用途：在【计分规则已冻结】的前提下，调用大模型仅做“解释与分析”，不改分、不改口径。
输入：
  - outputs/scoring_policy.json（draft=false）
  - outputs/eval_index.json 或 eval_<PLAN>.json
  - outputs/metrics_*.json（提取关键证据：系数、p、R²、spearman、LOYO一致率等）
输出：
  - outputs/llm_explain_<PLAN_ID>.md      （逐计划解释）
  - outputs/llm_explain_overview.md       （总览与排序、建议）
用法：
  export API_KEY=你的APIKey
  export BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  python step6_llm_explain.py             # 全部计划
  python step6_llm_explain.py P-H1,P-H3   # 指定计划
"""

import os, json, pathlib, sys, textwrap
from openai import OpenAI

API_KEY  = os.getenv("API_KEY", "")
BASE_URL = os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
MODEL    = os.getenv("EXPLAIN_MODEL", "qwen-plus-2025-07-28")

ROOT = pathlib.Path(".").resolve()
OUT = pathlib.Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
POLICY_PATH = OUT / "scoring_policy.json"

if not API_KEY:
    raise SystemExit("请先 export API_KEY=你的APIKey")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ----------------- 读文件工具 -----------------
def load_policy():
    if not POLICY_PATH.exists():
        raise SystemExit(f"缺少 {POLICY_PATH}，请先完成步骤5并冻结规则。")
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    if policy.get("draft", True):
        print("[WARN] scoring_policy.json 仍为 draft=true（未冻结）。建议先改为 false 再解释。")
    return policy

def load_eval_index(selected=None):
    idx_path = OUT / "eval_index.json"
    evals = {}
    if idx_path.exists():
        evals = json.loads(idx_path.read_text(encoding="utf-8"))
    else:
        # 回退：逐个搜 eval_*.json
        for p in OUT.glob("eval_*.json"):
            if p.name == "eval_index.json": 
                continue
            pid = p.stem.replace("eval_", "")
            evals[pid] = json.loads(p.read_text(encoding="utf-8"))
    if selected:
        evals = {k:v for k,v in evals.items() if k in selected}
    if not evals:
        raise SystemExit(f"未找到 {OUT}/eval_* 结果，请先运行步骤5（评分）。")
    return evals

def load_metrics_for(pid: str):
    mp = OUT / f"metrics_{pid}.json"
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {}

# 只提必要字段，降低token —— NEW: 动态抽取主变量/调节项/交互
def compact_metrics(m: dict) -> dict:
    b = (m.get("bindings") or {})
    px   = list(b.get("predictors_x", []) or [])
    mods = list(b.get("moderators", []) or [])
    conf = list(b.get("confounders", []) or [])
    # 交互键
    inter = [f"{x}:{z}" for x in px for z in mods if x != z]

    ols  = m.get("ols", {}) or {}
    coef_full = ols.get("coef", {}) or {}
    pval_full = ols.get("p_value", {}) or {}

    vars_to_pick = []
    for lst in (px, mods, inter, conf):
        for v in lst:
            if v not in vars_to_pick:
                vars_to_pick.append(v)

    coef = {k: coef_full[k] for k in vars_to_pick if k in coef_full}
    pval = {k: pval_full[k] for k in vars_to_pick if k in pval_full}

    # Spearman：仅输出主变量（避免跑题）
    sp = {}
    for band, d in (m.get("spearman", {}) or {}).items():
        sp[band] = {}
        for k in px:
            if k in d:
                sp[band][k] = {kk: d[k].get(kk) for kk in ("rho","p")}

    # 分层：仅保留与 moderators 相关的部分
    strat = {}
    for z in mods:
        if (m.get("stratified") or {}).get(z):
            strat[z] = m["stratified"][z]

    return {
        "plan_id": m.get("plan_id"),
        "formula": m.get("formula"),
        "n": ols.get("n"),
        "r2": ols.get("r2"),
        "sign_consistency": m.get("sign_consistency"),
        "coef": coef,
        "p_value": pval,
        "spearman": sp,
        "expected_sign": (b.get("expected_sign") or {}),
        "predictors_x": px,
        "moderators": mods,
        "interactions": inter,
        "confounders": conf,
        "alignment_refs": {
            "has_interaction": any(k in coef_full or k in pval_full for k in inter),
            "has_strata": any(((m.get("stratified") or {}).get(z)) for z in mods),
        }
    }

# ----------------- Prompt -----------------
SYS = (
    "你是科学实验的评审讲解者。注意：评分规则已冻结，你**不能修改分数或口径**，"
    "只做“依据已给分与指标的解释和建议”。请输出中文 Markdown。\n"
    "【强制规则 — 严格遵守】\n"
    "1) 逐一报告并点评下列“主变量”与“调节/交互”：predictors_x、moderators、以及每个 x:z 交互；\n"
    "2) 若主变量在 OLS 中不存在、或 p≥0.05、或 R²≈0，必须明确写出“不显著/解释力弱”；\n"
    "3) 混杂项可提及但只作背景，**不得**替代主变量作为主要证据；\n"
    "4) 如有按 moderator 的分层结果，请解释层内趋势；\n"
    "5) 结论与建议必须与假说变量强关联，不绕题。\n"
    "写作结构：结论 → 关键证据 → 弱点与不确定性 → 下一步（含优先级）。"
)

def explain_one(pid: str, policy: dict, ev: dict, mcompact: dict) -> str:
    user = (
        "【冻结的计分规则（只供参考，不能被修改）】\n"
        + json.dumps(policy, ensure_ascii=False, indent=2) + "\n\n"
        "【该计划的最终评分（不可更改）】\n"
        + json.dumps(ev, ensure_ascii=False, indent=2) + "\n\n"
        "【该计划的关键指标摘要（证据）】\n"
        + json.dumps(mcompact, ensure_ascii=False, indent=2) + "\n\n"
        "请用中文 Markdown，按系统要求产出解释报告（面向科研同僚，逻辑清晰，分点叙述）。"
    )
    rsp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role":"system","content":SYS},
                  {"role":"user","content":user}],
        temperature=0.2, top_p=0.9, seed=42
    )
    return rsp.choices[0].message.content.strip()

def explain_overview(policy: dict, evals: dict, compacts: dict) -> str:
    # 构造一个全局比较/排序请求
    payload = {
        "policy": policy,
        "plans": [
            {
                "plan_id": pid,
                "eval": evals[pid],
                "metrics_compact": compacts[pid],
            } for pid in evals.keys()
        ]
    }
    user = (
        "以下是所有计划的评分与证据摘要。请做**总体对比与排序**：\n"
        "- 给出 Top-N 推荐与理由（含证据条目，必须引用主变量/交互的证据）；\n"
        "- 指出共性问题与数据缺口；\n"
        "- 给一个“下一轮实验/数据采集优先级列表”。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    rsp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role":"system","content":SYS},
                  {"role":"user","content":user}],
        temperature=0.2, top_p=0.9, seed=42
    )
    return rsp.choices[0].message.content.strip()

# ----------------- 主流程 -----------------
def main():
    # 选择计划
    selected = None
    for a in sys.argv[1:]:
        if not a.startswith("-"):
            selected = set(a.split(","))

    policy = load_policy()
    evals  = load_eval_index(selected)

    compacts = {}
    for pid in evals.keys():
        m = load_metrics_for(pid)
        compacts[pid] = compact_metrics(m) if m else {}

    # 逐计划解释
    for pid, ev in evals.items():
        content = explain_one(pid, policy, ev, compacts.get(pid, {}))
        outp = OUT / f"llm_explain_{pid}.md"
        outp.write_text(content, encoding="utf-8")
        print(f"[OK] 写出 {outp}")

    # 总览
    overview = explain_overview(policy, evals, compacts)
    out_over = OUT / "llm_explain_overview.md"
    out_over.write_text(overview, encoding="utf-8")
    print(f"[OK] 写出 {out_over}")

if __name__ == "__main__":
    main()
