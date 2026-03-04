# -*- coding: utf-8 -*-
"""
step7_select_and_viz.py
作用：
1) 读取 outputs/eval_index.json（或回退 eval_*.json）
2) 基于“决策等级 + 总分”排序，自动选TopN方案
3) 导出：
   - outputs/final_scores_all.csv（全量方案，排序后）
   - outputs/final_scores.csv（按阈值过滤后的集合）
   - outputs/score_bar.png（条形图，如可用）
   - outputs/final_summary.md（总览摘要，含TopN、链接到 llm_explain_*.md）

可选参数：
  --topN 3                选取前N个（默认3）
  --min-decision weak-accept   只保留此及以上等级（accept > weak-accept > revise > reject）
  --only-accept           等价于 --min-decision accept
用法：
  python step7_select_and_viz.py
  python step7_select_and_viz.py --topN 5 --min-decision revise
"""
import json, pathlib, argparse, sys, os
from typing import Dict, Any, List

ROOT = pathlib.Path(".").resolve()
OUT = pathlib.Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)

DEC_RANK = {"reject":0, "revise":1, "weak-accept":2, "accept":3}

def load_evals() -> Dict[str, dict]:
    idx = OUT / "eval_index.json"
    if idx.exists():
        return json.loads(idx.read_text(encoding="utf-8"))
    # 回退：逐个读
    ev = {}
    for p in OUT.glob("eval_*.json"):
        if p.name == "eval_index.json":
            continue
        ev[p.stem.replace("eval_","")] = json.loads(p.read_text(encoding="utf-8"))
    if not ev:
        raise SystemExit(f"未找到 {OUT}/eval_index.json 或 eval_*.json；请先完成步骤5评分。")
    return ev

def load_metrics(pid: str) -> dict:
    p = OUT / f"metrics_{pid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

def decision_pass(dec: str, min_dec: str) -> bool:
    return DEC_RANK.get(dec,0) >= DEC_RANK.get(min_dec,0)

def try_plot(df, path_png: pathlib.Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        df_sorted = df.sort_values(["dec_rank","overall_score_0_100"], ascending=[False, False])
        ax.bar(df_sorted["plan_id"], df_sorted["overall_score_0_100"])
        ax.set_xlabel("Plan")
        ax.set_ylabel("Overall score")
        ax.set_title("Plan overall scores (higher is better)")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path_png, dpi=180)
        plt.close(fig)
        return True
    except Exception as e:
        print(f"[WARN] 绘图失败，跳过可视化：{e}")
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topN", type=int, default=3)
    ap.add_argument("--min-decision", type=str, default="weak-accept",
                    choices=list(DEC_RANK.keys()))
    ap.add_argument("--only-accept", action="store_true")
    args = ap.parse_args()

    min_dec = "accept" if args.only_accept else args.min_decision

    evals = load_evals()
    rows: List[Dict[str, Any]] = []
    for pid, ev in evals.items():
        subs = (ev.get("subscores") or {})
        rows.append({
            "plan_id": pid,
            "decision": ev.get("decision"),
            "overall_score_0_100": ev.get("overall_score_0_100"),
            "direction": subs.get("direction"),
            "significance": subs.get("significance"),
            "stability": subs.get("stability"),
            "n": ((ev.get("_refs") or {}).get("n")),
            "r2": ((ev.get("_refs") or {}).get("r2")),
            "sign_consistency": ((ev.get("_refs") or {}).get("sign_consistency")),
            "dec_rank": DEC_RANK.get(ev.get("decision","reject"),0),
        })

    # 过滤 & 排序
    import pandas as pd
    df = pd.DataFrame(rows)

    # === 新增：写出“全量排序”文件（给后续迭代使用） ===
    df_all_sorted = df.sort_values(["dec_rank","overall_score_0_100"], ascending=[False, False]).reset_index(drop=True)
    csv_all = OUT / "final_scores_all.csv"
    df_all_sorted.to_csv(csv_all, index=False)
    print(f"[OK] 写出 {csv_all}（全量方案，已排序）")

    # 原有：按阈值过滤后的集合
    df_keep = df[df["decision"].apply(lambda d: decision_pass(d, min_dec))].copy()
    if df_keep.empty:
        print(f"[WARN] 无满足等级 ≥ {min_dec} 的方案，将使用全部方案进行排序展示。")
        df_keep = df.copy()
    df_keep.sort_values(["dec_rank","overall_score_0_100"], ascending=[False, False], inplace=True)
    df_top = df_keep.head(args.topN).reset_index(drop=True)

    # 导出“过滤后”的CSV与图（保持原行为）
    csv_path = OUT / "final_scores.csv"
    df_keep.to_csv(csv_path, index=False)
    print(f"[OK] 写出 {csv_path}")

    png_path = OUT / "score_bar.png"
    plotted = try_plot(df_keep, png_path)

    # 汇总Markdown
    md_lines = ["# 最终摘要（基于冻结规则的确定性评分）\n"]
    # 规则快照
    pol = (OUT/"scoring_policy.json")
    if pol.exists():
        md_lines += ["## 评分规则快照（只读）", "```json", pol.read_text(encoding="utf-8"), "```", ""]
    # 排序表
    md_lines.append("## 排序一览（按筛选阈值后）")
    md_lines.append(df_keep.to_markdown(index=False))
    if plotted:
        md_lines += ["", f"![scores](./{png_path.name})", ""]
    # TopN详情
    md_lines.append(f"## Top{len(df_top)} 候选")
    for _, r in df_top.iterrows():
        pid = r["plan_id"]
        ev = evals[pid]
        reasons = "; ".join(ev.get("reasons", []))
        greens  = ", ".join(ev.get("green_flags", [])) or "-"
        reds    = ", ".join(ev.get("red_flags", [])) or "-"
        nexts   = ", ".join(ev.get("next_actions", [])) or "-"
        llm_md  = OUT / f"llm_explain_{pid}.md"
        link    = f"[LLM解释]({llm_md.name})" if llm_md.exists() else "(无 LLM 解释文件)"
        md_lines += [
            f"### {pid}  —  {r['decision']}  /  分数 {r['overall_score_0_100']}",
            f"- 方向/显著/稳定：{r['direction']:.1f} / {r['significance']:.1f} / {r['stability']:.1f}",
            f"- R²={r['r2']}, n={r['n']}, LOYO一致率={r['sign_consistency']}",
            f"- 主要理由：{reasons or '-'}",
            f"- 优点：{greens}",
            f"- 风险/不足：{reds}",
            f"- 下一步：{nexts}",
            f"- {link}",
            ""
        ]

    out_md = OUT / "final_summary.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[OK] 写出 {out_md}")
    print("[OK] 完成自动选优与汇总。")

if __name__ == "__main__":
    main()
