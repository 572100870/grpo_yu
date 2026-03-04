# analyze_evolution.py
import pandas as pd
from pathlib import Path

ROOT = Path(".").resolve()
OUT = ROOT / "outputs"
EVO = OUT / "evolution"

tl = pd.read_csv(EVO / "rounds_timeline.csv")  # round, root_id, id, decision, R2, FDR_q, LOYO, ...
# 1) 每轮汇总（整体 & 被接受）
def dec_rank(d): return {"reject":0,"revise":1,"weak-accept":2,"accept":3}.get(str(d),0)
tl["dec_rank"] = tl["decision"].map(dec_rank)

def agg(df):
    num = len(df)
    acc = (df["dec_rank"]>=2).mean() if num else 0
    out = {
        "n_plans": num,
        "accept_rate(weak+)": round(acc,3),
        "R2_median": round(df["R2"].dropna().median(),3) if "R2" in df else None,
        "LOYO_median": round(df["LOYO"].dropna().median(),3) if "LOYO" in df else None,
        "FDR_q_median": round(df["FDR_q"].dropna().median(),3) if "FDR_q" in df else None,
    }
    return pd.Series(out)

print("\n=== [A] 每轮总体趋势 ===")
print(tl.groupby("round").apply(agg))

print("\n=== [A+] 每轮“被接受(weak+)”集合趋势 ===")
acc = tl[tl["dec_rank"]>=2]
print(acc.groupby("round").apply(agg))

# 2) TopN 稳定性（相邻两轮 TopN 的 Jaccard）
def load_top(pid_round):
    rdir = OUT / f"round_{pid_round:03d}"
    p = rdir / "final_scores.csv"
    if not p.exists(): return None
    df = pd.read_csv(p)
    if "overall_score_0_100" not in df.columns: return None
    # 取前N（若文件中已筛过，可直接取前N）
    N = min(5, len(df))
    return set(df.sort_values("overall_score_0_100", ascending=False).head(N)["plan_id"].astype(str))

print("\n=== [B] TopN 稳定性（Jaccard，相邻轮） ===")
rounds = sorted(tl["round"].unique())
for a, b in zip(rounds[:-1], rounds[1:]):
    A, B = load_top(a), load_top(b)
    if A and B:
        j = len(A & B) / len(A | B)
        print(f"round {a} → {b}: Jaccard={j:.3f} (|A|={len(A)}, |B|={len(B)})")
    else:
        print(f"round {a} → {b}: (缺少 final_scores.csv，跳过)")

# 3) 各假说（root_id）改进榜：比较首轮 vs 末轮（R2↑、LOYO↑、FDR_q↓）
first,last = rounds[0], rounds[-1]
def best_at(r, root): 
    d = tl[(tl["round"]==r)&(tl["root_id"]==root)]
    # 若每轮同一 root 可能有多个版本，取决策优先、R2次之
    d = d.sort_values(["dec_rank","R2"], ascending=[False,False])
    return d.head(1)

rows=[]
for root in sorted(tl["root_id"].unique()):
    a = best_at(first, root)
    b = best_at(last, root)
    if a.empty or b.empty: continue
    rows.append({
        "root_id": root,
        "R2_delta": (b["R2"].values[0] or 0) - (a["R2"].values[0] or 0),
        "LOYO_delta": (b["LOYO"].values[0] or 0) - (a["LOYO"].values[0] or 0),
        "FDR_q_delta": (b["FDR_q"].values[0] or 0) - (a["FDR_q"].values[0] or 0),
        "decision_from_to": f"{a['decision'].values[0]}→{b['decision'].values[0]}",
    })
improv = pd.DataFrame(rows)
if not improv.empty:
    print("\n=== [C] 改进榜（末轮-首轮，按 R2_delta 排序） ===")
    print(improv.sort_values("R2_delta", ascending=False).head(10).to_string(index=False))
else:
    print("\n=== [C] 改进榜：无可比数据 ===")
