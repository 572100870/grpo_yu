#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import argparse
import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator  # 保留无妨

# ----------------------------- 配色与顺序 -----------------------------
# 决策调色板
DECISION_COLORS = {
    "accept":       "tab:green",   # 绿色
    "weak-accept":  "tab:blue",    # 蓝色
    "revise":       "tab:orange",  # 橙色
    "reject":       "tab:red",     # 红色
}
# 堆叠顺序 & 图例顺序（也决定颜色使用顺序）
ORDER = ["accept", "weak-accept", "revise", "reject"]


# ----------------------------- 路径与读取 -----------------------------
def _to_outputs_dir(p: Path) -> Path:
    """给定实验根目录，返回其中的 outputs/ 目录；也支持直接传 outputs/ 或单个 round_* 目录。"""
    if p.is_dir() and p.name == "outputs":
        return p
    cand = p / "outputs"
    if cand.exists():
        return cand
    if p.is_dir() and p.name.startswith("round_"):
        return p.parent
    raise FileNotFoundError(f"Cannot locate 'outputs' under: {p}")


def _find_round_dirs(outputs_dir: Path) -> List[Path]:
    return sorted([d for d in outputs_dir.iterdir() if d.is_dir() and d.name.startswith("round_")])


def _round_num(name: str) -> int:
    m = re.search(r"round_(\d+)", name)
    return int(m.group(1)) if m else -1


def _read_eval_jsons(round_dir: Path) -> pd.DataFrame:
    rows = []
    for fp in sorted(round_dir.glob("eval_H*.json")):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue

        b = (d.get("bindings") or {})
        ols = (d.get("ols") or {})
        subs = (d.get("subscores") or {})
        passes = (d.get("passes") or {})

        rows.append({
            "plan_id": d.get("plan_id"),
            "decision": (d.get("decision") or "").strip().lower(),
            "overall_score_0_100": d.get("overall_score_0_100"),
            "direction": subs.get("direction"),
            "significance": subs.get("significance"),
            "stability": subs.get("stability"),
            "pass_direction": passes.get("direction"),
            "pass_significance": passes.get("significance"),
            "pass_stability": passes.get("stability"),
            "sign_consistency": d.get("sign_consistency"),
            "r2": ols.get("r2"),
            "n": ols.get("n"),
            "target_y": b.get("target_y"),
        })
    return pd.DataFrame(rows)


def _label_for_path(exp_path: Path) -> str:
    return exp_path.parent.name if exp_path.name == "outputs" else exp_path.name


def load_experiment(exp_root: Path) -> pd.DataFrame:
    """
    返回长表：
    experiment, round, plan_id, decision, overall_score_0_100,
    direction, significance, stability, r2, n, sign_consistency, ...
    """
    outputs_dir = _to_outputs_dir(exp_root)
    label = _label_for_path(exp_root)

    parts = []
    for rd in _find_round_dirs(outputs_dir):
        rnum = _round_num(rd.name)
        df_r = _read_eval_jsons(rd)
        if df_r.empty:
            continue
        df_r.insert(0, "round", rnum)
        df_r.insert(0, "experiment", label)
        parts.append(df_r)

    if not parts:
        return pd.DataFrame(columns=[
            "experiment", "round", "plan_id", "decision", "overall_score_0_100",
            "direction", "significance", "stability", "r2", "n", "sign_consistency",
            "pass_direction", "pass_significance", "pass_stability", "target_y"
        ])

    return pd.concat(parts, ignore_index=True)


# ----------------------------- 统计聚合 -----------------------------
def agg_by_round(df: pd.DataFrame) -> pd.DataFrame:
    """每实验×轮次的统计：样本数、中位数分数、weak+ 接受率等。"""
    if df.empty:
        return df

    g = df.groupby(["experiment", "round"], as_index=False)
    out = g.agg({
        "plan_id": "count",
        "overall_score_0_100": "median",
        "direction": "median",
        "significance": "median",
        "stability": "median",
        "r2": "median",
        "sign_consistency": "median",
    }).rename(columns={
        "plan_id": "n_plans",
        "overall_score_0_100": "score_median",
        "direction": "direction_median",
        "significance": "significance_median",
        "stability": "stability_median",
        "r2": "r2_median",
        "sign_consistency": "loyo_median",
    })

    df2 = df.copy()
    df2["weak_plus"] = df2["decision"].isin(["accept", "weak-accept"])
    ar = (df2
          .groupby(["experiment", "round"], as_index=False)["weak_plus"]
          .mean()
          .rename(columns={"weak_plus": "accept_rate_weakplus"}))

    out = out.merge(ar, on=["experiment", "round"], how="left")
    return out.sort_values(["experiment", "round"])


def decision_counts_by_round(df: pd.DataFrame) -> pd.DataFrame:
    """每实验×轮次，各决策类别计数（长表，用于画堆叠图）。"""
    if df.empty:
        return df

    pivot = (df
             .assign(decision=df["decision"].astype("category"))
             .pivot_table(index=["experiment", "round"],
                          columns="decision",
                          values="plan_id",
                          aggfunc="count",
                          fill_value=0)
             .reset_index())

    for dec in ORDER:
        if dec not in pivot.columns:
            pivot[dec] = 0

    pivot = pivot[["experiment", "round"] + ORDER].sort_values(["experiment", "round"])

    long = pivot.melt(id_vars=["experiment", "round"],
                      value_vars=ORDER,
                      var_name="decision",
                      value_name="count")
    return long


# ----------------------------- 可视化 -----------------------------
def _slug(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", s)


def plot_decision_stack(long_counts: pd.DataFrame, outdir: Path, title: str):
    if long_counts.empty:
        return

    # 全局轮次范围，控制所有子图的 x 轴
    round_min = int(long_counts["round"].min())
    round_max = int(long_counts["round"].max())

    exps = list(long_counts["experiment"].unique())
    fig, axes = plt.subplots(len(exps), 1,
                             figsize=(8, 3.5 * len(exps)),
                             squeeze=False)

    for idx, exp in enumerate(exps):
        ax = axes[idx, 0]
        sub = long_counts[long_counts["experiment"] == exp]

        pivot = (sub
                 .pivot_table(index="round",
                              columns="decision",
                              values="count",
                              fill_value=0)
                 .reindex(columns=ORDER, fill_value=0))

        x = pivot.index.values
        bottom = np.zeros_like(x, dtype=float)

        for dec in ORDER:
            vals = pivot[dec].values
            ax.bar(x, vals,
                   bottom=bottom,
                   label=dec,
                   color=DECISION_COLORS[dec],
                   edgecolor="white")
            bottom = bottom + vals

        ax.set_title(f"{title} — {exp}")
        ax.set_xlabel("Round")
        ax.set_ylabel("Count")

        # 只显示整数轮次刻度；为了不裁剪柱子，两侧留 0.5 空白
        ax.set_xlim(round_min - 0.5, round_max + 0.5)
        ax.set_xticks(range(round_min, round_max + 1))

        ax.legend(loc="center left",
                  bbox_to_anchor=(1.02, 0.5),
                  frameon=False)

    fig.tight_layout(rect=[0, 0, 0.82, 1])
    fig.savefig(outdir / "01_decision_counts_stacked.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_accept_rate(agg: pd.DataFrame, outdir: Path, title: str):
    if agg.empty:
        return

    round_min = int(agg["round"].min())
    round_max = int(agg["round"].max())

    fig, ax = plt.subplots(figsize=(8, 4))
    for exp, sub in agg.groupby("experiment"):
        ax.plot(sub["round"], sub["accept_rate_weakplus"],
                marker="o", label=exp)

    ax.set_title(title)
    ax.set_xlabel("Round")
    ax.set_ylabel("Accept rate (weak+)")

    # 固定为整数轮次刻度
    ax.set_xticks(range(round_min, round_max + 1))
    ax.set_xlim(round_min - 0.1, round_max + 0.1)

    ax.set_ylim(0, 1)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(outdir / "02_accept_rate_weakplus.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_score_medians(agg: pd.DataFrame, outdir: Path, title: str):
    """同时输出 1 张汇总 + 每实验 1 张单独图（图例放右侧图外）"""
    if agg.empty:
        return

    round_min = int(agg["round"].min())
    round_max = int(agg["round"].max())

    # ---- 汇总图（所有实验一起） ----
    fig, ax = plt.subplots(figsize=(8, 4))
    for exp, sub in agg.groupby("experiment"):
        ax.plot(sub["round"], sub["score_median"],
                marker="o", label=f"{exp} — overall")
        ax.plot(sub["round"], sub["direction_median"],
                marker="x", linestyle="--",
                label=f"{exp} — direction")
        ax.plot(sub["round"], sub["significance_median"],
                marker="^", linestyle=":",
                label=f"{exp} — significance")
        ax.plot(sub["round"], sub["stability_median"],
                marker="s", linestyle="-.",
                label=f"{exp} — stability")

    ax.set_title(title)
    ax.set_xlabel("Round")
    ax.set_ylabel("Median score (0-100)")

    ax.set_xticks(range(round_min, round_max + 1))
    ax.set_xlim(round_min - 0.1, round_max + 0.1)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels,
              loc="center left",
              bbox_to_anchor=(1.02, 0.5),
              frameon=False)

    fig.tight_layout(rect=[0, 0, 0.80, 1])
    fig.savefig(outdir / "03_score_medians_all.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 每实验单独一张图 ----
    for exp, sub in agg.groupby("experiment"):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(sub["round"], sub["score_median"],
                marker="o", label="overall")
        ax.plot(sub["round"], sub["direction_median"],
                marker="x", linestyle="--",
                label="direction")
        ax.plot(sub["round"], sub["significance_median"],
                marker="^", linestyle=":",
                label="significance")
        ax.plot(sub["round"], sub["stability_median"],
                marker="s", linestyle="-.",
                label="stability")

        ax.set_title(f"{title} — {exp}")
        ax.set_xlabel("Round")
        ax.set_ylabel("Median score (0-100)")

        ax.set_xticks(range(round_min, round_max + 1))
        ax.set_xlim(round_min - 0.1, round_max + 0.1)

        ax.legend(loc="center left",
                  bbox_to_anchor=(1.02, 0.5),
                  frameon=False)

        fig.tight_layout(rect=[0, 0, 0.80, 1])
        fig.savefig(outdir / f"03_score_medians_{_slug(exp)}.png",
                    dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_r2_median(agg: pd.DataFrame, outdir: Path, title: str):
    if agg.empty:
        return

    round_min = int(agg["round"].min())
    round_max = int(agg["round"].max())

    fig, ax = plt.subplots(figsize=(8, 4))
    for exp, sub in agg.groupby("experiment"):
        ax.plot(sub["round"], sub["r2_median"],
                marker="o", label=exp)

    ax.set_title(title)
    ax.set_xlabel("Round")
    ax.set_ylabel("Median R²")

    ax.set_xticks(range(round_min, round_max + 1))
    ax.set_xlim(round_min - 0.1, round_max + 0.1)

    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(outdir / "04_r2_median.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------- 输出报告 -----------------------------
def make_report(outdir: Path,
                agg: pd.DataFrame,
                counts_long: pd.DataFrame):
    agg.to_csv(outdir / "summary_by_round.csv", index=False)
    counts_long.to_csv(outdir / "decision_counts_long.csv", index=False)

    md = outdir / "README.md"
    md.write_text(
        "\n".join([
            "# Iteration Analysis Report",
            "",
            f"- Generated at: {datetime.datetime.now().isoformat(timespec='seconds')}",
            "- Files:",
            "  - summary_by_round.csv — per-round medians & accept rate",
            "  - decision_counts_long.csv — counts by decision per round (long-form)",
            "  - 01_decision_counts_stacked.png — stacked decision counts (fixed colors)",
            "  - 02_accept_rate_weakplus.png — accept rate (weak+) by round",
            "  - 03_score_medians_all.png — median overall/direction/significance/stability (all experiments)",
            "  - 03_score_medians_<experiment>.png — one figure per experiment",
            "  - 04_r2_median.png — median R² by round",
        ]),
        encoding="utf-8"
    )


# ----------------------------- 主函数 -----------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Analyze iteration results from experiment folders (with outputs/round_*)."
    )
    ap.add_argument(
        "--experiments",
        nargs="+",
        required=True,
        help="传入一个或多个实验目录；可以是实验根目录、outputs/目录，或单个 round_* 目录。",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="报告输出目录，默认 ./analysis_report_<timestamp>",
    )
    args = ap.parse_args()

    exps = [Path(x).expanduser() for x in args.experiments]

    frames = []
    for e in exps:
        try:
            df = load_experiment(e)
        except Exception as ex:
            print(f"[WARN] skip {e}: {ex}")
            continue
        if not df.empty:
            frames.append(df)

    if not frames:
        print("[ERROR] No data loaded. Check your paths.")
        return

    all_df = pd.concat(frames, ignore_index=True)
    all_df["round"] = all_df["round"].astype(int)

    # 确认轮次范围，供检查
    round_min = int(all_df["round"].min())
    round_max = int(all_df["round"].max())
    print(f"[INFO] Round range detected: {round_min} - {round_max}")

    agg = agg_by_round(all_df)
    counts_long = decision_counts_by_round(all_df)

    outdir = Path(args.out) if args.out else Path(
        f"./analysis_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    plot_decision_stack(counts_long, outdir, "Decision counts by round")
    plot_accept_rate(agg, outdir, "Acceptance rate (weak+) by round")
    plot_score_medians(agg, outdir, "Median scores by round")
    plot_r2_median(agg, outdir, "Median R² by round")

    make_report(outdir, agg, counts_long)
    print(f"[OK] Wrote report to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
