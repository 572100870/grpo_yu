# -*- coding: utf-8 -*-
"""
compute_complementary_index.py
把 “单张宽表 CSV” 做字段规范化与指标补充，支持可选构造 Y 代理 soil_loss_proxy。
用法：
  python compute_complementary_index.py --in INPUT.csv [--out OUTPUT.csv]
     [--want col1,col2,...] [--make-y-proxy] [--y-name soil_loss_proxy]

说明：
- --want：希望补齐/派生的列名（逗号分隔），如果有则跳过、没有就尽力派生。
- --make-y-proxy：额外构造 soil_loss_proxy（基于 RUSLE 近似：R*K*LS*C 的简化代理）。
- 规范化会把 precipitation/ndvi/organic_carbon 等别名统一到 annual_total_precip/NDVI_mean/soil_organic_carbon。
"""

import argparse, json, pathlib, sys
import pandas as pd
import numpy as np

ALIASES = {
    # 遥感/地表类
    "ndvi": "NDVI_mean", "NDVI": "NDVI_mean",
    "land_use": "landuse", "landUse": "landuse",
    "organic_carbon": "soil_organic_carbon", "soc": "soil_organic_carbon",
    # 年总降水同义
    "precipitation": "annual_total_precip",
    "precip": "annual_total_precip",
    "total_precip": "annual_total_precip",
    "annual_precip": "annual_total_precip",
    "precip_sum": "annual_total_precip",
    "rainfall": "annual_total_precip",
    # 最大一日降水强度
    "max_1day_rain_mm": "rainfall_intensity",
    "max_daily_precip": "rainfall_intensity",
    "r1dmax": "rainfall_intensity",
    "pmax1d": "rainfall_intensity",
}

RESERVED_DROP = {
    "grid_id", "location_id", "year", "latitude", "longitude",
    "lat", "lon", "row", "col", "x", "y", "grid", "tile"
}

def canon(c: str) -> str:
    c0 = str(c).strip()
    return ALIASES.get(c0, c0)

def rescale01(s: pd.Series) -> pd.Series:
    """鲁棒 0-1 归一化：用 2%~98% 分位，避免极端值影响；常数列返回 0."""
    s = pd.to_numeric(s, errors="coerce")
    q1, q2 = np.nanpercentile(s.dropna(), [2, 98]) if s.notna().sum() > 0 else (0.0, 0.0)
    if q2 - q1 <= 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index, dtype=float)
    z = (s - q1) / (q2 - q1)
    return z.clip(0, 1)

def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu, sd = s.mean(skipna=True), s.std(skipna=True)
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index, dtype=float)
    return (s - mu) / sd

def derive_basic(df: pd.DataFrame) -> dict:
    """根据现有列尽量派生：annual_total_precip, rainfall_intensity, drought_index"""
    added = {}

    # 如果只有 precipitation，则重命名为 annual_total_precip
    if "annual_total_precip" not in df.columns:
        for k in ["precipitation","precip","total_precip","annual_precip","precip_sum","rainfall"]:
            if k in df.columns:
                df.rename(columns={k:"annual_total_precip"}, inplace=True)
                added["annual_total_precip"] = "renamed_from:"+k
                break

    # rainfall_intensity：若无，给一个温和的近似（缺失情况下用年降水的强度 proxy）
    if "rainfall_intensity" not in df.columns:
        if "annual_total_precip" in df.columns:
            # 粗略：把年降水转成强度 proxy（非极端真实，只为跑通流程）
            df["rainfall_intensity"] = df["annual_total_precip"] / 95.0
            added["rainfall_intensity"] = "derived_from:annual_total_precip"
    # NDVI 同义
    if "NDVI_mean" not in df.columns:
        for k in ["ndvi","NDVI"]:
            if k in df.columns:
                df.rename(columns={k:"NDVI_mean"}, inplace=True)
                added["NDVI_mean"] = "renamed_from:"+k
                break

    # drought_index：干旱指数（PET-降水）/PET，0~1 截断
    if "drought_index" not in df.columns:
        if "potential_evapotranspiration" in df.columns and "annual_total_precip" in df.columns:
            pet = pd.to_numeric(df["potential_evapotranspiration"], errors="coerce")
            pr  = pd.to_numeric(df["annual_total_precip"], errors="coerce")
            di = (pet - pr) / (pet.replace(0, np.nan))
            df["drought_index"] = di.clip(0, 1).fillna(0.0)
            added["drought_index"] = "derived_from:PET_and_precip"
    return added

def make_y_proxy(df: pd.DataFrame, out_name: str = "soil_loss_proxy") -> bool:
    """
    构造一个简化的 RUSLE 代理：
      proxy ∝ R * (1+K) * (1+LS) * (1+C)
    其中：
      R: 由 rainfall_intensity 与 annual_total_precip 组合；
      K: 土壤可蚀性代理（bulk_density↑, SOC↓, |pH-7|↑, porosity↓, permeability↓ -> K↑）；
      LS: 用 slope 的单调递增近似；
      C: 由 1 - NDVI_mean 近似；
    最后对 proxy 做 zscore，写入 out_name。
    """
    n = len(df)
    if n == 0:
        return False

    # R
    R_parts = []
    if "rainfall_intensity" in df.columns:
        R_parts.append(rescale01(df["rainfall_intensity"]))
    if "annual_total_precip" in df.columns:
        R_parts.append(0.5 * rescale01(df["annual_total_precip"]))
    R = sum(R_parts) if R_parts else pd.Series(np.zeros(n), index=df.index, dtype=float)

    # K
    K_parts = []
    if "bulk_density" in df.columns:
        K_parts.append(rescale01(df["bulk_density"]))      # 密度越大，可蚀性↑
    if "soil_organic_carbon" in df.columns:
        K_parts.append(1 - rescale01(df["soil_organic_carbon"]))  # 碳高→稳定，故取 1-归一化
    if "pH" in df.columns:
        K_parts.append(rescale01((pd.to_numeric(df["pH"], errors="coerce") - 7).abs()))
    if "porosity" in df.columns:
        K_parts.append(1 - rescale01(df["porosity"]))
    if "permeability" in df.columns:
        K_parts.append(1 - rescale01(df["permeability"]))
    if "cec" in df.columns:
        # 交换量大→土体保持性强（趋向稳定），作为微弱负相关（这里正向+会放大侵蚀，故取反）
        K_parts.append(1 - rescale01(df["cec"]) * 0.2)

    K = sum(K_parts) / max(1, len(K_parts)) if K_parts else pd.Series(np.zeros(n), index=df.index, dtype=float)

    # LS（仅 slope）
    if "slope" in df.columns:
        s = pd.to_numeric(df["slope"], errors="coerce").clip(lower=0)
        LS = rescale01(np.log1p(s) * (s ** 0.3))
    else:
        LS = pd.Series(np.zeros(n), index=df.index, dtype=float)

    # C（植被覆盖项）
    if "NDVI_mean" in df.columns:
        C = rescale01(1 - df["NDVI_mean"])
    else:
        C = pd.Series(np.full(n, 0.5), index=df.index, dtype=float)  # 中性

    proxy_raw = (1 + R) * (1 + K) * (1 + LS) * (1 + C)
    df[out_name] = zscore(proxy_raw).astype(float)
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="path_in", required=True, help="输入宽表 CSV 路径")
    ap.add_argument("--out", dest="path_out", default="", help="输出 CSV 路径（默认在输入旁加 .enhanced.csv）")
    ap.add_argument("--want", dest="want", default="", help="逗号分隔，期望补齐/派生的列名列表")
    ap.add_argument("--make-y-proxy", dest="make_y_proxy", action="store_true", help="生成 soil_loss_proxy 列")
    ap.add_argument("--y-name", dest="y_name", default="soil_loss_proxy", help="Y 代理列名（默认 soil_loss_proxy）")
    args = ap.parse_args()

    pin = pathlib.Path(args.path_in).resolve()
    if not pin.exists():
        raise SystemExit(f"[ERR] 输入不存在：{pin}")

    pout = pathlib.Path(args.path_out).resolve() if args.path_out else pin.with_suffix(".enhanced.csv")

    df = pd.read_csv(pin)
    # 统一列名
    df.columns = [canon(c) for c in df.columns]

    # 先做基础派生
    added = derive_basic(df)

    # 若指定“想要”的列，则尽力补充（当前能补：annual_total_precip / rainfall_intensity / drought_index）
    want = [w.strip() for w in args.want.split(",") if w.strip()]
    # 这里只做存在/已派生的报告；复杂的特定派生可在此扩展
    want_report = {}
    for w in want:
        want_report[w] = (w in df.columns)

    # Y 代理
    y_added = False
    if args.make_y_proxy:
        y_added = make_y_proxy(df, out_name=args.y_name)

    df.to_csv(pout, index=False)

    summary = {
        "input": str(pin),
        "output": str(pout),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "added_basic": added,           # 哪些基础列被派生/重命名
        "want_report": want_report,     # 你请求的列是否已存在
        "y_proxy_added": y_added,
        "y_name": args.y_name if args.make_y_proxy else None,
        "columns": list(df.columns),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[AUTO] 增强表生成完毕：{pout}")

if __name__ == "__main__":
    main()
