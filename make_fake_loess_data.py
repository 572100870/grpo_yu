# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, pathlib, os

OUTDIR = pathlib.Path("fake_data"); OUTDIR.mkdir(exist_ok=True)
rng = np.random.RandomState(42)

N_LOC = 27
YEARS = list(range(2010, 2030))  # 20 年
DAYS  = pd.date_range("2010-01-01", "2029-12-31", freq="D")

def gen_terrain():
    loc = np.arange(1, N_LOC+1)
    slope = rng.gamma(4., 5., size=N_LOC) + 3     # 约 5~30
    elevation = rng.normal(1200, 400, size=N_LOC) # 海拔
    soc = np.clip(rng.normal(1.2, 0.3, size=N_LOC), 0.2, 3.0) # 土壤有机碳
    ph = np.clip(rng.normal(7.0, 0.6, size=N_LOC), 4.5, 8.5)
    return pd.DataFrame({
        "location_id": loc,
        "slope": slope,
        "elevation": elevation,
        "soil_organic_carbon": soc,
        "pH": ph
    })

def gen_vegetation():
    rows = []
    landuse_choices = ["cropland","forest","grassland"]
    for y in YEARS:
        for loc in range(1, N_LOC+1):
            # NDVI 与 landuse 简单相关
            lu = rng.choice(landuse_choices, p=[0.4, 0.4, 0.2])
            ndvi_mu = 0.35 if lu=="cropland" else (0.55 if lu=="forest" else 0.45)
            ndvi = float(np.clip(rng.normal(ndvi_mu, 0.07), 0.05, 0.85))
            rows.append((loc, y, ndvi, lu))
    veg = pd.DataFrame(rows, columns=["location_id","year","NDVI_mean","landuse"])

    # 新增 cropland_ratio
    base = np.where(veg["landuse"]=="cropland", 0.70, 0.20)
    noise = rng.normal(0, 0.05, size=len(veg))
    veg["cropland_ratio"] = np.clip(base + noise, 0.0, 1.0)
    return veg

def gen_climate_daily():
    rows = []
    for d in DAYS:
        y = d.year
        for loc in range(1, N_LOC+1):
            # 构造季节性+地点差异
            season = 10 + 8*np.sin(2*np.pi*(d.timetuple().tm_yday)/365.0)
            loc_bias = rng.normal(0, 2.0)
            precip = max(0.0, rng.gamma(2., 2.) + season*0.2 + loc_bias)
            # 用 precip 近似当日“1日最大雨量”（简化）
            rows.append((loc, d.strftime("%Y-%m-%d"), float(precip), float(precip)))
    return pd.DataFrame(rows, columns=["location_id","date","precip_mm","max_1day_rain_mm"])

def gen_soil_loss(terrain, climate_daily):
    # 利用 slope 与降雨强度的年统计，造一个“有因果味”的 soil_loss_rate
    cld = climate_daily.copy()
    cld["date"] = pd.to_datetime(cld["date"])
    cld["year"] = cld["date"].dt.year
    ann = cld.groupby(["location_id","year"]).agg(
        annual_total_precip=("precip_mm","sum"),
        rainfall_intensity=("max_1day_rain_mm","max")
    ).reset_index()

    df = ann.merge(terrain, on="location_id", how="left")
    # 合成 soil_loss_rate：正向依赖 slope 与 rainfall_intensity + 噪声
    mu = 0.02*df["annual_total_precip"]/10 + 0.6*df["slope"] + 2.0*df["rainfall_intensity"]
    noise = rng.normal(0, 5.0, size=len(df))
    soil_loss = np.clip(mu/50 + noise, 0.0, None)
    out = df[["location_id","year"]].copy()
    out["soil_loss_rate"] = soil_loss
    return out

def main():
    terrain = gen_terrain()
    vegetation = gen_vegetation()
    climate_daily = gen_climate_daily()
    soil_loss = gen_soil_loss(terrain, climate_daily)

    terrain.to_csv(OUTDIR/"terrain.csv", index=False)
    vegetation[["location_id","year","NDVI_mean","landuse","cropland_ratio"]].to_csv(OUTDIR/"vegetation.csv", index=False)
    climate_daily.to_csv(OUTDIR/"climate_daily.csv", index=False)
    soil_loss.to_csv(OUTDIR/"soil_loss_annual.csv", index=False)
    print("[OK] Wrote:", ", ".join(str(p) for p in OUTDIR.glob("*.csv")))

if __name__ == "__main__":
    main()
