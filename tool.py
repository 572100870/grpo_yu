# 小片段（在你熟悉的 python 环境里跑一下）
import pandas as pd
df = pd.read_csv("yu_data/黄河地区_10km_2022-2024_子区域数据.enhanced.csv")
print("存在列：", "soil_type" in df.columns)
print("非空个数：", df["soil_type"].notna().sum())
print("唯一水平数：", df["soil_type"].nunique(dropna=True))
print(df["soil_type"].value_counts(dropna=False).head(10))
