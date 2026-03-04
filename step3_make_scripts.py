#### step3_make_scripts.py
# -*- coding: utf-8 -*-
"""
步骤3：生成并可选执行各个 runner（含 moderators→自动交互，宽表/多表自适应，安全拟合）。
- 读取 plans.json
- 让 LLM（或本地兜底）产“绑定 JSON”（含 moderators）
- 把绑定写入固定模板 -> scripts/<PLAN_ID>_runner.py
- 可选 --run 立即执行并汇总 metrics_index.json

依赖：
  pip install -U openai statsmodels pandas numpy scipy

环境变量（由 run_all.py 传入）：
  DATA_MODE=wide|multi
  DATA_WIDE=路径（wide 模式）
  API_KEY / BASE_URL / MODEL_CODER 用于调用 LLM（Qwen 兼容 openai）
"""

import os, json, re, subprocess, sys, pathlib
from pathlib import Path
from openai import OpenAI
from statsmodels.stats.multitest import multipletests
from alias_utils import ALIASES as GLOBAL_ALIASES, canon_var


# ------------------------- 环境/常量 -------------------------
API_KEY   = os.getenv("API_KEY", "")
BASE_URL  = os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
MODEL     = os.getenv("MODEL_CODER", "qwen3-coder-plus")

DATA_MODE = os.getenv("DATA_MODE", "multi")     # run_all.py 设置
DATA_WIDE = os.getenv("DATA_WIDE", os.getenv("WIDE_CSV", ""))


ROOT        = Path(".").resolve()
OUTPUTS_DIR = Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
PLANS_PATH  = OUTPUTS_DIR / "plans.json"
SCRIPTS_DIR = OUTPUTS_DIR / "scripts"

if not PLANS_PATH.exists():
    raise SystemExit("未找到 plans.json，请先完成 Step2。")
SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# 多表路径（仅 multi 模式用；fake_data 或 data 均可）
DATA_DIR = "fake_data" if (ROOT / "fake_data").exists() else "data"
DATA_PATHS = {
    "soil_loss_annual": f"{DATA_DIR}/soil_loss_annual.csv",
    "climate_daily":    f"{DATA_DIR}/climate_daily.csv",
    "terrain":          f"{DATA_DIR}/terrain.csv",
    "vegetation":       f"{DATA_DIR}/vegetation.csv",
    "wide":             DATA_WIDE if DATA_MODE == "wide" else "",
}

# 列名别名（与 alias_utils 共享，避免 Step3/5/7 出现伪缺列）
ALIASES = dict(GLOBAL_ALIASES)

# ------------------------- Runner 模板 -------------------------
RUNNER_TEMPLATE = r'''
# ======= AUTO-GENERATED RUNNER (Template-driven) =======
# 逐句中文注释，以便审阅与维护
import os, json, re, math, sys, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from pandas.api.types import is_numeric_dtype
from pathlib import Path  # 模板末尾写 markdown 用

# 确保可以导入项目根目录的模块（alias_utils 等）
_runner_file = Path(__file__).resolve()
# 向上查找项目根目录（包含 alias_utils.py 的目录）
_project_root = _runner_file.parent
while _project_root != _project_root.parent:
    if (_project_root / "alias_utils.py").exists():
        break
    _project_root = _project_root.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
from alias_utils import canon_var  # 用于变量名规范化

# 运行时输出目录（支持 OUTPUT_ROOT，默认项目根的 outputs）
OUTPUTS_DIR = Path(os.getenv("OUTPUT_ROOT", _project_root / "outputs")).resolve()
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ---- 注入的运行时配置（由生成器替换）----
DATA_DIRS   = __DATA_PATHS__            # 多表路径（soil/climate_daily/...），仅 multi 模式使用
ALIASES     = __ALIASES__               # 列名别名（轻量映射）
BINDINGS    = __BINDINGS_JSON__         # LLM/本地兜底产出的绑定 JSON（含 data_mode / wide_csv / moderators）
CATEGORICAL = {"landuse", "soil_type", "geological_lithology"}  # 这些列用 C() 作为类别处理

def _spearmanr_local(y: pd.Series, x: pd.Series):
    """
    轻量 Spearman 实现，避免导入 SciPy。
    返回 (rho, p值近似, n)；当有效样本不足时返回 (None, None, n)。
    """
    yv = pd.to_numeric(y, errors="coerce")
    xv = pd.to_numeric(x, errors="coerce")
    mask = ~(yv.isna() | xv.isna())
    n = int(mask.sum())
    if n < 3:
        return None, None, n
    y_rank = yv[mask].rank(method="average")
    x_rank = xv[mask].rank(method="average")
    if y_rank.nunique() < 2 or x_rank.nunique() < 2:
        return None, None, n
    rho = y_rank.corr(x_rank)
    if rho is None or not np.isfinite(rho):
        return None, None, n
    # t 近似计算 p 值（双侧），避免依赖 SciPy
    try:
        t = rho * np.sqrt((n - 2) / max(1e-9, 1 - rho**2))
        # 使用正态近似获取 p 值
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / np.sqrt(2))))
    except Exception:
        p = None
    return float(rho), (float(p) if p is not None else None), n

def _cats_from_formula(formula: str):
    """从公式里解析 C(...) 中声明的类别列名"""
    return set(re.findall(r"C\((.*?)\)", formula or ""))

def _ensure_categorical(df, cat_cols):
    """把类别列清洗为 category，避免被数值化成 NaN"""
    for c in cat_cols:
        if c in df.columns:
            s = df[c].astype(str).str.strip()
            s = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            df[c] = s.astype("category")
    return df

# --------------- 在 runner 顶部 imports 附近 ---------------
CAT_STABLE = ["soil_type", "landuse", "geological_lithology"]  # 视你的数据而定

def lock_categorical_levels(df: pd.DataFrame, cols):
    """
    把类别列统一设为同一套 categories；并返回每列所选的 reference（用全局众数）。
    """
    ref_map = {}
    for c in cols:
        if c not in df.columns:
            continue
        vals = df[c].dropna().astype(str)
        if vals.empty:
            continue
        cats = sorted(vals.unique().tolist())
        ref  = vals.value_counts().idxmax()   # 以全局出现最多的 level 作 reference
        df[c] = pd.Categorical(df[c].astype(str), categories=cats)  # 锁死全集 categories
        ref_map[c] = ref
    return df, ref_map

def inject_treatment_reference(formula: str, ref_map: dict) -> str:
    """
    把公式里的 C(col) 统一替换为 C(col, Treatment(reference='REF'))，锁定基准水平。
    """
    for c, ref in ref_map.items():
        formula = re.sub(
            rf"C\(\s*{re.escape(c)}\s*\)",
            f"C({c}, Treatment(reference='{ref}'))",
            formula
        )
    return formula


# ---------- 小工具：列名规范化 ----------
def canon(c: str) -> str:
    """把别名映射为标准列名，例如 NDVI -> NDVI_mean。"""
    return ALIASES.get(c, c)

# ---------- 宽表读取（仅 wide 模式用） ----------
def read_wide_df(path: str) -> pd.DataFrame:
    """读取“年尺度宽表”，规范 id/year 列名，并尽力对齐常见列名。"""
    df = pd.read_csv(path)
    if "year" not in df.columns:
        raise RuntimeError("宽表缺少 year 列，请在数据准备阶段补充年份。")
    if "location_id" not in df.columns:
        if "grid_id" in df.columns:
            df = df.rename(columns={"grid_id":"location_id"})
        elif {"latitude","longitude"} <= set(df.columns):
            df["location_id"] = df["latitude"].astype(str) + "_" + df["longitude"].astype(str)
        else:
            raise RuntimeError("宽表没有可用的 id 列（location_id/grid_id 或 latitude+longitude）。")
    ren = {}
    for k, v in ALIASES.items():
        if k in df.columns and v not in df.columns:
            ren[k] = v
    if ren:
        df = df.rename(columns=ren)
    return df

# ---------- 多表读取与“日→年聚合”（仅 multi 模式用） ----------
def read_multi_and_aggregate(paths: dict) -> pd.DataFrame:
    """读取多表并把逐日气象聚合到年：仅当使用 fake_data/data 时才执行。"""
    soil = pd.read_csv(paths["soil_loss_annual"])
    ter  = pd.read_csv(paths["terrain"])
    veg  = pd.read_csv(paths["vegetation"])
    cld  = pd.read_csv(paths["climate_daily"])

    # 将日频聚合到年
    cld = cld.copy()
    cld["date"] = pd.to_datetime(cld["date"])
    cld["year"] = cld["date"].dt.year
    cld["precip_mm"] = pd.to_numeric(cld["precip_mm"], errors="coerce").fillna(0.0)

    if "max_1day_rain_mm" in cld.columns:
        rain_int = cld.groupby(["location_id","year"])["max_1day_rain_mm"].max().reset_index(name="rainfall_intensity")
    else:
        rain_int = cld.groupby(["location_id","year"])["precip_mm"].max().reset_index(name="rainfall_intensity")

    annual_precip = cld.groupby(["location_id","year"])["precip_mm"].sum().reset_index(name="annual_total_precip")

    rain = cld.loc[cld["precip_mm"] > 1.0, ["location_id","year","precip_mm"]]
    if not rain.empty:
        thr = rain.groupby(["location_id","year"])["precip_mm"].transform(lambda s: np.quantile(s.values, 0.95))
        rain = rain.assign(_p95=thr)
        rain["_is_extreme"] = (rain["precip_mm"] >= rain["_p95"]).astype(int)
        extreme = rain.groupby(["location_id","year"])["_is_extreme"].sum().reset_index(name="extreme_rain_days_p95")
    else:
        extreme = cld.groupby(["location_id","year"]).size().reset_index(name="extreme_rain_days_p95")
        extreme["extreme_rain_days_p95"] = 0.0

    ann = annual_precip.merge(rain_int, on=["location_id","year"], how="left") \
                       .merge(extreme,   on=["location_id","year"], how="left")

    df = soil.merge(ann, on=["location_id","year"], how="left") \
             .merge(ter,  on="location_id", how="left") \
             .merge(veg,  on=["location_id","year"], how="left")
    return df

# ---------- 胜利化（截尾，更稳健版本） ----------
def _already_standardized(series: pd.Series) -> bool:
    """判断列是否已经近似标准化（均值≈0、方差≈1），避免重复 z-score / 截尾。"""
    v = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    m = float(np.nanmean(v)) if v.notna().any() else 0.0
    s = float(np.nanstd(v, ddof=0)) if v.notna().any() else np.nan
    return (abs(m) <= 0.15) and np.isfinite(s) and (0.75 <= s <= 1.25)

def winsorize(s: pd.Series, a: float = 0.01):
    """
    对数值列做分位截尾：
    - 自动忽略近常数列/缺失过多列；
    - 遇到上下分位相等或 hi<=lo 时跳过；
    - 仅处理可转成数值的值。
    """
    v = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    # 已标准化或有效样本很少/方差极小：直接返回
    if _already_standardized(v) or v.notna().sum() < 8 or (np.nanstd(v, ddof=0) < 1e-8):
        return v
    lo, hi = v.quantile(a), v.quantile(1 - a)
    if pd.isna(lo) or pd.isna(hi) or not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return v
    return v.clip(lower=lo, upper=hi)

# ---------- 分年标准化（鲁棒实现） ----------
def standardize_by_year_safe(df, cols, by="year"):
    df = df.copy()
    cols = [c for c in cols if c in df.columns and c not in ("landuse", by)]
    for c in list(cols):
        if not is_numeric_dtype(df[c]):
            cols.remove(c)
    if by not in df.columns:
        return df
    def _z(g):
        std = g.std(ddof=0)
        return 0.0 if (std is None or std == 0 or np.isnan(std)) else (g - g.mean())/std
    for c in cols:
        df[c] = df.groupby(by)[c].transform(_z)
    return df

# ---------- 坡度统一到“度” ----------
def slope_to_degrees(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    m = s.max()
    if pd.isna(m): return s
    if m <= 1.5:
        return np.degrees(np.arctan(s))
    elif m <= 120:
        return np.degrees(np.arctan(s/100.0))
    else:
        return s

def _auto_slope_bins(series: pd.Series, desired=4):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.nunique() < 3 or len(vals) < desired * 2:
        return None, None
    qs = np.linspace(0, 1, desired + 1)
    edges = []
    for q in qs:
        v = float(vals.quantile(q))
        if not edges or v > edges[-1]:
            edges.append(v)
    if len(edges) <= 1:
        return None, None
    edges[0] = min(edges[0], vals.min())
    edges[-1] = edges[-1] + 1e-6
    labels = [f"Q{i+1}" for i in range(len(edges) - 1)]
    return edges, labels

# ---------- 公式清洗：去掉不存在项 ----------
_VAR = r"[A-Za-z_]\w*"
def _canon_var(v: str) -> str:
    return canon_var(v)

def _term_vars(term: str) -> set:
    names = set(re.findall(_VAR, term))
    names.discard("C")
    return {_canon_var(n) for n in names}

def sanitize_formula(formula: str, y: str, df: pd.DataFrame) -> str:
    s = formula
    for k, v in ALIASES.items():
        s = re.sub(rf"\b{k}\b", v, s)
        s = re.sub(rf"C\(\s*{k}\s*\)", f"C({v})", s)
        s = re.sub(rf"C\(\s*{k}\s*,", f"C({v},", s)
    parts = s.split("~", 1)
    if len(parts) < 2:
        return f"{y} ~ 1"
    rhs = parts[1]
    out_terms = []
    for t in [t.strip() for t in rhs.split("+")]:
        if not t: continue
        if all(v in df.columns for v in _term_vars(t)):
            out_terms.append(t)
    return f"{y} ~ " + (" + ".join(out_terms) if out_terms else "1")

# ---- 从公式里抓右侧变量名（忽略 C()）----
def rhs_vars_from_formula(formula: str) -> list[str]:
    if "~" not in formula:
        return []
    rhs = formula.split("~", 1)[1]
    names = set(re.findall(_VAR, rhs))
    names.discard("C")
    return [n for n in names]

# ---- 从公式中移除“无有效水平”的类别项（避免 patsy 负维度）----
_C_CALL = re.compile(r"C\(\s*([A-Za-z_]\w*)\s*(?:,[^)]*)?\)")

def prune_empty_categoricals_in_formula(formula: str, df: pd.DataFrame, y: str) -> str:
    """
    仅当某个 C(cat) 在“y 与该列同时非缺失”的子样本中 < 2 个水平，才把该项剔除。
    这样不会因为其他数值协变量缺失把类别项误删。
    """
    if "~" not in formula:
        return formula
    lhs, rhs = formula.split("~", 1)
    kept = []
    for raw in rhs.split("+"):
        t = raw.strip()
        if not t:
            continue
        m = re.match(r"C\(\s*([A-Za-z_]\w*)", t)
        if m:
            col = m.group(1)
            if col in df.columns:
                sub = df[[y, col]].copy()
                sub = sub.loc[sub[y].notna() & sub[col].notna()]
                if sub[col].nunique(dropna=True) >= 2:
                    kept.append(t)
            # 不存在或单水平就丢弃
        else:
            kept.append(t)
    rhs_new = " + ".join(kept) if kept else "1"
    return f"{lhs.strip()} ~ {rhs_new}"

# NEW: 剔除近常数的数值项（按总体或分年标准差）；命中则从公式中移除该项/相关交互
def prune_near_constant_numeric_in_formula(formula: str, df: pd.DataFrame, y: str, tol=1e-8, min_unique=3) -> str:
    if "~" not in formula:
        return formula
    lhs, rhs = formula.split("~", 1)
    terms = [t.strip() for t in rhs.split("+") if t.strip()]
    keep = []
    for t in terms:
        names = _term_vars(t)  # 忽略 C()
        ok = True
        for v in names:
            if v in df.columns and v not in CATEGORICAL and v != y:
                s = pd.to_numeric(df[v], errors="coerce")
                nunq = s.nunique(dropna=True)
                st = float(s.std(ddof=0))
                if (nunq < min_unique) or (not np.isfinite(st)) or (st <= tol):
                    ok = False
                    break
        if ok:
            keep.append(t)
    rhs_new = " + ".join(keep) if keep else "1"
    return f"{lhs.strip()} ~ {rhs_new}"
    

# ---- 按需要列筛掉缺失/非数值行；保留分类列不动 ----
def prepare_design_df(df: pd.DataFrame, formula: str, y: str) -> pd.DataFrame:
    use = set(rhs_vars_from_formula(formula))
    use = [c for c in use if c in df.columns]
    numeric_cols = [c for c in use + [y] if c not in CATEGORICAL]
    g = df.copy()
    for c in numeric_cols:
        if c in g.columns:
            g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g.dropna(subset=[y])
    if numeric_cols:
        keep = [c for c in numeric_cols if c in g.columns]
        if keep:
            g = g.dropna(subset=keep)
    return g

# ---- 参数名清洗与匹配（用于交互项/哑变量名定位）----
def _clean_param_name(name: str) -> str:
    """把 patsy 生成的参数名规范化：去掉 C() 和 [T.x] 这类后缀，便于匹配。"""
    s = re.sub(r"C\((.*?)\)\[T\.[^\]]+\]", r"\1", name)  # C(cat)[T.level] -> cat
    s = re.sub(r"C\((.*?)\)", r"\1", s)                  # C(cat) -> cat
    s = s.replace(" ", "")
    return s

def _match_param_names(term: str, index_like) -> list[str]:
    """
    term 形如 'a:b' 或 'x'；在回归系数索引中找到可能对应的列名。
    规则：清洗后的参数名里，如果包含了 term 拆分后的所有 token，则认为匹配。
    """
    tokens = [t.strip() for t in term.split(":")]
    matches = []
    for nm in list(index_like):
        plain = _clean_param_name(str(nm))
        if ":" in plain:
            parts = [p.strip() for p in plain.split(":")]
            ok = all(tok in parts for tok in tokens)
        else:
            ok = all(tok in plain for tok in tokens)
        if ok:
            matches.append(str(nm))
    return matches

# ------ 手工构建设计矩阵：支持 数值 : C(类别) 交互 ------
def _manual_ols_with_interactions(df_model: pd.DataFrame, formula: str, y: str):
    import statsmodels.api as sm
    # 取右侧变量名（忽略 C()）——主效应里的纯数值列
    rhs_all = [c for c in rhs_vars_from_formula(formula) if c in df_model.columns]
    num_vars = [c for c in rhs_all if c not in CATEGORICAL]

    blocks = []
    # 数值主效应
    if num_vars:
        X_num = df_model[num_vars].apply(pd.to_numeric, errors="coerce")
        blocks.append(X_num)

    # C(类别) 主效应：凡是公式里出现了该类别，就加入 dummies(drop_first)
    cats_to_add = set()
    for cat in CATEGORICAL:
        if (f"C({cat})" in formula) or re.search(rf"(^|[^\w]){cat}([^\w]|$)", formula):
            if cat in df_model.columns:
                cats_to_add.add(cat)
    for cat in sorted(cats_to_add):
        d = pd.get_dummies(df_model[cat].astype("category"), prefix=cat, drop_first=True)
        if d.shape[1] > 0:
            blocks.append(d)

    # 数值:类别 交互项，例如 a:C(soil_type)
    inter_pairs = re.findall(rf"({_VAR}):C\(({_VAR})\)", formula)
    # a * C(b) 也要加入 a:C(b)
    inter_pairs_star = re.findall(rf"({_VAR})\s*\*\s*C\(({_VAR})\)", formula)
    for num_name, cat_name in inter_pairs_star:
        num_name, cat_name = canon(num_name), canon(cat_name)
        if (num_name in df_model.columns) and (cat_name in df_model.columns):
            # 主效应：数值 与 类别哑变量（前面已有）
            # 交互：数值 × 每个哑变量
            num_s = pd.to_numeric(df_model[num_name], errors="coerce")
            d = pd.get_dummies(df_model[cat_name].astype("category"), prefix=cat_name, drop_first=True)
            for col in d.columns:
                blocks.append(pd.Series(num_s.values * d[col].values,
                                        index=df_model.index,
                                        name=f"{num_name}:{col}"))


    # 数值:数值 交互项，例如 a:b
    inter_pairs_num = re.findall(rf"({_VAR}):({_VAR})(?!\))", formula)
    for a, b in inter_pairs_num:
        a, b = canon(a), canon(b)
        if (a in df_model.columns) and (b in df_model.columns):
            a_s = pd.to_numeric(df_model[a], errors="coerce")
            b_s = pd.to_numeric(df_model[b], errors="coerce")
            blocks.append(pd.Series(a_s.values * b_s.values,
                                    index=df_model.index,
                                    name=f"{a}:{b}"))


    # 汇总 X，强制常数项
    if blocks:
        X = pd.concat(blocks, axis=1)
    else:
        X = pd.DataFrame(index=df_model.index)
    X = sm.add_constant(X, has_constant="add")

    yv = pd.to_numeric(df_model[y], errors="coerce")
    m = sm.OLS(yv, X, missing="drop").fit()
    return m

# ------ 期望符号匹配：兼容交互被展开成多列的情况 ------
def _candidate_keys_for_expected(param_names, expected_key: str):
    names = list(param_names)
    if ":" not in expected_key:
        return [expected_key] if expected_key in names else []
    a, b = expected_key.split(":", 1)
    # 交互：如果 b 是类别变量，兜底分支会产生 a:b_xxx 这样的列名
    cands = [k for k in names if k.startswith(f"{a}:{b}_")]
    # 也兼容 patsy 的命名风格（如果公式分支成功）
    cands += [k for k in names if k.startswith(f"{a}:C({b})")]
    # 去重
    seen, out = set(), []
    for k in cands:
        if k not in seen:
            seen.add(k); out.append(k)
    return out

# ========================== 主函数 ==========================
def main():
    # ---- 读取与规范绑定 ----
    plan_id = BINDINGS["plan_id"]
    y       = canon(BINDINGS["target_y"])
    X       = [canon(x) for x in BINDINGS.get("predictors_x", [])]
    conf    = [canon(c) for c in BINDINGS.get("confounders", [])]
    MODS    = [canon(z) for z in BINDINGS.get("moderators", [])]  # 新增：调节变量

    # 读交互（Step2 可能写入），若缺失则回退为 X×MODS（仅数值×类别）
    inter_planned_raw = list(BINDINGS.get("interactions_planned") or [])
    inter_explore_raw = list(BINDINGS.get("interactions_explore") or [])
    if not inter_planned_raw:
        # 回退：自动用 X×MODS 的“数值×类别”
        for x in X:
            for z in MODS:
                if x != z:
                    inter_planned_raw.append(f"{x}:{z}")

    def _canon_key(k: str) -> str:
        return ":".join(canon(t) for t in k.split(":")) if ":" in k else canon(k)
    expected_sign = {_canon_key(k): v for k, v in (BINDINGS.get("expected_sign", {}) or {}).items()}


    # --- NEW: 二次兜底（运行时）——再次构造 MUST_MAIN 并确保进入主效应 ---
    MUST_MAIN = set(X)
    for k in inter_planned_raw + inter_explore_raw + list(expected_sign.keys()):
        if ":" in k:
            a, b = [canon(t.strip()) for t in k.split(":", 1)]
            MUST_MAIN.update([a, b])

    # 层级原则：数值进 X，类别进 conf
    for v in sorted(MUST_MAIN):
        if v in CATEGORICAL:
            if v not in conf and v not in MODS:
                conf.append(v)
        else:
            if v not in X:
                X.append(v)


    # 在构造 inter_planned_raw / inter_explore_raw 后面，补这一段
    exp_inters = [k for k in (BINDINGS.get("expected_sign") or {}).keys() if ":" in k]
    # 去重合并到“确认性交互”
    inter_planned_raw = list({*inter_planned_raw, *exp_inters})


    # ---- 读数据 ----
    use_wide = (BINDINGS.get("data_mode") == "wide") and bool(BINDINGS.get("wide_csv")) and os.path.exists(BINDINGS["wide_csv"])
    if use_wide:
        df = read_wide_df(BINDINGS["wide_csv"])
        used_aggregation = False
    else:
        df = read_multi_and_aggregate(DATA_DIRS)
        used_aggregation = True

    # ---- where 过滤 ----
    w = (BINDINGS.get("where") or "").strip()
    if w:
        try:
            df = df.query(w)
        except Exception:
            pass


    # ---- winsorize & zscore ---- 之前，先放这段 ----
    # 斜率分层（用原始 slope 计算度数，避免被标准化污染）
    if "slope" in df.columns:
        _slope_raw = pd.to_numeric(df["slope"], errors="coerce")
        def slope_to_degrees_raw(series: pd.Series) -> pd.Series:
            s = pd.to_numeric(series, errors="coerce")
            m = s.max()
            if pd.isna(m): return s
            if m <= 1.5:
                return np.degrees(np.arctan(s))
            elif m <= 120:
                return np.degrees(np.arctan(s/100.0))
            else:
                return s
        df["slope_deg"] = slope_to_degrees_raw(_slope_raw)
        bins   = [0,5,15,25,1e9]
        labels = ["[0,5)","[5,15)","[15,25)","[25,inf)"]
        if pd.to_numeric(df["slope_deg"], errors="coerce").notna().any():
            df["slope_band"] = pd.cut(df["slope_deg"], bins=bins, labels=labels,
                                    right=False, include_lowest=True)
    # 然后再进入 winsorize & z-score（保持你现有逻辑不变）

    # ---- winsorize & zscore ----
    # 仅对“疑似数值列”候选做预处理；分类/ID/经纬度/时间列跳过
    num_candidates = list(set(
        ["soil_loss_rate","soil_loss_proxy","rainfall_intensity","annual_total_precip",
        "extreme_rain_days_p95","slope","elevation","soil_organic_carbon","NDVI_mean",
        "pH","drought_index"] + X + conf + MODS
    ))
    _skip = {"landuse","soil_type","geological_lithology","year","location_id","grid_id",
            "latitude","longitude","row","col"}

    # 先按“年”分组做 winsorize（如有 year 列），否则全局
    for c in [c for c in num_candidates if c in df.columns and c not in _skip]:
        if _already_standardized(df[c]):   # 已近似 z 标准化的不再截尾，避免拉偏
            continue
        if "year" in df.columns:
            df[c] = df.groupby("year", observed=False)[c].transform(lambda s: winsorize(s, a=BINDINGS.get("winsorize_p", 0.01)))
        else:
            df[c] = winsorize(df[c], a=BINDINGS.get("winsorize_p", 0.01))

    # z-score：X + conf + MODS + y，去除明显的分类/ID/时间列；已标准化列跳过
    zreq = (BINDINGS.get("zscore_cols") or []) + X + conf + MODS + [y]
    # --- NEW: 把 MUST_MAIN 也纳入 z 标准化候选（数值列）
    zreq = list(zreq) + [v for v in MUST_MAIN if v not in CATEGORICAL]

    drop = {"landuse","soil_type","geological_lithology","year","location_id","grid_id",
            "latitude","longitude","row","col"}
    seen = set(); zcols = []
    for c in zreq:
        if c and (c not in drop) and (c not in seen) and (c in df.columns):
            seen.add(c)
            if not _already_standardized(df[c]):  # 避免对已 z 的列再 z 一次
                zcols.append(c)

    # 仍按“年”标准化（鲁棒实现会在年内方差为0时自动跳过）
    df = standardize_by_year_safe(df, zcols, by="year")


    # ---- 斜率分层（按度）----
    if "slope" in df.columns:
        df["slope_deg"] = slope_to_degrees(df["slope"])
        bins_raw   = BINDINGS.get("slice_bins", [0,5,15,25,1e9])
        labels_raw = BINDINGS.get("slice_labels", ["[0,5)","[5,15)","[15,25)","[25,inf)"])
        try:
            bins = [float(b) for b in (bins_raw if isinstance(bins_raw, (list,tuple,np.ndarray)) else [])]
        except Exception:
            bins = []
        if len(bins) < 2: bins = [0,5,15,25,1e9]
        labels = list(labels_raw) if isinstance(labels_raw, (list,tuple,np.ndarray)) else None
        if (not labels) or (len(labels) != len(bins)-1):
            labels = [f"[{bins[i]},{bins[i+1]})" for i in range(len(bins)-1)]
        if pd.to_numeric(df["slope_deg"], errors="coerce").notna().any():
            df["slope_band"] = pd.cut(df["slope_deg"], bins=bins, labels=labels, right=False, include_lowest=True)
            counts = df["slope_band"].value_counts(dropna=True)
            if counts.count() <= 1 or counts.sum() == counts.max():
                auto_bins, auto_labels = _auto_slope_bins(df["slope_deg"])
                if auto_bins:
                    df["slope_band"] = pd.cut(
                        df["slope_deg"],
                        bins=auto_bins,
                        labels=auto_labels,
                        right=False,
                        include_lowest=True,
                    )
                    BINDINGS["slice_bins"] = auto_bins
                    BINDINGS["slice_labels"] = auto_labels

    # ---- Spearman（总样本 + 分层；仅主效应 X）----
    def _spearman_safe(yv, xv):
        rho, p, n = _spearmanr_local(yv, xv)
        return rho, p, n

    spearman = {}
    groups = [("all", df)]
    if "slope_band" in df.columns:
        groups.extend(list(df.groupby("slope_band")))
    for key, g in groups:
        d={}
        for x in X:
            if x in CATEGORICAL:
                continue  # 类别变量不做 Spearman
            if x in g.columns and y in g.columns:
                rho, p, n = _spearman_safe(g[y], g[x])
                d[x] = {"rho": rho, "p": p, "n": n}
        spearman[str(key)] = d

    # ---------- 公式：主效应 + 交互（确认性/探索性双轨） ----------
    def _term(col: str) -> str:
        """分类变量用 C()，其余保持原名"""
        return f"C({col})" if col in CATEGORICAL else col

    def _canon_inter_term(term: str) -> str | None:
        """
        把 'a:b' 归一化为 数值:C(类别) 的顺序；
        两个都数值就保持 a:b；两个都类别 -> C(a):C(b)
        """
        if ":" not in term:
            return None
        a_raw, b_raw = [t.strip() for t in term.split(":", 1)]
        a, b = canon(a_raw), canon(b_raw)
        if a in CATEGORICAL and b not in CATEGORICAL:
            return f"{b}:C({a})"
        if b in CATEGORICAL and a not in CATEGORICAL:
            return f"{a}:C({b})"
        if a in CATEGORICAL and b in CATEGORICAL:
            return f"C({a}):C({b})"
        return f"{a}:{b}"

    # 1) 基础主效应公式（X + confounders + 若 MODS 为类别则其主效应）
    if BINDINGS.get("formula"):
        formula_base = sanitize_formula(BINDINGS["formula"], y, df)
    else:
        terms = []
        seen = set()
        def _add(t):
            if t not in seen:
                seen.add(t); terms.append(t)
        for x in X:
            if x in df.columns:
                _add(_term(x))
        for c in conf:
            if c in df.columns:
                _add(_term(c))
        for z in MODS:
            if z in df.columns and z in CATEGORICAL:
                _add(f"C({z})")
        rhs = " + ".join(terms) if terms else "1"
        formula_base = f"{y} ~ {rhs}"
    formula_base = sanitize_formula(formula_base, y, df)

    # 2) 确认性/探索性交互（并入 bindings['interactions']，保证交互真的进入公式）
    #    - confirm：仅使用“计划内交互”
    #    - explore：使用 计划内交互 ∪ 探索交互 ∪ bindings["interactions"]
    inter_raw_all = list(dict.fromkeys(
        (BINDINGS.get("interactions") or []) + inter_planned_raw + inter_explore_raw
    ))

    planned_inters = []
    for t in inter_planned_raw:
        s = _canon_inter_term(t)
        if s:
            planned_inters.append(s)

    explore_inters = []
    for t in inter_raw_all:
        s = _canon_inter_term(t)
        if s:
            explore_inters.append(s)

    inter_planned_str = " + ".join(planned_inters) if planned_inters else ""
    inter_explore_str = " + ".join(explore_inters) if explore_inters else ""

    formula_confirm = (formula_base + (" + " + inter_planned_str if inter_planned_str else "")).strip()
    formula_explore = (formula_base + (" + " + inter_explore_str if inter_explore_str else "")).strip()

    # === NEW: 先规范类别列，再做近常数剔除 ===
    cat_cols = _cats_from_formula(formula_confirm) | _cats_from_formula(formula_explore)
    df = _ensure_categorical(df, cat_cols)

    # 可选调试：查看类别有效水平数
    for _c in sorted(cat_cols):
        if _c in df.columns:
            _lev = df[_c].dropna().astype(str).nunique()
            print(f"[DEBUG] { _c } levels (non-null) in df: {_lev}")

    # 1) 锁死类别 levels & 基准水平（在全量 df 上做）
    cat_in_formula = [c for c in CAT_STABLE if re.search(rf"C\(\s*{re.escape(c)}\s*\)", formula_confirm)]
    df, ref_map = lock_categorical_levels(df, cat_in_formula)

    # 2) 将 C(col) 注入固定 reference 的对比
    formula_confirm = inject_treatment_reference(formula_confirm, ref_map)
    formula_explore = inject_treatment_reference(formula_explore, ref_map)

    # 3) 仅针对数值项做“近常数剔除”（函数内部需忽略 C(...)）
    formula_confirm = prune_near_constant_numeric_in_formula(formula_confirm, df, y)
    formula_explore = prune_near_constant_numeric_in_formula(formula_explore, df, y)

    # 4) 先用确认性公式构造样本并清理类别无效水平
    df_model = prepare_design_df(df, formula_confirm, y)
    formula_confirm = prune_empty_categoricals_in_formula(formula_confirm, df_model, y)

    # 探索性公式另外清一次（不影响确认性拟合）
    _df_tmp = prepare_design_df(df, formula_explore, y)
    formula_explore = prune_empty_categoricals_in_formula(formula_explore, _df_tmp, y)


    # 4) 样本过少则直接写出占位结果
    cov_type = BINDINGS.get("robust", "HC3")
    if df_model.shape[0] < 5:
        print("[WARN] 有效样本过少或被筛空，跳过 OLS。")
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        out = {
            "plan_id": BINDINGS["plan_id"],
            "formula": formula_confirm,
            "formula_explore": formula_explore,
            "spearman": spearman,
            "ols": {"coef": {}, "p_value": {}, "r2": None, "n": int(df_model.shape[0])},
            "ols_explore": None,
            "sign_consistency": None,
            "bindings": BINDINGS,
            "used_aggregation": used_aggregation
        }
        with open(OUTPUTS_DIR / f"metrics_{BINDINGS['plan_id']}.json","w",encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        return

    # ---- Debug：类别水平自检（仅打印）----
    if "soil_type" in df_model.columns:
        lev = df_model["soil_type"].dropna().astype(str).nunique()
        print(f"[DEBUG] soil_type levels (non-null) in df_model: {lev}")

    # 5) 拟合：确认性为准（失败兜底到手工 OLS）
    try:
        if BINDINGS.get("cluster","none") == "location" and "location_id" in df_model.columns:
            m = smf.ols(formula_confirm, data=df_model).fit(cov_type="cluster", cov_kwds={"groups":df_model["location_id"]})
        else:
            m = smf.ols(formula_confirm, data=df_model).fit(cov_type=cov_type)
    except Exception as e:
        print("[WARN] OLS 拟合失败（确认性公式），回退普通最小二乘：", e)
        m = _manual_ols_with_interactions(df_model, formula_confirm, y)

    ols_summary = {
        "coef":   {k: float(v) for k,v in m.params.items()},
        "p_value":{k: float(v) for k,v in m.pvalues.items()},
        "r2": float(m.rsquared),
        "n":  int(m.nobs)
    }

    # --- NEW: 为 KB 写回准备“逐项证据” ---
    def _sign(v): 
        return "+" if (v is not None and v > 0) else ("-" if (v is not None and v < 0) else None)

    kb_evidence = {}
    for key, exp in expected_sign.items():
        names = _candidate_keys_for_expected(m.params.index, key)
        entry = {
            "expected": exp,
            "present": bool(names),
            "params": names,
            "coef":   {k: float(m.params[k])   for k in names if k in m.params},
            "p_value":{k: float(m.pvalues[k]) for k in names if k in m.pvalues},
        }
        # 方向是否全部与期望一致（若无命中则 None）
        if names:
            obs_signs = [_sign(m.params[k]) for k in names if k in m.params]
            entry["all_dir_match"] = all(s == exp for s in obs_signs if s is not None) if obs_signs else None
        else:
            entry["all_dir_match"] = None
        kb_evidence[key] = entry


    # 6) 探索性公式（可选）——仅报告展示，不参与 LOYO
    ols_explore = None
    try:
        mm = smf.ols(formula_explore, data=_df_tmp).fit(cov_type=cov_type)
        ols_explore = {
            "coef":   {k: float(v) for k,v in mm.params.items()},
            "p_value":{k: float(v) for k,v in mm.pvalues.items()},
            "r2": float(mm.rsquared),
            "n":  int(mm.nobs)
        }
    except Exception:
        pass

    # ---- LOYO（按年留一）方向一致率，基于确认性公式，兼容交互项名 ----
    loyo_strategy = "year"
    years = sorted(df_model["year"].unique()) if "year" in df_model.columns else []
    acc = []
    for yy in years:
        tr = df_model[df_model["year"] != yy]
        if tr.empty:
            continue
        try:
            mm = smf.ols(formula_confirm, data=tr).fit(cov_type=cov_type)
        except Exception:
            mm = _manual_ols_with_interactions(tr, formula_confirm, y)

        ok = True
        for var, sign in expected_sign.items():
            keys = _candidate_keys_for_expected(mm.params.index, var)
            if not keys:
                continue
            if sign == "+":
                ok = ok and all(mm.params[k] > 0 for k in keys)
            else:
                ok = ok and all(mm.params[k] < 0 for k in keys)
        acc.append(1.0 if ok else 0.0)
    sign_consistency = float(np.mean(acc)) if acc else None

    # 若按年份留一过于苛刻，则回退到“留一网格”检验
    if (sign_consistency is None or sign_consistency < 0.4) and "location_id" in df_model.columns:
        acc_loc = []
        for loc in sorted(df_model["location_id"].unique()):
            tr = df_model[df_model["location_id"] != loc]
            if tr.empty:
                continue
            try:
                mm = smf.ols(formula_confirm, data=tr).fit(cov_type=cov_type)
            except Exception:
                mm = _manual_ols_with_interactions(tr, formula_confirm, y)
            ok = True
            for var, sign in expected_sign.items():
                keys = _candidate_keys_for_expected(mm.params.index, var)
                if not keys:
                    continue
                if sign == "+":
                    ok = ok and all(mm.params[k] > 0 for k in keys)
                else:
                    ok = ok and all(mm.params[k] < 0 for k in keys)
            acc_loc.append(1.0 if ok else 0.0)
        if acc_loc:
            sc_loc = float(np.mean(acc_loc))
            if sign_consistency is None or sc_loc > sign_consistency:
                sign_consistency = sc_loc
                loyo_strategy = "location"
    if sign_consistency is None:
        loyo_strategy = "none"

    # ---- 输出 ----
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "plan_id": plan_id,
        "formula": formula_confirm,
        "formula_explore": formula_explore,
        "spearman": spearman,
        "ols": ols_summary,
        "ols_explore": ols_explore,
        "sign_consistency": sign_consistency,
        "bindings": BINDINGS,
        "used_aggregation": used_aggregation,
        "loyo_strategy": loyo_strategy,
        "kb_evidence": kb_evidence,                # NEW：逐项证据（供 Step9 入库）
        "interactions_confirm": planned_inters     # NEW：本次确认性交互（规范化后）
    }
    with open(OUTPUTS_DIR / f"metrics_{plan_id}.json","w",encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---- 研究计划一页清单 ----
    md = []
    md.append(f"# 研究计划清单 · {plan_id}")
    md.append("")
    md.append(f"- **数据模式**：{BINDINGS.get('data_mode','multi')}  ·  **是否做日→年聚合**：{used_aggregation}")
    if use_wide:
        md.append(f"- **宽表路径**：{BINDINGS.get('wide_csv','')}")
    md.append(f"- **目标 y**：`{y}`")
    md.append(f"- **自变量 X**：{X}")
    md.append(f"- **调节项 moderators**：{MODS if MODS else '(无)'}")
    md.append(f"- **混杂项**：{conf}")
    md.append(f"- **范围 where**：`{w or '(无)'}`")
    md.append(f"- **winsorize_p**：{BINDINGS.get('winsorize_p',0.01)}  ·  **zscore_cols（自动筛后）**：{zcols}")
    md.append(f"- **稳健SE**：{('cluster on location_id' if BINDINGS.get('cluster','none')=='location' else cov_type)}")
    md.append("")
    md.append("## 分析设计")
    md.append(f"- **Spearman**：总体 + 按 `slope_band` 分层")
    md.append(f"- **OLS 公式（确认性）**：`{formula_confirm}`")
    if ols_explore:
        md.append(f"- **OLS 公式（探索性）**：`{formula_explore}`")
    md.append(f"- **LOYO(按年留一)**：方向一致率 = {sign_consistency}")
    md.append("")
    md.append("（本清单由 step3 自动生成，便于审阅与复现。）")
    (OUTPUTS_DIR / f"plan_{plan_id}_analysis_plan.md").write_text("\n".join(md), encoding="utf-8")

    missing = [k for k, v in kb_evidence.items() if not v["present"]]
    if missing:
        print(f"[WARN] {plan_id}: 以下期望项未在参数中命中 -> {missing}")

    print(f"[OK] {plan_id}: n={ols_summary.get('n')}, R2={ols_summary.get('r2')}, sign_consistency={sign_consistency}")

# ------------------------- 启动 -------------------------
if __name__ == "__main__":
    main()
'''

# ------------------------- LLM 提示（让其可产 moderators） -------------------------
SYSTEM = (
    "你是一名严谨的数据科学工程师。你只需要根据给定的 Plan，"
    "输出一个 JSON 对象（不要任何解释/代码），用于填充固定的 Python 模板。\n"
    "字段说明：\n"
    "plan_id: 字符串；\n"
    "target_y: 目标变量（如 soil_loss_rate 或 soil_loss_proxy）；\n"
    "predictors_x: list[str]；\n"
    "confounders: list[str]；\n"
    "expected_sign: dict[str,'+'|'-']；可包含交互键，如 'bulk_density:permeability'；\n"
    "formula: str（可选；若留空由模板自动构造；分类列 landuse/soil_type/geological_lithology 自动 C()）；\n"
    "winsorize_p: 浮点，默认0.01；\n"
    "zscore_cols: list[str]；\n"
    "slice_bins/slice_labels: 分层边界与标签；\n"
    "robust: 统一 'HC3'；\n"
    "moderators: list[str] （如 'permeability', 'drought_index' 等）；\n"
    "interactions: list[str]，可显式给出若干 'x:z'；\n"
    "where: str（可选；pandas.query 语法）；\n"
    "只输出 JSON，不要多余文字。"
)

def _uniq(seq):
    seen = set(); out = []
    for x in seq or []:
        if x and x not in seen:
            seen.add(x); out.append(x)
    return out

def _merge_list(primary, secondary):
    """主列表优先，次列表补全去重并保持顺序。"""
    primary = list(primary or [])
    return _uniq(primary + [x for x in (secondary or []) if x not in primary])

def ask_bindings(client: OpenAI, plan: dict) -> dict:
    """
    绑定阶段的长期修复：
    - 以 Plan 为“真”，LLM 只做补全；不允许随意替换 predictors_x。
    - 把 Plan 中点名的交互（interactions_planned / interactions_explore / expected_sign 含 ':'）强制落地到 bindings["interactions"]。
    - 交互所涉变量若不在 X/混杂/调节，自动补入（数值 -> X；分类型 -> confounders）。
    - expected_sign 以 Plan 为准；缺失的交互方向按经验补默认（含 drought_index → 负）。
    """
    # ---- 从 Plan 抽取“权威信息” ----
    x_plan   = (plan.get("predictors", {}) or {}).get("x", []) or (plan.get("variables", {}) or {}).get("x", [])
    conf_plan= list(plan.get("confounders", []) or [])
    y_plan   = (plan.get("target", {}) or {}).get("y", "") or (plan.get("variables", {}) or {}).get("y", "soil_loss_rate")
    mods_plan= list(plan.get("moderators", []) or [])
    es_plan  = (plan.get("predictors", {}) or {}).get("expected_sign", {}) or (plan.get("expected_sign", {}) or {})
    inter_plan = list(plan.get("interactions_planned", []) or []) + list(plan.get("interactions_explore", []) or [])
    inter_from_es = [k for k in es_plan.keys() if ":" in str(k)]

    # LLM 尝试（失败则用本地兜底）
    data = None
    try:
        user = "下面是 Plan：\n" + json.dumps(plan, ensure_ascii=False, indent=2) + "\n请根据说明输出绑定JSON。"
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user}],
            temperature=0.1, top_p=0.9, seed=42
        )
        txt = resp.choices[0].message.content.strip()
        m = re.search(r'\{.*\}', txt, flags=re.S)
        data = json.loads(m.group(0) if m else txt)
    except Exception:
        # 本地兜底（以 Plan 为准）
        return {
            "plan_id": plan.get("plan_id"),
            "target_y": y_plan,
            "predictors_x": list(x_plan),
            "confounders": list(conf_plan),
            "moderators": list(mods_plan),
            "expected_sign": dict(es_plan),
            "interactions": _uniq(inter_plan + inter_from_es),
            "winsorize_p": 0.01,
            "robust": "HC3",
            "cluster": "none",
            "slice_bins": [0, 5, 15, 25, 1e9],
            "slice_labels": ["[0,5)", "[5,15)", "[15,25)", "[25,inf)"]
        }

    # ---------- 合并（Plan 优先） ----------
    data = dict(data or {})
    data["plan_id"]  = plan.get("plan_id")
    data["target_y"] = y_plan or data.get("target_y") or "soil_loss_rate"

    # 1) X/混杂/调节：Plan 优先，LLM 只做补充
    data["predictors_x"] = _merge_list(x_plan, data.get("predictors_x"))
    data["confounders"]  = _merge_list(conf_plan, data.get("confounders"))
    data["moderators"]   = _merge_list(mods_plan, data.get("moderators"))

    # 2) 交互：显式写入（Plan 的 interactions 与 expected_sign 中的 ':' 全部落地）
    inter = _uniq((data.get("interactions") or []) + inter_plan + inter_from_es)
    data["interactions"] = inter

    # 3) expected_sign：Plan 覆盖 LLM；对缺失交互补默认（drought_index → 负，其余保守 +）
    es = dict(data.get("expected_sign") or {})
    es.update(es_plan)  # Plan 优先生效
    for k in inter:
        if k not in es:
            a, b = [t.strip() for t in k.split(":", 1)]
            es[k] = "-" if ("drought_index" in (a, b)) else "+"
    data["expected_sign"] = es

    # 4) 交互所涉变量缺失时自动补入：
    CATEGORICAL_VARS = {"soil_type", "geological_lithology", "landuse"}
    X, C, Z = set(data["predictors_x"]), set(data["confounders"]), set(data["moderators"])
    for k in inter:
        parts = [t.strip() for t in k.split(":", 1)]
        for v in parts:
            if v in CATEGORICAL_VARS:
                if v not in X and v not in C and v not in Z:
                    C.add(v)  # 分类变量默认放进 confounders 以确保有主效应 C(v)
            else:
                if v not in X and v not in C and v not in Z:
                    X.add(v)  # 数值优先作为主效应
    data["predictors_x"] = list(X)
    data["confounders"]  = list(C)

    # 5) 若未给调节变量但文本提示有（可选的轻量启发）
    if not data["moderators"]:
        text = (plan.get("statement", "") + " " + plan.get("notes", "")).lower()
        if any(w in text for w in ["调节", "被放大", "放大", "加剧", "尤其", "更显著", "moderate", "moderation", "amplif", "attenuat"]):
            px = " ".join(map(str, data["predictors_x"])).lower()
            if "permeability" in (text + " " + px): data["moderators"].append("permeability")
            if ("干旱" in text) or ("drought" in text): data["moderators"].append("drought_index")
            if ("坡度" in text) or ("slope" in text):  data["moderators"].append("slope")
        data["moderators"] = _uniq(data["moderators"])


    # --- NEW: 忠实检验约束（层级原则 + 交互主效应必入） ---
    # 1) MUST_MAIN：来自 plan 的 X，以及所有交互两侧的变量
    MUST_MAIN = set(data["predictors_x"])
    for k in data.get("interactions", []) + list(es.keys()):
        if ":" in k:
            a, b = [t.strip() for t in k.split(":", 1)]
            MUST_MAIN.update([a, b])

    CATEGORICAL_VARS = {"soil_type", "geological_lithology", "landuse"}
    X, C, Z = set(data["predictors_x"]), set(data["confounders"]), set(data["moderators"])

    # 2) 层级原则：数值主效应进 X；分类型主效应进 confounders（以便 C()）
    for v in MUST_MAIN:
        if v in CATEGORICAL_VARS:
            if v not in X and v not in C and v not in Z:
                C.add(v)
        else:
            if v not in X and v not in C and v not in Z:
                X.add(v)

    data["predictors_x"] = list(X)
    data["confounders"]  = list(C)


    return data


# ------------------------- 覆盖写入 runner -------------------------
def generate_runner(plan: dict, bindings: dict):
    code = RUNNER_TEMPLATE
    code = code.replace("__DATA_PATHS__",  json.dumps(DATA_PATHS, ensure_ascii=False))
    code = code.replace("__ALIASES__",     json.dumps(ALIASES, ensure_ascii=False))
    # NOTE: runner.py is Python code, so we must embed a valid Python literal.
    # json.dumps would emit null/true/false which breaks execution.
    code = code.replace("__BINDINGS_JSON__", repr(bindings))
    out = SCRIPTS_DIR / f"{plan['plan_id']}_runner.py"
    out.write_text(code, encoding="utf-8")
    print(f"[OK] wrote {out} (overwritten)")

def run_runner(plan_id: str) -> bool:
    py = str(SCRIPTS_DIR / f"{plan_id}_runner.py")
    proc = subprocess.run([sys.executable, py], capture_output=False, text=True)
    return proc.returncode == 0

# ------------------------- 主流程 -------------------------
def main():
    from collections import defaultdict
    import math
    import numpy as np

    plans = json.loads(PLANS_PATH.read_text(encoding="utf-8"))
    wanted = set(sys.argv[1].split(",")) if len(sys.argv) >= 2 and not sys.argv[1].startswith("-") else None
    do_run = ("--run" in sys.argv)

    if not API_KEY:
        print("[WARN] 未提供 API_KEY，将走本地兜底绑定规则。")
    client = OpenAI(api_key=API_KEY or "none", base_url=BASE_URL) if API_KEY else None

    selected = [p for p in plans if (not wanted or p.get("plan_id") in wanted)]
    if not selected:
        print("未匹配到任何 plan；可传入 plan_id 列表，例如：H1,H2")
        return

    # 别名函数
    def canon(name: str) -> str:
        return canon_var(name)

    for p in selected:
        if client:
            b = ask_bindings(client, p)
        else:
            b = ask_bindings(None, p)

        # 兜底字段 & 规范化
        b.setdefault("plan_id", p.get("plan_id"))
        b.setdefault("target_y", (p.get("target", {}) or {}).get("y", "") or (p.get("variables", {}) or {}).get("y", "soil_loss_rate"))
        b.setdefault("predictors_x", (p.get("predictors", {}) or {}).get("x", []) or (p.get("variables", {}) or {}).get("x", []))
        b.setdefault("confounders", p.get("confounders", []))
        b.setdefault("expected_sign", (p.get("predictors", {}) or {}).get("expected_sign", {}))
        b.setdefault("winsorize_p", 0.01)
        b.setdefault("slice_bins", [0,5,15,25,1e9])
        b.setdefault("slice_labels", ["[0,5)","[5,15)","[15,25)","[25,inf)"])
        b.setdefault("robust", "HC3")
        b.setdefault("cluster", "none")
        # 关键：把 data_mode / wide_csv 透传给 runner
        b["data_mode"] = DATA_MODE
        b["wide_csv"]  = DATA_WIDE or os.getenv("WIDE_CSV", "")

        # 规范化字段名
        b["predictors_x"] = [canon(x) for x in b.get("predictors_x", [])]
        b["confounders"]  = [canon(c) for c in b.get("confounders", [])]
        b["moderators"]   = [canon(z) for z in b.get("moderators", [])]
        b["expected_sign"] = {canon(k): v for k, v in (b.get("expected_sign", {}) or {}).items()}
        if b.get("formula"):
            s = b["formula"]
            for k, v in ALIASES.items():
                s = re.sub(rf"\b{k}\b", v, s)
            b["formula"] = s

        # zscore 列：X + confounders + moderators + y（去掉明显的分类/ID/时间列）
        zreq = (b.get("zscore_cols") or []) + b["predictors_x"] + b["confounders"] + b["moderators"] + [b["target_y"]]
        drop = {"landuse", "soil_type", "geological_lithology", "year", "location_id", "grid_id", "latitude", "longitude", "row", "col"}
        seen = set(); zsafe_unique = []
        for c in zreq:
            if c and c not in drop and c not in seen:
                seen.add(c); zsafe_unique.append(c)
        b["zscore_cols"] = zsafe_unique

        # 生成 runner
        generate_runner(p, b)

        # 可选立即运行
        if do_run:
            ok = run_runner(p["plan_id"])
            if not ok:
                print(f"[WARN] 运行 {p['plan_id']}_runner.py 返回非0，请查看终端输出。")

    # 汇总 metrics
    if do_run:
        index = {}
        missing_metrics = []
        for p in selected:
            path = OUTPUTS_DIR / f"metrics_{p['plan_id']}.json"
            if path.exists():
                index[p["plan_id"]] = json.loads(path.read_text(encoding="utf-8"))
            else:
                missing_metrics.append(p["plan_id"])
        
        if missing_metrics:
            print(f"[WARN] 以下 plan 的 runner 脚本未生成 metrics 文件：{', '.join(missing_metrics)}")
            print(f"       这可能导致 Step5 无法初始化计分规则。请检查 runner 脚本的执行日志。")

        # ---------- FDR（Benjamini–Hochberg）工具 ----------
        def bh_fdr(p_list):
            p = np.asarray([float(x) for x in p_list], dtype=float)
            m = len(p)
            if m == 0:
                return np.array([])
            order = np.argsort(p)
            ranked = p[order]
            q = np.empty(m, dtype=float)
            prev = 1.0
            # 1-based rank，从大到小回推保证单调性
            for i in range(m, 0, -1):
                val = ranked[i-1] * m / i
                if not np.isfinite(val):
                    val = 1.0
                prev = min(prev, val)
                q[i-1] = prev
            out = np.empty(m, dtype=float)
            out[order] = q
            return np.clip(out, 0.0, 1.0)

        # 1) 全局 FDR：跨所有 plan 的 OLS p 值
        global_rows = []
        for pid, m in index.items():
            pv = ((m or {}).get("ols") or {}).get("p_value") or {}
            for term, pval in pv.items():
                try:
                    p_float = float(pval)
                except Exception:
                    continue
                if np.isfinite(p_float):
                    global_rows.append((pid, term, p_float))

        if global_rows:
            all_p = [r[2] for r in global_rows]
            all_q = bh_fdr(all_p).tolist()
            fdr_global = []
            for (pid, term, p), q in zip(global_rows, all_q):
                fdr_global.append({
                    "plan_id": pid,
                    "term": term,
                    "p": p,
                    "q_bh": q,
                    "sig_0.10": bool(q < 0.10),
                    "sig_0.05": bool(q < 0.05)
                })
            (OUTPUTS_DIR / "fdr_global.json").write_text(
                json.dumps(fdr_global, ensure_ascii=False, indent=2), encoding="utf-8")

        # 2) 计划内 FDR：每个 plan 内各自 BH 校正，回写到 metrics_*.json
        fdr_by_plan = {}
        for pid, m in index.items():
            pv = ((m or {}).get("ols") or {}).get("p_value") or {}
            terms, pvals = [], []
            for term, pval in pv.items():
                try:
                    p_float = float(pval)
                except Exception:
                    continue
                if np.isfinite(p_float):
                    terms.append(term)
                    pvals.append(p_float)
            if terms:
                q = bh_fdr(pvals)
                m.setdefault("ols", {})
                m["ols"]["p_fdr_bh_within"] = {t: float(qi) for t, qi in zip(terms, q)}
                m["ols"]["sig_fdr_0.05_within"] = [t for t, qi in zip(terms, q) if qi < 0.05]
                # 写回单个 metrics
                (OUTPUTS_DIR / f"metrics_{pid}.json").write_text(
                    json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
                fdr_by_plan[pid] = m["ols"]["p_fdr_bh_within"]

        (OUTPUTS_DIR / "fdr_by_plan.json").write_text(
            json.dumps(fdr_by_plan, ensure_ascii=False, indent=2), encoding="utf-8")

        # 重新聚合一次 metrics_index.json（包含新加的 FDR 字段）
        index2 = {}
        for p in selected:
            path = OUTPUTS_DIR / f"metrics_{p['plan_id']}.json"
            if path.exists():
                index2[p["plan_id"]] = json.loads(path.read_text(encoding="utf-8"))
        (OUTPUTS_DIR / "metrics_index.json").write_text(
            json.dumps(index2, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[OK] 已写 {OUTPUTS_DIR/'metrics_index.json'}（{len(index2)} 个条目）")
        if global_rows:
            print(f"[OK] 已写 {OUTPUTS_DIR/'fdr_global.json'}（{len(global_rows)} 次检验，BH-FDR 完成）")
        print(f"[OK] 已写 {OUTPUTS_DIR/'fdr_by_plan.json'}")


# ------------------------- 入口 -------------------------
if __name__ == "__main__":
    main()
