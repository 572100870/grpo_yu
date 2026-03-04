# -*- coding: utf-8 -*-
"""
step1_make_hypotheses.py — 自动探测数据源（宽表 or fake_data），生成可检验假说
- --n N（默认 5）
- --append 追加至现有 hypotheses.json 并续号
- --target-y （默认 soil_loss_rate），缺列也不中断，仅记录缺失清单
- --auto-complement（仅宽表）缺列时调用 compute_complementary_index.py 自动补列+构造Y代理

【当前策略】仅接入“知识库 KB”：
- 读取 outputs/knowledge_base.json：把已归纳知识注入提示（软/硬约束均可由提示承担）
- （可选）读取 outputs/hypotheses_seed.json 作为“示例假说”，仅作风格参考，不做变量级引导
- 不读取/不使用 ban/boost/under_explored/conflicts 等“变量级反馈”
- 生成后依据 KB：
    - 补齐缺失的 expected_sign
    - 若与 KB 符号冲突，则自动改回 KB 方向

输出：
  - hypotheses_raw.txt（LLM 原始输出）
  - hypotheses.json（规范化）
  - outputs/data_requirements.json（本轮所需列存在/缺失清单）
"""
import sys, os, re, json, pathlib, argparse, csv, shutil
import pandas as pd
from pandas.api.types import is_numeric_dtype
from openai import OpenAI
import subprocess  # 调用补列脚本
from typing import Tuple, Set, Dict, List
from pathlib import Path
import datetime
import time

# ---------- 基础路径 ----------
ROOT = pathlib.Path(__file__).resolve().parent
FAKE = ROOT / "fake_data"
YU   = ROOT / "yu_data"

# ---- 动态输出路径（按 target_y 分桶） ----
BASE_OUT = pathlib.Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
OUT_RAW  = BASE_OUT / "hypotheses_raw.txt"
OUT_JSON = BASE_OUT / "hypotheses.json"
OUT_REQ  = BASE_OUT / "data_requirements.json"
EVO_PROMPT_MD  = BASE_OUT / "step1_evo_prompt.md"
EVO_ACTION_MD  = BASE_OUT / "step1_evo_actions.md"
KB_PATH        = BASE_OUT / "knowledge_base.json"
SEEDS_PATH     = BASE_OUT / "hypotheses_seed.json"
TARGET_OUT_DIR = BASE_OUT

def set_paths_for_target(target_y: str):
    """根据 target_y 重定向输出与知识库路径，按目标变量分桶"""
    global OUT_RAW, OUT_JSON, OUT_REQ, EVO_PROMPT_MD, EVO_ACTION_MD, KB_PATH, SEEDS_PATH, TARGET_OUT_DIR
    base = BASE_OUT
    # 若 BASE_OUT 已经是某个 target_y 的专属目录，则不再追加一层
    if base.name == target_y:
        TARGET_OUT_DIR = base
    else:
        TARGET_OUT_DIR = base / target_y
    TARGET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RAW = TARGET_OUT_DIR / "hypotheses_raw.txt"
    OUT_JSON = TARGET_OUT_DIR / "hypotheses.json"
    OUT_REQ = TARGET_OUT_DIR / "data_requirements.json"
    EVO_PROMPT_MD = TARGET_OUT_DIR / "step1_evo_prompt.md"
    EVO_ACTION_MD = TARGET_OUT_DIR / "step1_evo_actions.md"
    KB_PATH = _latest([
        TARGET_OUT_DIR / "knowledge_base.json",
        base / f"knowledge_base_{target_y}.json",
        base / "knowledge_base.json",
    ]) or (base / f"knowledge_base_{target_y}.json")
    SEEDS_PATH = _latest([
        TARGET_OUT_DIR / "hypotheses_seed.json",
        base / f"hypotheses_seed_{target_y}.json",
        base / "hypotheses_seed.json",
    ]) or (base / f"hypotheses_seed_{target_y}.json")

def _copy_text(src: Path, dst: Path):
    """Safe text copy helper."""
    if not isinstance(src, Path):
        return
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

def sync_global_artifacts(target_y: str):
    """
    将当前 target_y 生成的核心产物同步回 BASE_OUT 根目录，避免跨目标污染。
    """
    base_dir = BASE_OUT
    base_dir.mkdir(parents=True, exist_ok=True)
    _copy_text(OUT_JSON,  base_dir / "hypotheses.json")
    _copy_text(OUT_RAW,   base_dir / "hypotheses_raw.txt")
    _copy_text(OUT_REQ,   base_dir / "data_requirements.json")

    if isinstance(KB_PATH, Path) and KB_PATH.exists():
        _copy_text(KB_PATH, base_dir / "knowledge_base.json")
    if isinstance(SEEDS_PATH, Path) and SEEDS_PATH.exists():
        _copy_text(SEEDS_PATH, base_dir / "hypotheses_seed.json")

    (base_dir / "current_target_y.txt").write_text(str(target_y), encoding="utf-8")

# ---------- LLM 鉴权 ----------
API_KEY  = os.getenv("API_KEY", "")
BASE_URL = os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
if not API_KEY:
    raise SystemExit("请先: export API_KEY=你的百炼APIKey")
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
DEFAULT_MODEL = "qwen-plus-2025-09-11"

# ---------- 变量别名 ----------
ALIASES = {
    "NDVI": "NDVI_mean",
    "land_use": "landuse",
    "total_rainfall": "annual_total_precip",
    "extreme_rain_days": "extreme_rain_days_p95",
    # 宽表常见写法
    "precip": "annual_total_precip",
    "precipitation": "annual_total_precip",
    "prcp": "annual_total_precip",
    "temp": "temperature",
    "tmean": "temperature",
    "surf_temp": "surface_temperature",
    "wind": "wind_speed",
}

# runner 可派生/理解的“年度”变量
DERIVED_VARS = {"rainfall_intensity", "annual_total_precip", "extreme_rain_days_p95", "drought_index"}

# 不作为自变量提供给 LLM 的列（ID/坐标等）
RESERVED_DROP = {"grid_id","location_id","row","col"}

# 变量域：土壤 vs 非土壤（用于防止土壤域垄断）
SOIL_HEAVY_VARS = {
    "soil_organic_carbon","pH","bulk_density","porosity",
    "permeability","cec","depth_to_bedrock","soil_type"
}
NON_SOIL_PRIORITY = [
    "annual_total_precip","rainfall_intensity","temperature","surface_temperature",
    "humidity","wind_speed","precipitation","evapotranspiration","potential_evapotranspiration",
    "NDVI_mean","lai","sunshine_duration","geological_lithology","landuse"
]
SPATIOTEMP_PRIORITY = ["year","latitude","longitude"]

# 类别列（供交互参考）
CATEGORICAL_VARS = {"soil_type", "landuse", "geological_lithology"}

def canon(v: str) -> str:
    return ALIASES.get(v, v)

# ---------- KB 等级 ----------
DEC_RANK = {"reject": 0, "revise": 1, "weak-accept": 2, "accept": 3}

def _latest(paths):
    """从若干候选 Path 中选修改时间最新的一个"""
    paths = [p for p in paths if p and p.exists()]
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


# ---- 分层关键词（用于 y 变量筛选） ----
Y_KEYWORDS_TIER1 = ["loss", "erosion", "yield", "sediment"]  # 权重 1.0
Y_KEYWORDS_TIER2 = ["runoff", "export", "flux", "discharge"]  # 权重 0.8
Y_KEYWORDS_TIER3 = ["rate", "amount", "total", "annual"]      # 权重 0.5

# ---- 排除列模式（ID列、坐标列等） ----
EXCLUDE_PATTERNS = ["_id", "grid_id", "location_id", "row", "col", "index"]


def _check_y_quality(series: pd.Series, max_missing: float = 0.3) -> Tuple[bool, str]:
    """检查 y 变量的数据质量"""
    if series.empty:
        return False, "空列"
    missing_rate = series.isna().mean()
    if missing_rate > max_missing:
        return False, f"缺失率过高({missing_rate:.1%})"
    valid = series.dropna()
    if valid.empty or valid.var() == 0:
        return False, "方差为零"
    # 唯一值比例过高 → 疑似ID列
    if valid.nunique() / len(valid) > 0.95 and len(valid) > 100:
        return False, "疑似ID列"
    return True, ""


def _keyword_score(var_name: str) -> float:
    """计算变量名的关键词匹配得分"""
    vl = var_name.lower()
    score = 0.0
    if any(k in vl for k in Y_KEYWORDS_TIER1):
        score += 1.0
    if any(k in vl for k in Y_KEYWORDS_TIER2):
        score += 0.8
    if any(k in vl for k in Y_KEYWORDS_TIER3):
        score += 0.5
    return score


def _is_excluded_col(var_name: str) -> bool:
    """检查是否为应排除的列"""
    vl = var_name.lower()
    if vl in {"year", "latitude", "longitude", "lat", "lon", "date", "time"}:
        return True
    if any(p in vl for p in EXCLUDE_PATTERNS):
        return True
    return False


def auto_select_target_y(available_vars: Set[str], meta: Dict, explicit: str = "") -> str:
    """
    增强版 y 变量自动选择：
    1) 显式指定 → 直接返回
    2) 分层关键词匹配 + 数据质量检查
    3) 宽表时按与多个核心X的相关性排序
    4) 回退：首个通过质量检查的数值列
    """
    if explicit and explicit.lower() != "auto":
        return explicit

    # 基础过滤：排除分类列和坐标/ID列
    base_cands = [v for v in sorted(available_vars)
                  if v not in CATEGORICAL_VARS and not _is_excluded_col(v)]

    # 按关键词得分排序
    scored = [(v, _keyword_score(v)) for v in base_cands]
    scored = [(v, s) for v, s in scored if s > 0]
    scored.sort(key=lambda x: -x[1])
    candidates = [v for v, _ in scored]

    def _quality_filter(cands: List[str], df: pd.DataFrame) -> List[str]:
        """过滤掉数据质量不合格的候选"""
        passed = []
        for v in cands:
            if v not in df or not is_numeric_dtype(df[v]):
                continue
            ok, _ = _check_y_quality(df[v])
            if ok:
                passed.append(v)
        return passed

    def _corr_pick(cands: List[str]) -> str:
        if not cands:
            return ""
        if not meta or meta.get("source") != "wide":
            return ""
        path = pathlib.Path(meta.get("path",""))
        present_map = meta.get("present_map") or {}
        if not path.exists():
            return ""
        # 扩展相关性参考变量
        ref_vars = ["slope", "precipitation", "ndvi", "temperature"]
        usecols, raw_map = [], {}
        for v in cands + ref_vars:
            raw = present_map.get(v, [])
            if raw:
                usecols.append(raw[0])
                raw_map[raw[0]] = v
        if len(usecols) <= 1:
            return ""
        try:
            df = pd.read_csv(path, usecols=usecols, nrows=5000)
            df = df.rename(columns={k: raw_map.get(k, k) for k in df.columns})
        except Exception:
            return ""
        # 数据质量过滤
        cands = _quality_filter(cands, df)
        if not cands:
            return ""
        # 计算与参考变量的平均相关性
        ref_cols = [r for r in ref_vars if r in df and is_numeric_dtype(df[r])]
        if not ref_cols:
            return cands[0]
        best, best_score = "", 0
        for v in cands:
            corrs = []
            for r in ref_cols:
                c = df[[r, v]].dropna().corr().iloc[0,1]
                if not pd.isna(c):
                    corrs.append(abs(c))
            avg_corr = sum(corrs) / len(corrs) if corrs else 0
            # 综合得分 = 关键词得分 * 0.6 + 相关性 * 0.4
            combined = _keyword_score(v) * 0.6 + avg_corr * 0.4
            if combined > best_score:
                best_score = combined
                best = v
        return best

    picked = _corr_pick(candidates)
    if picked:
        return picked
    if candidates:
        return candidates[0]

    # 回退：首个非分类、非排除的数值列
    fallback = [v for v in sorted(available_vars)
                if v not in CATEGORICAL_VARS and not _is_excluded_col(v)]
    return fallback[0] if fallback else explicit or "y"

def load_kb_units_for_step1(target_y: str,
                            min_decision: str = "weak-accept",
                            allow_proxy_in_x: bool = True):
    """
    返回可注入 Step1 提示词的知识单元（已过滤 target_y 与决策阈值）。
    - 优先读 outputs/knowledge_base.json
    - 若无，则回退到最近的 outputs/epoch_ts_*/knowledge_base.json 或 outputs/epoch_*/knowledge_base.json
    """
    OUT = TARGET_OUT_DIR

    candidates = [KB_PATH]
    candidates += list(OUT.glob("epoch_ts_*/knowledge_base.json"))
    candidates += list(OUT.glob("epoch_*/knowledge_base.json"))

    src = _latest(candidates)
    if not src:
        print("[KB] 未找到 knowledge_base.json（将按无知识处理）。")
        return [], None

    try:
        kb = json.loads(src.read_text(encoding="utf-8"))
        units = kb.get("knowledge_units") or []
    except Exception as e:
        print(f"[KB] 读取失败 {src}: {type(e).__name__}: {e}")
        return [], None

    min_rank = DEC_RANK.get(min_decision, 0)

    def _ok(u):
        if (u.get("y") or "").strip() != target_y:
            return False
        ev = u.get("evidence") or {}
        dec_rank = DEC_RANK.get(ev.get("decision", "reject"), 0)
        if dec_rank < min_rank:
            return False
        if not allow_proxy_in_x:
            proxies = {"drought_index", "potential_evapotranspiration", "rainfall_intensity"}
            xs = set(u.get("x") or [])
            if xs & proxies:
                return False
        return True

    picked = [u for u in units if _ok(u)]
    print(f"[KB] 加载完成：{len(picked)} 条（源：{src}；target_y='{target_y}'；min_decision>={min_decision}）")
    return picked, src

# ---------- 找补列脚本 ----------
def _compute_script_path() -> pathlib.Path:
    p1 = ROOT / "yu_data" / "compute_complementary_index.py"
    p2 = ROOT / "compute_complementary_index.py"
    return p1 if p1.exists() else p2

def run_auto_complement(wide_csv_path: str, target_y: str) -> pathlib.Path:
    pin  = pathlib.Path(wide_csv_path).resolve()
    pout = pin.with_suffix(".enhanced.csv")
    script = _compute_script_path()
    if not script.exists():
        raise SystemExit(f"[ERR] 未找到 compute_complementary_index.py：{script}")

    cmd = [
        sys.executable, str(script),
        "--in", str(pin),
        "--out", str(pout),
        "--want", "rainfall_intensity,drought_index",
        "--make-y-proxy",
        "--y-name", target_y,
    ]
    print(f"[AUTO] 调用: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    if not pout.exists():
        raise SystemExit(f"[ERR] 预期的增强表未生成：{pout}")

    df_head = pd.read_csv(pout, nrows=1)
    if target_y in df_head.columns:
        print(f"[AUTO] 检测到增强表已包含目标列 '{target_y}'。")
    else:
        print(f"[WARN] 增强表仍未发现目标列 '{target_y}'；当前列示例：{list(df_head.columns)}")
    return pout

# ---------- 宽表探测 ----------
def discover_available_vars_from_wide(wide_csv_path: str) -> Tuple[Set[str], Dict]:
    p = pathlib.Path(wide_csv_path).resolve()
    if not p.exists():
        raise SystemExit(f"宽表路径不存在: {p}")

    reserved = {
        "grid_id","location_id","year","date","time","month","day","doy",
        "latitude","longitude","lat","lon",
        "row","col","x","y","grid","tile",
        "geometry","geom","wkt"
    }
    extra_alias = {
        "ndvi": "NDVI_mean", "NDVI": "NDVI_mean",
        "land_use": "landuse", "landUse": "landuse",
        "organic_carbon": "soil_organic_carbon", "soc": "soil_organic_carbon",
        "precipitation": "annual_total_precip", "precip": "annual_total_precip",
        "total_precip": "annual_total_precip", "annual_precip": "annual_total_precip",
        "precip_sum": "annual_total_precip", "rainfall": "annual_total_precip",
        "ppt": "annual_total_precip", "PPT": "annual_total_precip",
        "max_1day_rain_mm": "rainfall_intensity",
        "max_daily_precip": "rainfall_intensity",
        "r1dmax": "rainfall_intensity", "pmax1d": "rainfall_intensity",
    }
    def _canon(c: str) -> str:
        c0 = str(c).strip()
        c1 = ALIASES.get(c0, c0)
        return extra_alias.get(c1, c1)

    df = pd.read_csv(p, nrows=1)
    raw_cols = [str(c).strip() for c in df.columns]

    available, present_map = set(), {}
    for c in raw_cols:
        cc = _canon(c)
        if cc in reserved:
            continue
        available.add(cc)
        present_map.setdefault(cc, []).append(c)

    meta = {"source":"wide_csv","path":str(p),"raw_columns":raw_cols,"present_map":present_map}
    return available, meta

# ---------- fake_data 探测 ----------
def discover_available_vars_from_fake() -> Tuple[Set[str], Dict]:
    meta = {"source":"multi_tables","path":str(FAKE),"raw_columns":[]}
    available, present_map = set(), {}

    p = FAKE / "soil_loss_annual.csv"
    if p.exists():
        df = pd.read_csv(p, nrows=1)
        cols = list(df.columns)
        meta["raw_columns"] += [f"soil_loss_annual: {','.join(cols)}"]
        if "soil_loss_rate" in cols:
            available.add("soil_loss_rate")
            present_map.setdefault("soil_loss_rate", []).append("soil_loss_annual:soil_loss_rate")

    p = FAKE / "terrain.csv"
    if p.exists():
        df = pd.read_csv(p, nrows=1); cols=list(df.columns)
        meta["raw_columns"] += [f"terrain: {','.join(cols)}"]
        for col in ["slope","elevation","soil_organic_carbon","pH"]:
            if col in cols:
                available.add(col); present_map.setdefault(col, []).append(f"terrain:{col}")

    p = FAKE / "vegetation.csv"
    if p.exists():
        df = pd.read_csv(p, nrows=1); cols=list(df.columns)
        meta["raw_columns"] += [f"vegetation: {','.join(cols)}"]
        for col in ["NDVI_mean","landuse","cropland_ratio"]:
            if col in cols:
                available.add(col); present_map.setdefault(col, []).append(f"vegetation:{col}")

    p = FAKE / "climate_daily.csv"
    if p.exists():
        meta["raw_columns"] += ["climate_daily: exists"]
        for col in DERIVED_VARS:
            available.add(col); present_map.setdefault(col, []).append("climate_daily:DERIVED")

    meta["present_map"] = present_map
    return available, meta


def _preferred_vars_for_profile(vars_for_llm: List[str], target_y: str) -> List[str]:
    priority = [
        "slope", "annual_total_precip", "NDVI_mean", "soil_organic_carbon",
        "rainfall_intensity", "surface_temperature", "humidity", "wind_speed",
        "bulk_density", "cec"
    ]
    ordered = []
    for cand in priority + list(vars_for_llm):
        if cand == target_y:
            continue
        if cand in ordered:
            continue
        ordered.append(cand)
        if len(ordered) >= 10:
            break
    return ordered


def summarize_wide_profile_for_prompt(meta: Dict, vars_for_llm: List[str],
                                      target_y: str, sample_rows: int = 20000) -> Tuple[str, str]:
    if not meta or meta.get("source") != "wide_csv":
        return ("（当前为多表模式，暂不提供变量概况）",
                "空间/时间信息来自多表流水线，按默认模板生成")

    path = pathlib.Path(meta.get("path", ""))
    if not path.exists():
        return (f"（未找到宽表：{path}）", "（缺少样本窗口信息）")

    present_map: Dict[str, List[str]] = meta.get("present_map") or {}

    def _raw_name(var: str) -> str:
        raw = present_map.get(var)
        if raw:
            return raw[0]
        return var

    candidates = _preferred_vars_for_profile(vars_for_llm, target_y)
    extra_cols = ["year", "latitude", "longitude"]
    wanted = list(dict.fromkeys([_raw_name(v) for v in candidates] + extra_cols))

    try:
        df = pd.read_csv(path, usecols=wanted, nrows=sample_rows)
    except Exception as e:
        return (f"（载入宽表失败：{e}）", "（样本窗口提取失败）")

    # 把列名映射回规范写法
    rename_map = {col: canon(col) for col in df.columns}
    df = df.rename(columns=rename_map)
    total = len(df)
    if total == 0:
        return ("（样本数不足，无法生成统计）", "（样本窗口信息不足）")

    lines = []
    for var in candidates:
        if var not in df:
            continue
        series = df[var]
        nonnull = series.dropna()
        miss_ratio = 1 - (len(nonnull) / total if total else 0)
        if nonnull.empty:
            lines.append(f"- {var}: 全部缺失，建议谨慎使用")
            continue
        if is_numeric_dtype(series):
            q1 = nonnull.quantile(0.25)
            q3 = nonnull.quantile(0.75)
            mean = nonnull.mean()
            lines.append(f"- {var}: mean={mean:.2f}, IQR=[{q1:.2f},{q3:.2f}], miss={miss_ratio*100:.1f}%")
        else:
            top_levels = ", ".join(f"{idx}:{cnt/len(nonnull):.0%}"
                                   for idx, cnt in nonnull.value_counts().head(3).items())
            lines.append(f"- {var}: 主导水平 {top_levels or '信息不足'}, miss={miss_ratio*100:.1f}%")
        if len(lines) >= 8:
            break

    slice_parts = []
    if "year" in df:
        yrs = df["year"].dropna()
        if not yrs.empty:
            slice_parts.append(f"年份 {int(yrs.min())}-{int(yrs.max())}")
    if "latitude" in df:
        lats = df["latitude"].dropna()
        if not lats.empty:
            slice_parts.append(f"纬度 {lats.min():.2f}~{lats.max():.2f}")
    if "longitude" in df:
        lons = df["longitude"].dropna()
        if not lons.empty:
            slice_parts.append(f"经度 {lons.min():.2f}~{lons.max():.2f}")
    if "slope" in df:
        slp = df["slope"].dropna()
        if not slp.empty:
            slice_parts.append(f"坡度 IQR=[{slp.quantile(0.25):.1f},{slp.quantile(0.75):.1f}]")

    profile = "\n".join(lines) if lines else "（变量数量有限，暂缺统计）"
    slice_hint = "；".join(slice_parts) if slice_parts else "（样本窗口信息不足）"
    return profile, slice_hint


def load_conflict_alerts(max_items: int = 4) -> str:
    path = ROOT / "outputs" / "conflicts.json"
    if not path.exists():
        return "（暂无冲突诊断，默认所有变量可用）"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return f"（读取 conflicts.json 失败：{e}）"

    pairs = data.get("pairs") or []
    if not pairs:
        return "（暂无冲突诊断，默认所有变量可用）"

    def _score(p):
        pos = p.get("pos_support") or 0
        neg = p.get("neg_support") or 0
        return abs(pos - neg)

    pairs = sorted(pairs, key=_score, reverse=True)
    lines = []
    for pair in pairs[:max_items]:
        lhs = pair.get("lhs", "?")
        rhs = pair.get("rhs", "?")
        pos = pair.get("pos_support") or 0
        neg = pair.get("neg_support") or 0
        stance = "正向证据占优" if pos > neg else ("负向证据占优" if neg > pos else "正负拉锯")
        lines.append(f"- {lhs} ↔ {rhs}: pos={pos}, neg={neg}（{stance}）")
    return "\n".join(lines) if lines else "（尚无可用 accept 记录）"


def load_recent_accepts(limit: int = 3) -> str:
    timeline = ROOT / "outputs" / "evolution" / "rounds_timeline.csv"
    if not timeline.exists():
        return "（暂无演化历史，可自由探索）"

    accepts = []
    with timeline.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (row.get("decision") or "").lower() != "accept":
                continue
            accepts.append(row)

    if not accepts:
        return "（尚无 accept 记录，可自由探索）"

    accepts.sort(key=lambda r: int(r.get("round") or 0), reverse=True)
    lines, seen = [], set()
    for row in accepts:
        pid = row.get("id") or row.get("root_id") or "?"
        if pid in seen:
            continue
        seen.add(pid)
        rnd = row.get("round")
        r2_text = row.get("R2")
        try:
            r2_val = float(r2_text)
            r2_text = f"{r2_val:.3f}"
        except (TypeError, ValueError):
            r2_text = "NA"
        lo = row.get("LOYO") or row.get("loyo")
        n = row.get("n") or "NA"
        badge = f"Round {rnd} · {pid} · R²={r2_text} · n={n}"
        if lo:
            badge += f" · LOYO={lo}"
        lines.append(f"- {badge}")
        if len(lines) >= limit:
            break

    return "\n".join(lines)


def build_diversity_hint(n: int, explore_ratio: float) -> str:
    explore_pct = int(round(max(min(explore_ratio, 0.9), 0.3) * 100))
    if explore_pct % 5 != 0:
        explore_pct = (explore_pct // 5) * 5
    lines = [
        f"- 必须输出**恰好 {n} 条**假说，不得多/少。",
        f"- 至少 {explore_pct}% 的假说需引入与历史不同的变量组合/交互，用于“新机制探索”。",
        "- 其余假说可对最近通过的方案做条件收窄或改写，但同一变量组合不得超过 2 条。",
    ]
    return "\n".join(lines)

# === 知识库 / 示例假说 ===
def load_knowledge():
    kb = {}
    seeds = []
    if KB_PATH.exists():
        try:
            kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
        except Exception:
            kb = {}
    if SEEDS_PATH.exists():
        try:
            seeds = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
            if not isinstance(seeds, list):
                seeds = []
        except Exception:
            seeds = []
    return kb, seeds

def compress_kb_as_bullets(kb: dict, target_y: str | None = None, limit_each=6) -> str:
    if not kb:
        return "（无已归纳知识）"
    kus = kb.get("knowledge_units") or []
    if target_y:
        kus = [ku for ku in kus if (ku.get("y") or "").strip() == target_y]

    def _line(ku):
        # 兼容两种 schema：老版 canonical / 新版直接 y,x,direction
        c = ku.get("canonical") or ku
        st = ku.get("status") or ku.get("evidence", {}).get("decision", "")
        y  = c.get("y", "")
        xs = ", ".join(c.get("x") or [])
        inter = ", ".join(c.get("interactions") or [])
        dire = c.get("direction") or {}
        dire_s = "; ".join(f"{k}:{v}" for k, v in dire.items())
        return f"- [{st}] y={y}; x=[{xs}]; inter=[{inter}]; dir=({dire_s})"

    parts = []
    cats = [
        ("accepted", "✔ 支持性"),
        ("conflicting", "⚠ 冲突"),
        ("rejected", "✖ 不支持"),
    ]
    for key, title in cats:
        arr = [k for k in kus if (k.get("status") or k.get("evidence", {}).get("decision")) == key]
        if not arr:
            continue
        parts.append(title + "：")
        for ku in arr[:limit_each]:
            parts.append(_line(ku))

    # 若按 status 分类为空，则直接列前几条
    if not parts:
        for ku in kus[:limit_each]:
            parts.append(_line(ku))

    return "\n".join(parts) if parts else "（无已归纳知识）"

def kb_to_sign_map(kb: dict, target_y: str | None = None) -> Dict[str,str]:
    """把 KU 汇总为方向 map：var 或 a:b -> '+'|'-'；限定当前目标变量。"""
    out = {}
    kus = kb.get("knowledge_units") or []
    for ku in kus:
        if target_y and (ku.get("y") or "").strip() != target_y:
            continue
        c = ku.get("canonical") or ku
        dire = c.get("direction") or {}
        for k, v in dire.items():
            sv = str(v).strip()
            if sv in {"+", "-"}:
                out[canon(k)] = sv
    return out


def compute_coverage_hint(kb: dict, available_vars: list, target_y: str) -> Tuple[str, float]:
    """
    基于当前知识库的 KU 覆盖度，给 Step1 一个“复用 vs 探索”软建议文案。
    - 覆盖度 = KU 中涉及到的 x 变量 / 可用自变量总数（排除 target_y）
    - 只作为提示，不作为硬约束。
    """
    if not kb:
        print("当前知识库很稀疏：本轮应以探索为主，可不必刻意复用已有结论。")
        return "当前知识库很稀疏：本轮应以探索为主，可不必刻意复用已有结论。", 0.0

    kus = kb.get("knowledge_units") or []
    if not kus:
        print("当前知识库很稀疏：本轮应以探索为主，可不必刻意复用已有结论。")
        return "当前知识库很稀疏：本轮应以探索为主，可不必刻意复用已有结论。", 0.0

    # 可用自变量集合（排除 y）
    base_vars = {v for v in available_vars if v != target_y}
    if not base_vars:
        print("当前知识库很稀疏：本轮应以探索为主，可不必刻意复用已有结论。")
        return "当前知识库很稀疏：本轮应以探索为主，可不必刻意复用已有结论。", 0.0

    # KU 中实际涉及到的方向变量
    used = set()
    for ku in kus:
        if (ku.get("y") or "").strip() != target_y:
            continue
        for k in (ku.get("direction") or {}).keys():
            k = str(k).strip()
            if not k or k == target_y:
                continue
            # 只看主效应名；交互 a:b 算两个
            if ":" in k:
                a, b = [t.strip() for t in k.split(":", 1)]
                if a in base_vars: used.add(a)
                if b in base_vars: used.add(b)
            else:
                if k in base_vars:
                    used.add(k)

    cov = len(used) / max(len(base_vars), 1)

    if cov < 0.3:
        msg = ("当前知识覆盖度偏低：本轮建议以**探索为主**，"
               "大约 ≥70% 假说用于引入新变量/新组合，仅少量基于已有方向做变体。")
        print(msg)
        return msg, cov
    elif cov < 0.7:
        msg = ("当前知识覆盖度中等：本轮建议在**复用与探索之间平衡**，"
               "约 50% 假说在已有稳定方向上做深化/改写，约 50% 探索新的合理机制。")
        print(msg)
        return msg, cov
    else:
        msg = ("当前知识覆盖度较高：本轮建议以**稳健复用和精细化为主**，"
               "至少 70% 假说应是对已验证方向的改写、收窄与交叉检验，仅保留少量（≤30%）"
               "真正有机理支撑的新机制探索，避免为追求新奇而生造结论。")
        print(msg)
        return msg, cov



# ---------- Prompt 模板 ----------
PROMPT_TEMPLATE = """你是一名地表过程与水土保持领域的科研助理。请围绕“{theme}”生成 {n} 条**可检验**的科学假说。
务必遵守以下约束，并**只输出 JSON 数组**，不要解释文字、不要 Markdown：

- 目标变量 y 固定为 "{target_y}"。
- 自变量 x、expected_sign 的键、混杂项 confounders **必须从下表中选择**（不能出现表外变量）：
  可用变量：{available_vars}

- 复杂度约束（**硬性**）：
  - 每条假说的 x 最多 {max_x} 个变量；
  - 每条假说的交互项最多 {max_inter} 个，且只允许一阶形如 "a:b" 的交互；
  - confounders 最多 {max_conf} 个；
  - 若超出上限，请自动裁剪为较精简的版本（优先保留与侵蚀机理相关的主效应，如 slope、soil_organic_carbon、NDVI_mean 等），同时鼓励包含地理/时间相关变量或交互。
  - 每条假说**至少包含 1 个空间或时间变量**（如 {spatiotemp_hint}），且**至少包含 1 个交互项**。

- 代理变量约束：
  - {proxy_hint}

- 数值与形式约束（**软性建议**）：
  - 避免拍脑袋给出过于精细的阈值或复杂函数形式（如 "NDVI_mean < 0.413 且 slope^2 > 27.5"）；
  - 如需使用阈值，请使用具有物理或经验含义的**粗粒度等级**（如“高/中/低”“≥ 某典型值”），而非随意的小数；
  - 交互项仅在有清晰机理支持时使用，避免堆叠多个高阶交互。

- 创新 vs 复用（**软性建议**）：
  - 需在“借鉴已有稳定规律”和“探索新机制”之间取得平衡；
  - 请遵循下方给出的【当前知识覆盖度与建议策略】，控制本轮假说中“复用深化 / 新机制探索”的大致比例；
  - 允许对高质量思路进行**改写、收窄、换条件检验**等“稳健复用”，不必为了新颖而刻意偏离已有知识。
  - 同一轮中不要输出语义上等价或仅做轻微措辞/数字改动的假说；如果两条假说的核心变量组合、作用方向和适用范围基本相同，请合并为一条更清晰的版本。


【当前知识覆盖度与建议策略】：
{coverage_hint}

【数据画像 & 样本窗口】：
- 样本窗口：{slice_hint}
- 变量概况：
{data_profile}

【冲突 / 演化提示】：
- 冲突提醒：
{conflict_hint}
- 近期被接受的方案（可在此基础上做收窄/对照）：
{legacy_hint}

【多样性与数量要求】：
{diversity_hint}

- 每条假说需给出：
  {{
    "id": "H1/H2/…",
    "statement": "中文一句话假说（避免写入具体样本数或回归结果，只描述机制方向）",
    "variables": {{
      "y": "{target_y}",
      "x": ["变量1","变量2", ...]
    }},
    "expected_sign": {{"变量或交互(a:b)": "+/-", ...}},
    "scope": {{
      "space": "地理范围(如: 黄土高原)",
      "time": "时间范围(如: 2000-2025)"
    }},
    "confounders": ["可选混杂项列表"],
    "notes": "可选，用于解释机理、适用范围或与已有知识的关系"
  }}

- 变量命名必须使用上面的**可用变量**中的规范名（例如 NDVI_mean，而不是 NDVI；annual_total_precip，而不是 precipitation）。
- x 至少包含 1 个**非代理**变量，expected_sign 只允许 "+" 或 "-"。

【已归纳知识（可借鉴，非强制新颖）】：
{knowledge_hints}

【示例假说（可复用/改写，不强制新颖）】：
（注意：示例**仅供参考**。无论示例是否出现 target/predictors 等键，你的最终输出**必须**采用上面的 schema，即使用 "variables" 与 "expected_sign" 这些键。）
{seed_examples}

请严格输出 JSON 数组（一行开始 `[`，一行结束 `]`），长度恰为 {n}。不得输出任何注释或额外文本。
"""




def llm_generate(
    n: int,
    theme: str,
    available_vars: list,
    target_y: str,
    model: str,
    temperature: float,
    _evo_policy_ignored,
    knowledge_hints: str,
    seed_examples: str,
    coverage_hint: str,
    data_profile: str,
    slice_hint: str,
    conflict_hint: str,
    legacy_hint: str,
    diversity_hint: str,
    spatiotemp_hint: str,
    proxy_hint: str,
    *,
    max_x: int = 8,
    max_inter: int = 5,
    max_conf: int = 6,
    forbid_main: List[str] | None = None,
):

    """只依赖 KB（通过提示）+ 固定复杂度/代理约束，不用变量级打分。"""
    # 1) 规则块
    # 2) 兜底知识/示例
    knowledge_hints = knowledge_hints or "（无）"
    seed_examples   = seed_examples or "[]"

    # 3) 创新配额：至少一半（向下取整不少于 2 条）用于“真正新”的假说
    innov_min = max(2, n // 2)

    # 4) 拼模板
    prompt = PROMPT_TEMPLATE.format(
        theme=theme,
        n=n,
        target_y=target_y,
        available_vars=", ".join(available_vars),
        knowledge_hints=knowledge_hints,
        seed_examples=seed_examples,
        coverage_hint=coverage_hint,
        data_profile=data_profile or "（暂无变量概况）",
        slice_hint=slice_hint or "（样本窗口信息不足）",
        conflict_hint=conflict_hint or "（暂无冲突诊断）",
        legacy_hint=legacy_hint or "（暂无近期通过方案）",
        diversity_hint=diversity_hint or "- 保持多样性与数量约束。",
        spatiotemp_hint=spatiotemp_hint or "year/latitude/longitude",
        max_x=max_x,
        max_inter=max_inter,
        max_conf=max_conf,
        proxy_hint=proxy_hint or "（未启用代理黑名单，可自由组合）",
    )


    EVO_PROMPT_MD.write_text(
        "\n".join([
            "# Step1 Prompt Snapshot (KB-only)",
            "",
            "```text",
            prompt,
            "```"
        ]), encoding="utf-8"
    )

    resp = client.chat.completions.create(
        model=model, temperature=temperature,
        messages=[
            {"role": "system", "content": "你是严谨的科研助手，只输出要求的 JSON。"},
            {"role": "user", "content": prompt},
        ],
    )
    text = resp.choices[0].message.content
    OUT_RAW.write_text(text or "", encoding="utf-8")
    return text or ""

def _repair_json_like(s: str) -> str:
    s = s.strip()
    s = (s.replace('，', ',')
           .replace('：', ':')
           .replace('（', '(')
           .replace('）', ')')
           .replace('“', '"')
           .replace('”', '"')
           .replace('’', "'"))
    s = (s.replace('True', 'true')
           .replace('False', 'false')
           .replace('None', 'null'))
    s = re.sub(r'}\s*{', '}, {', s)
    s = re.sub(r',\s*([}\]])', r'\1', s)
    s = re.sub(r'(\{|,)\s*([A-Za-z_][A-Za-z0-9_\-]*)\s*:', r'\1 "\2":', s)
    return s

def extract_json_array(text: str):
    """
    强韧版解析：
    1) 直接 json.loads；
    2) 截取第一个 '[' 到最后一个 ']' 的片段；
    3) 去掉代码围栏/智能引号/行尾多余逗号/True False None；
    4) 一轮结构修补（常见的 '}{' 缺逗号、'}}{' 多括号等）后再 loads；
    5) 兜底：逐个解析 {...}，能 parse 的拼成数组。
    失败则抛出原始 JSONDecodeError。
    """
    # 1) 直接尝试
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return arr
    except Exception:
        pass

    # 2) 夹取可能的数组主体
    m1, m2 = text.find("["), text.rfind("]")
    chunk = text[m1:m2+1] if (m1 != -1 and m2 != -1 and m2 > m1) else text

    # 3) 规整 & 清洗
    # 3.1 去代码围栏
    chunk = re.sub(r"```[a-zA-Z]*", "", chunk)
    chunk = chunk.replace("```", "")

    # 3.2 智能引号->普通引号
    chunk = (chunk
             .replace("“", '"').replace("”", '"')
             .replace("‘", "'").replace("’", "'"))

    # 3.3 Python 布尔/空值 -> JSON
    chunk = re.sub(r"\bTrue\b", "true", chunk)
    chunk = re.sub(r"\bFalse\b", "false", chunk)
    chunk = re.sub(r"\bNone\b", "null", chunk)

    # 3.4 删除对象/数组结尾处的多余逗号： ,]} 这种
    chunk = re.sub(r",(\s*[}\]])", r"\1", chunk)

    # 3.5 清理控制字符
    chunk = chunk.replace("\u0000", "")

    # 4) [增强兜底] 常见结构性错误修补
    # 4.1 修复 "}{" 之间缺少逗号："}{" -> "}, {"
    #    （很多 LLM 会直接把相邻对象贴在一起）
    chunk = re.sub(r"\}\s*\{", "}, {", chunk)

    # 4.2 修复 "}}," 这种多一个右括号再接下一对象："}} , {" -> "}, {"
    #     对应你日志里的 "}},{\"id\":\"H2\"..." 情形
    chunk = re.sub(r"\}\s*\}\s*,\s*\{", "}, {", chunk)

    # 4.3 修复 "}}]" 等数组结尾多一层右括号："}}]" -> "}]" 
    chunk = re.sub(r"\}\s*\}\s*(\])", r"}\1", chunk)

    # 再尝试一次整体 loads
    try:
        arr = json.loads(chunk)
        if isinstance(arr, list):
            return arr
    except json.JSONDecodeError:
        pass

    # 5) 兜底方案：尽量从中提取出合法的 {...}，逐个解析
    objs = re.findall(r"\{.*?\}", chunk, flags=re.S)
    if objs:
        good = []
        for o in objs:
            try:
                # 对单个对象再做一次轻量修补（避免受上面全局替换影响不够）
                o_fixed = re.sub(r",(\s*[}\]])", r"\1", o)
                o_fixed = re.sub(r"\}\s*\}", "}", o_fixed)
                good.append(json.loads(o_fixed))
            except Exception:
                continue

        if good:
            # 能救多少救多少：返回成功解析的对象列表
            return good

    # 如果连兜底都失败，就把原始错误抛出去，让上层记录 raw 文本
    raise json.JSONDecodeError("Failed to parse LLM JSON array after repairs",
                               chunk, 0)


def sanitize_items(items, available_vars: Set[str], start_idx: int, target_y: str):
    cleaned = []
    for i, it in enumerate(items, start=1):
        h = {}
        h["id"] = f"H{start_idx + i - 1}"
        h["statement"] = str(it.get("statement", "")).strip() or "（待补充）"

        v = it.get("variables") or {}
        y = canon(v.get("y", target_y)) or target_y
        xs = [canon(x) for x in (v.get("x") or [])]
        xs = [x for x in xs if x in available_vars]
        if not xs:
            backup = [x for x in ["rainfall_intensity", "slope", "NDVI_mean",
                                  "annual_total_precip", "temperature"] if x in available_vars]
            xs = backup[:1] if backup else list(available_vars)[:1]
        h["variables"] = {"y": y, "x": xs}

        es_in = it.get("expected_sign") or {}
        es = {}
        for k, s in es_in.items():
            ck = canon(k)
            if ":" in ck:
                a, b = [canon(t.strip()) for t in ck.split(":", 1)]
                if a in available_vars and b in available_vars and str(s).strip() in {"+", "-"}:
                    es[f"{a}:{b}"] = s
            else:
                if ck in available_vars and str(s).strip() in {"+", "-"}:
                    es[ck] = s
        h["expected_sign"] = es

        scope = it.get("scope") or {}
        h["scope"] = {
            "space": scope.get("space", "黄土高原"),
            "time": scope.get("time", "2000-2025"),
        }

        conf = [canon(c) for c in (it.get("confounders") or [])]
        conf = [c for c in conf if c in available_vars and c not in xs and c != y]
        h["confounders"] = conf

        h["notes"] = str(it.get("notes", "")).strip()
        cleaned.append(h)
    return cleaned

def merge_or_overwrite(new_items, append: bool):
    if append and OUT_JSON.exists():
        old = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        max_id = 0
        for it in old:
            m = re.match(r"H(\d+)$", it.get("id", ""))
            if m:
                max_id = max(max_id, int(m.group(1)))
        for i, it in enumerate(new_items, start=1):
            it["id"] = f"H{max_id + i}"
        merged = old + new_items
        OUT_JSON.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        return merged
    else:
        OUT_JSON.write_text(json.dumps(new_items, ensure_ascii=False, indent=2), encoding="utf-8")
        return new_items

# === 依据知识库补齐 / 校正 expected_sign ===
def post_enforce_with_knowledge(hypos: List[dict], kb_signs: Dict[str, str]) -> List[str]:
    """
    对每条假说：
    - 若 x/交互 在 KB 有方向，且 expected_sign 缺失 -> 补齐；
    - 若已有 expected_sign 与 KB 冲突 -> 覆写为 KB 的方向。
    返回详细日志列表。
    """
    if not kb_signs:
        return []

    logs: List[str] = []

    for h in hypos:
        hid = h.get("id", "?")
        es = dict(h.get("expected_sign") or {})
        xs = list((h.get("variables") or {}).get("x") or [])

        # 1) 单变量：补齐 + 覆写
        for v in xs:
            if v not in kb_signs:
                continue
            desired = kb_signs[v]
            if desired not in {"+", "-"}:
                continue
            cur = es.get(v)
            if cur not in {"+", "-"}:
                es[v] = desired
                logs.append(f"- {hid}: add KU sign {v}->{desired}")
            elif cur != desired:
                es[v] = desired
                logs.append(f"- {hid}: override {v} from {cur} to {desired} (KU)")

        # 2) 交互项：只在两端都在 x 时考虑
        for k, desired in kb_signs.items():
            if ":" not in k or desired not in {"+", "-"}:
                continue
            a, b = k.split(":", 1)
            if a in xs and b in xs:
                cur = es.get(k)
                if cur not in {"+", "-"}:
                    es[k] = desired
                    logs.append(f"- {hid}: add KU sign {k}->{desired}")
                elif cur != desired:
                    es[k] = desired
                    logs.append(f"- {hid}: override {k} from {cur} to {desired} (KU)")

        h["expected_sign"] = es

    return logs

# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--theme", type=str, default="黄土高原水土流失机理与气候-地形影响")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--target-y", type=str, default="soil_loss_rate")
    ap.add_argument("--auto-complement", dest="auto_complement", action="store_true",
                    help="缺列时自动补齐（仅宽表模式）")
    ap.add_argument("--no-auto-complement", dest="auto_complement", action="store_false",
                    help="禁用缺列自动补齐（仅宽表模式）")
    ap.set_defaults(auto_complement=None)

    # 复杂度与探索配额
    ap.add_argument("--max-x", type=int, default=8)
    ap.add_argument("--max-inter", type=int, default=5)
    ap.add_argument("--max-conf", type=int, default=6)

    # 代理变量黑名单（可选；空字符串表示不启用）
    ap.add_argument("--forbid-main", type=str,
                    default="",
                    help="逗号分隔，禁止作为 x 主效应的变量（留空则不限制）")

    args = ap.parse_args()

    # 数据模式
    DATA_MODE = os.getenv("DATA_MODE", "multi")
    WIDE_CSV  = os.getenv("WIDE_CSV", "")
    env_auto_complement = os.getenv("AUTO_COMPLEMENT", "0").lower() in {"1", "true", "yes", "y"}
    AUTO_COMPLEMENT = env_auto_complement if args.auto_complement is None else bool(args.auto_complement)
    print(f"[CFG] DATA_MODE={DATA_MODE}, WIDE_CSV={WIDE_CSV}, AUTO_COMPLEMENT={AUTO_COMPLEMENT}")

    # 探测变量
    if DATA_MODE == "wide":
        if not WIDE_CSV:
            raise SystemExit("DATA_MODE=wide 但未提供 WIDE_CSV。")
        available_vars, meta = discover_available_vars_from_wide(WIDE_CSV)
    else:
        available_vars, meta = discover_available_vars_from_fake()

    target_y = auto_select_target_y(available_vars, meta, args.target_y)
    print(f"[AUTO-Y] target_y 选择为: {target_y} （输入参数={args.target_y}）")

    # 按目标变量分桶输出/知识库
    set_paths_for_target(target_y)
    OUT_REQ.parent.mkdir(parents=True, exist_ok=True)
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)

    target_available = (target_y in available_vars)

    # 宽表 + 目标缺失 + 允许补列
    if DATA_MODE == "wide" and not target_available and AUTO_COMPLEMENT:
        print(f"[INFO] 目标变量 '{target_y}' 缺失，开始自动补列并构造 Y 代理 …")
        enhanced = run_auto_complement(WIDE_CSV, target_y)
        os.environ["WIDE_CSV"] = str(enhanced)
        WIDE_CSV = str(enhanced)
        available_vars, meta = discover_available_vars_from_wide(WIDE_CSV)
        target_available = (target_y in available_vars)
        print(f"[INFO] 重新探测：目标 '{target_y}' 是否存在 = {target_available}")

    # 加载 KB 和 seeds
    kb, seeds = load_knowledge()
    kb_signs = kb_to_sign_map(kb, target_y=target_y)
    kb_bullets = compress_kb_as_bullets(kb, target_y=target_y)
    seed_examples = json.dumps(seeds[:6], ensure_ascii=False, indent=2) if seeds else "（无）"

    if kb_signs:
        print(f"[KB][Step1] 本轮将参考 {len(kb_signs)} 条方向知识：")
        for line in kb_bullets.splitlines():
            print("  " + line)
    else:
        print("[KB][Step1] 未找到可用知识单元（按无知识处理）。")

    # 记录数据就绪度
    data_report = {
        "data_source": meta["source"],
        "path": meta["path"],
        "raw_columns": meta.get("raw_columns", []),
        "available_vars": sorted(available_vars),
        "target_y": target_y,
        "target_available": target_available,
        "aliases": ALIASES,
    }
    OUT_REQ.write_text(json.dumps(data_report, ensure_ascii=False, indent=2), encoding="utf-8")

    if not target_available:
        print(f"[WARN] 当前数据源未发现目标列 '{target_y}'。已写入 {OUT_REQ} 。")

    print(f"[INFO] 数据源: {meta['source']} -> {meta['path']}")
    print(f"[INFO] 可用变量（规范名）: {sorted(available_vars)}")
    print(f"[INFO] 目标变量: {target_y}  (存在={target_available})")

    vars_for_llm = sorted((available_vars - {target_y}))

    forbid = {s.strip() for s in (args.forbid_main or "").split(",") if s.strip()}

    coverage_hint_text, coverage_ratio = compute_coverage_hint(kb, vars_for_llm, target_y)

    data_profile, slice_hint = summarize_wide_profile_for_prompt(meta, vars_for_llm, target_y)
    conflict_hint = load_conflict_alerts()
    legacy_hint = load_recent_accepts()
    # 覆盖度越低，探索配额越高
    if coverage_ratio < 0.3:
        explore_ratio = 0.7
    elif coverage_ratio < 0.7:
        explore_ratio = 0.5
    else:
        explore_ratio = 0.3
    diversity_hint = build_diversity_hint(args.n, explore_ratio)

    proxy_hint = ("（未启用代理黑名单，可自由组合；仍需至少1个非代理自变量）"
                  if not forbid else
                  "下列变量请勿作为 x 或交互，可放入 confounders：" + ", ".join(sorted(forbid)))
    spatiotemp_hint = ", ".join([v for v in SPATIOTEMP_PRIORITY if v in vars_for_llm]) or "year/latitude/longitude"

    text = llm_generate(
    n=args.n,
    theme=args.theme,
    available_vars=vars_for_llm,
    target_y=target_y,
    model=args.model,
    temperature=args.temperature,
    _evo_policy_ignored=None,
    knowledge_hints=kb_bullets,
    seed_examples=seed_examples,
    coverage_hint=coverage_hint_text,
    data_profile=data_profile,
    slice_hint=slice_hint,
    conflict_hint=conflict_hint,
    legacy_hint=legacy_hint,
    diversity_hint=diversity_hint,
    spatiotemp_hint=spatiotemp_hint,
    proxy_hint=proxy_hint,
    max_x=args.max_x,
    max_inter=args.max_inter,
    max_conf=args.max_conf,
    forbid_main=sorted(forbid) if forbid else None,
)


    try:
        items = extract_json_array(text)
    except json.JSONDecodeError as e:
        ts = time.strftime("%Y%m%d-%H%M%S")
        dump = Path("outputs") / f"hypotheses_raw_error_{ts}.txt"
        Path("outputs").mkdir(exist_ok=True)
        dump.write_text(text, encoding="utf-8")

        start = max(e.pos - 60, 0)
        end = min(e.pos + 60, len(text))
        context = text[start:end].replace("\n", "\\n")
        print(f"[ERROR] LLM 返回的 JSON 解析失败（pos={e.pos}）。原文已保存：{dump}")
        print(f"[HINT] 出错附近片段：...{context}...")
        raise

    # 消毒：代理移位 + 限制复杂度
    def _sanitize_item(item, forbid_main_set, max_x, max_inter, max_conf, available_vars_set):
        item = dict(item)
        var = item.get("variables", {}) or {}
        x = list(var.get("x") or [])
        conf = list(item.get("confounders") or [])
        sign = dict(item.get("expected_sign") or {})

        moved = []
        x_kept = []
        for v in x:
            if v in forbid_main_set:
                conf.append(v)
                moved.append(v)
                sign.pop(v, None)
            else:
                x_kept.append(v)
        x = x_kept

        inter_keys = [k for k in list(sign.keys()) if ":" in k]
        for k in inter_keys:
            a, b = k.split(":", 1)
            if a in forbid_main_set or b in forbid_main_set:
                sign.pop(k, None)

        if len(x) > max_x:
            x = x[:max_x]

        kept_inter = [k for k in sign.keys() if ":" in k]
        if len(kept_inter) > max_inter:
            for k in kept_inter[max_inter:]:
                sign.pop(k, None)

        if len(conf) > max_conf:
            conf = conf[:max_conf]

        # 至少包含一个空间/时间变量
        if not any(v in SPATIOTEMP_PRIORITY for v in x):
            for cand in SPATIOTEMP_PRIORITY:
                if cand in available_vars_set and cand not in x:
                    x.append(cand)
                    break
            if len(x) > max_x:
                x = x[:max_x]

        # 若 x 全是土壤域变量，尝试强制加入 1 个非土壤变量以提升多样性
        if x and all(v in SOIL_HEAVY_VARS for v in x):
            for cand in NON_SOIL_PRIORITY:
                if cand in available_vars_set and cand not in x:
                    x.append(cand)
                    break
            # 控制长度
            if len(x) > max_x:
                x = x[:max_x]

        if not x:
            x = ["slope"]
            sign.setdefault("slope", "+")

        var["x"] = x
        item["variables"] = var
        item["confounders"] = conf
        item["expected_sign"] = sign

        note = item.get("notes") or ""
        if moved:
            note = (note + " | auto-fix: moved from x to confounders -> " + ",".join(moved)).strip(" |")
        item["notes"] = note
        return item

    sanitized = [_sanitize_item(it, forbid, args.max_x, args.max_inter, args.max_conf, available_vars) for it in items]
    items = sanitized

    # 续号起点
    start_idx = 1
    if args.append and OUT_JSON.exists():
        old = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        max_id = 0
        for it in old:
            m = re.match(r"H(\d+)$", it.get("id", ""))
            if m:
                max_id = max(max_id, int(m.group(1)))
        start_idx = max_id + 1

    cleaned = sanitize_items(items, available_vars, start_idx=start_idx, target_y=target_y)
    if len(cleaned) != args.n:
        raise SystemExit(
            f"[ERROR] Step1(legacy) 输出条数异常：期望 {args.n}，实际 {len(cleaned)}。"
            "请检查模型输出与 JSON 解析日志。"
        )

    # === 用 KB 补齐 / 覆写 expected_sign ===
    ku_logs = post_enforce_with_knowledge(cleaned, kb_signs)

    if ku_logs:
        EVO_ACTION_MD.write_text("# Step1 KB actions\n\n" + "\n".join(ku_logs) + "\n", encoding="utf-8")
        print(f"[KB][Step1] wrote {EVO_ACTION_MD} with {len(ku_logs)} change(s)")
    else:
        print("[KB][Step1] 无需根据知识库调整 expected_sign。")

    all_items = merge_or_overwrite(cleaned, append=args.append)

    # ======= 按轮次保存快照 =======
    epoch = os.getenv("EPOCH", "").strip()
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_dir = TARGET_OUT_DIR / (f"epoch_{epoch}" if epoch else f"epoch_ts_{ts}")
    snap_dir.mkdir(parents=True, exist_ok=True)

    (snap_dir / "hypotheses.json").write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (snap_dir / "hypotheses_all.json").write_text(
        json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        (snap_dir / "hypotheses_raw.txt").write_text(OUT_RAW.read_text(encoding="utf-8"), encoding="utf-8")
    except Exception:
        pass
    for p in [EVO_PROMPT_MD, EVO_ACTION_MD, OUT_REQ]:
        try:
            if p.exists():
                (snap_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass

    # 兼容旧路径：将当前 target_y 的输出同步回根 outputs，便于 Step2/3 读取
    sync_global_artifacts(target_y)

    print(f"[SNAP] wrote per-epoch hypotheses to {snap_dir}")
    print(f"[OK] hypotheses.json 已写入，共 {len(all_items)} 条（本次新增 {len(cleaned)} 条）。")
    if not target_available:
        print(f".[NOTE] 要执行回归与评审，请在数据中补齐 '{target_y}' 列或改 --target-y。")

if __name__ == "__main__":
    main()
