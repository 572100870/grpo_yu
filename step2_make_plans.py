#### step2_make_plans.py
# -*- coding: utf-8 -*-
import os, json, re, argparse
from openai import OpenAI
from pathlib import Path
import pandas as pd
import math, random

# ========== CLI ==========
def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-planner", type=str, default=os.getenv("MODEL_PLANNER", "qwen3-coder-plus"))
    ap.add_argument("--forbid-main", type=str,
                    default=os.getenv("FORBID_MAIN", "rainfall_intensity,potential_evapotranspiration,drought_index"),
                    help="禁止作为 predictors.x 的变量（逗号分隔）；若出现会被移入 confounders，并移除相关 expected_sign/交互")
    ap.add_argument("--max-predictors", type=int, default=None,
                    help="可覆盖 outputs/complexity_policy.json 的 max_predictors")
    ap.add_argument("--max-interactions", type=int, default=None,
                    help="可覆盖 outputs/complexity_policy.json 的 max_interactions")
    # 接受层级（仅 KB）：accept 或 accept,weak-accept
    ap.add_argument("--kb-accept-levels", type=str, default=os.getenv("KB_ACCEPT_LEVELS", "accept"),
                    help="逗号分隔，纳入白名单的 KU 状态，默认仅 accept；可设为 'accept,weak-accept'")
    return ap

# ========== 常量/环境 ==========
API_KEY  = os.getenv("API_KEY", "")
BASE_URL = os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
if not API_KEY:
    raise SystemExit("请先 export API_KEY=你的百炼APIKey")

# === 输出根（支持多目标隔离） ===
OUT = Path(os.getenv("OUTPUT_ROOT", "outputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)

# === KB 路径（保留 EVO 文件名但不再使用 EVO） ===
KNOWLEDGE_PATH = OUT / "knowledge_base.json"

# === 数据源与目标列（由 run_loop / 环境传入）===
DATA_MODE = os.getenv("DATA_MODE", "multi")        # wide / multi
WIDE_CSV  = os.getenv("WIDE_CSV", "").strip()
TARGET_Y  = os.getenv("TARGET_Y", "").strip()      # 例如 soil_loss_proxy

# ====== Prompt（保持你原来的语义） ======
SYSTEM = (
    "你是一名严谨的数据科学工程师。你只需要根据给定的 Plan，"
    "输出一个 JSON 对象（不要任何解释/代码），用于填充固定的 Python 模板。\n"
    "字段说明：\n"
    "plan_id: 字符串；\n"
    "target_y: 目标变量（如 soil_loss_rate）；\n"
    "predictors_x: list[str]；\n"
    "confounders: list[str]；\n"
    "expected_sign: dict[str,'+'|'-']；可含交互键 'a:b'；\n"
    "formula: str（可选；留空则由模板自动构造，landuse 自动 C(landuse)）；\n"
    "winsorize_p: float，默认0.01；\n"
    "zscore_cols: list[str]；\n"
    "slice_bins/slice_labels: 可选；\n"
    "robust: 统一 'HC3'；\n"
    "where: str（可选；pandas.query 语法，如 \"slope > 15 and managed == 0\"）；\n"
    "extreme_def: 对极端雨日的定义（可选对象），字段：\n"
    "  method: 'year_global_p95'（默认）或 'location_year_p95'；\n"
    "  rain_day_min_mm: float（默认 1.0）；\n"
    "  absolute_mm: float（可选，如 20.0，生成一个绝对阈值极端日计数）。\n"
    "只输出 JSON，不要多余文字。"
)
SCHEMA = r"""（此处保持你原来的 SCHEMA 文本）"""

# ====== 工具函数 ======
ALIASES = {
    "NDVI": "NDVI_mean",
    "land_use": "landuse",
    "total_rainfall": "annual_total_precip",
    "extreme_rain_days": "extreme_rain_days_p95",
    "precipitation": "annual_total_precip",
    "temp": "temperature",
    "surface_temperature": "surface_temp",  # 宽表若叫 surface_temperature，此条不会生效，仅兜底示例
}
def canon(v: str) -> str:
    return ALIASES.get(v, v)

def _extract_json(s: str):
    m = re.search(r'(\[\s*\{.*\}\s*\])', s, flags=re.S)
    if m: return m.group(1)
    return s

def _coerce_plan_item(item, idx: int):
    if isinstance(item, dict):
        return item
    if isinstance(item, str):
        s = item.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except Exception:
                pass
    print(f"[WARN] plan item #{idx} is not a JSON object; skip.")
    return None

def _load_complexity_policy(path=None) -> dict:
    if path is None:
        path = OUT / "complexity_policy.json"
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            obj = {}
    except Exception:
        obj = {}
    obj.setdefault("max_predictors", 6)
    obj.setdefault("max_interactions", 4)
    obj.setdefault("free_explore_ratio", 0.15)  # 非 KB 的自由探索名额占比
    return obj

def _enforce_complexity_limits(p: dict, max_pred: int, max_inter: int) -> None:
    # 1) 限流 predictors.x
    preds = (p.get("predictors") or {}).get("x")
    if preds is None:
        preds = (p.get("variables") or {}).get("x", [])
        p.setdefault("predictors", {})["x"] = preds
    if isinstance(preds, list) and len(preds) > max_pred:
        p["predictors"]["x"] = preds[:max_pred]

    # 2) 汇总交互集合，去重限流
    inter_all = []
    for k in ("interactions_planned", "interactions_explore", "interactions"):
        vs = p.get(k) or []
        inter_all.extend(vs if isinstance(vs, list) else [])
    seen = set(); uniq = []
    for t in inter_all:
        t = str(t).strip()
        if t and t not in seen:
            seen.add(t); uniq.append(t)
    if len(uniq) > max_inter:
        uniq = uniq[:max_inter]
    if uniq:
        p["interactions_planned"] = uniq
    p["interactions_explore"] = []
    p["interactions"] = []

    # 3) 清理 expected_sign 的孤儿键
    xs = set(p.get("predictors", {}).get("x", []))
    inters = set(p.get("interactions_planned", []))
    keep = set(xs) | set(inters)
    es = p.get("expected_sign") or {}
    if isinstance(es, dict):
        es2 = {}
        for k, v in es.items():
            kk = str(k).strip()
            if (":" in kk and kk in keep) or (":" not in kk and kk in keep):
                es2[kk] = v
        p["expected_sign"] = es2

# === Step2 里的“代理变量护栏”：把禁用主效应的变量从 x 挪到 confounders，清理相关符号/交互 ===
def _apply_proxy_guard(p: dict, forbid: set[str], available_vars: set[str]):
    if not forbid: return
    preds = p.get("predictors") or {}
    X   = list(preds.get("x") or [])
    conf= list(p.get("confounders") or [])
    es  = dict(p.get("expected_sign") or {})
    ip  = list(p.get("interactions_planned") or [])
    ie  = list(p.get("interactions_explore") or [])
    ii  = list(p.get("interactions") or [])

    moved = []
    X_kept = []
    for v in X:
        if v in forbid:
            conf.append(v)
            moved.append(v)
            es.pop(v, None)
        else:
            X_kept.append(v)
    X = X_kept

    def _drop_inter(lst):
        kept=[]
        for key in lst:
            k2 = re.sub(r":C\(([^)]+)\)", r":\1", key)
            if ":" in k2:
                a,b = [s.strip() for s in k2.split(":",1)]
                if a in forbid or b in forbid:
                    es.pop(k2, None)
                    es.pop(key, None)
                    continue
            kept.append(key)
        return kept

    ip = _drop_inter(ip)
    ie = _drop_inter(ie)
    ii = _drop_inter(ii)

    # 兜底：如果全被挪空，给 slope 或任意可用非代理
    if not X:
        if "slope" in available_vars:
            X = ["slope"]
            es.setdefault("slope", "+")
        else:
            for anyv in available_vars:
                if anyv not in forbid and anyv not in {"soil_loss_rate", "soil_loss_proxy"}:
                    X = [anyv]; break

    preds["x"] = X
    p["predictors"] = preds
    conf = list(dict.fromkeys(conf))
    p["confounders"] = conf
    p["expected_sign"] = es
    p["interactions_planned"] = ip
    p["interactions_explore"] = ie
    p["interactions"] = ii

    if moved:
        note = (p.get("notes") or "")
        note = (note + f" | auto-fix(step2): moved proxies to confounders -> {','.join(moved)}").strip(" |")
        p["notes"] = note

# ====== 数据字段可用集合检测 ======
def detect_available_vars():
    if DATA_MODE == "wide" and WIDE_CSV:
        p = Path(WIDE_CSV)
        if not p.exists():
            raise SystemExit(f"[FATAL] WIDE_CSV 不存在：{p}")
        cols = set(pd.read_csv(p, nrows=1).columns)
        available = set()
        for c in cols:
            available.add(c)
            available.add(canon(c))
        available |= {
            "annual_total_precip", "extreme_rain_days_p95", "rainfall_intensity",
            "drought_index", "soil_loss_proxy"
        }
        print(f"[INFO] 数据源: wide_csv -> {p}")
        print(f"[INFO] 可用变量（规范名）: {sorted(available)[:12]} ... (共{len(available)}个)")
        return available
    else:
        available = {
            "soil_loss_rate",
            "rainfall_intensity", "annual_total_precip", "extreme_rain_days_p95",
            "slope", "elevation", "NDVI_mean", "landuse",
            "soil_organic_carbon", "pH",
            "drought_index", "cropland_ratio", "soil_loss_proxy"
        }
        print(f"[INFO] 数据源: fake_data 多表（兼容集）")
        return available

# ====== 清洗计划 ======
def sanitize_var_list(lst, pid: str, available_vars: set):
    out = []
    for x in lst or []:
        cx = canon(str(x))
        if cx in available_vars:
            out.append(cx)
        else:
            print(f"[WARN][{pid}] 变量 {x} (=> {cx}) 不在可用集合中，已剔除。")
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x); uniq.append(x)
    return uniq

def _infer_where_from_text(text: str) -> str:
    text = (text or "").lower()
    parts = []
    if ("坡度" in text and ("15" in text or "十五" in text)) or re.search(r">\s*15", text):
        parts.append("slope > 15")
    if ("排除" in text) and ("治理" in text or "人为" in text or "整治" in text):
        parts.append("(managed == 0 or managed.isnull())")
    if "非治理" in text or "ungoverned" in text or "unmanaged" in text:
        parts.append("(managed == 0 or managed.isnull())")
    return " and ".join(parts) if parts else ""

def sanitize_plan(p: dict, available_vars: set):
    """逐条清洗/兜底"""
    if not isinstance(p, dict):
        return None
    pid = p.get("plan_id", "UNKNOWN")

    # hypothesis_id 兜底
    hid = p.get("hypothesis_id")
    if not hid and isinstance(pid, str):
        m = re.search(r"P-(H\d+)", pid)
        if m:
            hid = m.group(1)
    if hid:
        p["hypothesis_id"] = hid

    # 目标变量：优先 env，其次 planner
    tgt = (p.get("target") or {})
    y_from_plan = canon(tgt.get("y", "").strip()) if isinstance(tgt, dict) else ""
    y = TARGET_Y or y_from_plan or "soil_loss_rate"
    if y not in available_vars:
        if "soil_loss_proxy" in available_vars:
            print(f"[WARN][{pid}] 目标变量 {y} 不存在，自动改为 soil_loss_proxy。")
            y = "soil_loss_proxy"
        else:
            print(f"[SKIP][{pid}] 目标变量 {y} 不可用，跳过该计划。")
            return None
    p.setdefault("target", {})["y"] = y

    # 预测变量：兼容多路径
    preds = p.get("predictors") or {}
    x_raw = []
    if isinstance(preds, dict) and isinstance(preds.get("x"), list):
        x_raw += preds.get("x", [])
    if isinstance(p.get("predictors_x"), list):
        x_raw += p.get("predictors_x", [])
    if isinstance(p.get("x"), list):
        x_raw += p.get("x", [])
    x = sanitize_var_list(x_raw, pid, available_vars)
    if not x:
        print(f"[SKIP][{pid}] 无可用预测变量，跳过该计划。")
        return None
    preds = preds if isinstance(preds, dict) else {}
    preds["x"] = x
    p["predictors"] = preds  # 统一写回到 predictors.x

    # expected_sign
    es_in = p.get("expected_sign") or preds.get("expected_sign") or {}
    es = {}
    if isinstance(es_in, dict):
        for k, s in es_in.items():
            ck = canon(k)
            if ck in available_vars or ":" in ck:
                es[ck] = s
            else:
                print(f"[WARN][{pid}] expected_sign 的 {k} (=> {ck}) 无效，忽略。")
    p["expected_sign"] = es

    # confounders
    p["confounders"] = sanitize_var_list(p.get("confounders", []), pid, available_vars)

    # where
    where = (p.get("where") or "").strip()
    if not where:
        where = _infer_where_from_text((p.get("statement") or "") + " " + (p.get("notes") or ""))
    p["where"] = where

    # 极端雨日定义兜底
    extreme_def = p.get("extreme_def") or {}
    if not isinstance(extreme_def, dict):
        extreme_def = {}
    extreme_def.setdefault("method", "year_global_p95")
    extreme_def.setdefault("rain_day_min_mm", 1.0)
    extreme_def.setdefault("absolute_mm", 20.0)
    p["extreme_def"] = extreme_def

    return p

# ========= 交互/调节 推断与注入 =========
_MOD_HINT_WORDS = [
    "调节", "被放大", "放大", "加剧", "尤其", "更显著", "更明显", "明显",
    "交互", "交互项", "交叉", "交叉项",
    "moderate", "moderation", "amplif", "attenuat",
    "interaction", "interact"
]
_TEXT2MOD = [
    (["渗透率", "permeability"], "permeability"),
    (["干旱", "drought"], "drought_index"),
    (["坡度", "slope"], "slope"),
]
def _has_mod_hint(text: str) -> bool:
    t = (text or "").lower()
    return any(w in t for w in _MOD_HINT_WORDS)

def _infer_mods_for_plan(p: dict, available_vars: set) -> list[str]:
    text = f"{p.get('statement','')} {p.get('notes','')}"
    preds = (p.get("predictors", {}) or {}).get("x", []) or (p.get("variables", {}) or {}).get("x", [])
    preds = [canon(x) for x in preds]
    mods = []
    if _has_mod_hint(text):
        for keys, mod in _TEXT2MOD:
            if any(k.lower() in text.lower() for k in keys):
                if mod in available_vars:
                    mods.append(mod)
        for candidate in ("slope", "permeability", "drought_index"):
            if candidate in preds and candidate in available_vars:
                mods.append(candidate)
    seen, out = set(), []
    for z in mods:
        if z and z not in seen:
            seen.add(z); out.append(z)
    return out

CATEGORICAL_VARS = {"soil_type", "landuse", "geological_lithology"}

def _is_categorical(v: str) -> bool:
    return canon(v) in CATEGORICAL_VARS
def _is_numeric(v: str) -> bool:
    return not _is_categorical(v)

def _build_planned_interactions(p: dict, mods: list[str]) -> list[str]:
    preds = (p.get("predictors", {}) or {}).get("x", []) or (p.get("variables", {}) or {}).get("x", [])
    out = []
    for x in preds:
        for z in mods:
            xc, zc = canon(x), canon(z)
            if xc != zc and _is_numeric(xc) and _is_categorical(zc):
                out.append(f"{xc}:{zc}")
    seen=set(); ret=[]
    for t in out:
        if t not in seen:
            seen.add(t); ret.append(t)
    return ret

def _filter_explore_interactions(interactions: list[str]) -> list[str]:
    out=[]
    for t in interactions or []:
        parts = [canon(s.strip()) for s in str(t).split(":")]
        if len(parts)!=2:
            continue
        a, b = parts
        if a==b:
            continue
        if (_is_numeric(a) and _is_categorical(b)) or (_is_numeric(b) and _is_categorical(a)):
            out.append(f"{a}:{b}")
    seen=set(); ret=[]
    for t in out:
        if t not in seen:
            seen.add(t); ret.append(t)
    return ret

# =========（KB）知识库 =========
def _load_knowledge(path=KNOWLEDGE_PATH, accept_levels=("accept",), target_y: str | None = None):
    """
    返回 {'var': {var: sign}, 'inter': {a:b: sign}, 'var_set': set, 'inter_set': set}
    仅采纳知识库中 status ∈ accept_levels 的 KU。
    兼容老格式：variable_directions / interaction_directions 或列表 kus。
    """
    try:
        kb = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    var_dir, inter_dir = {}, {}

    # 1) 新格式：knowledge_units
    if isinstance(kb, dict) and isinstance(kb.get("knowledge_units"), list):
        wanted_status = {s.strip().lower() for s in accept_levels}
        for ku in kb["knowledge_units"]:
            y = (ku.get("y") or "").strip()
            if target_y and y and y != target_y:
                continue
            # 兼容 status/evidence.decision 双路径
            st = (ku.get("status") or "").strip().lower()
            if not st:
                st = (ku.get("evidence", {}) or {}).get("decision", "").strip().lower()
            if st not in wanted_status:
                continue
            c = ku.get("canonical") or {}
            direction = (c.get("direction") or ku.get("direction") or {})
            for k, s in direction.items():
                if ":" in k:
                    inter_dir.setdefault(canon(k), s)
                else:
                    var_dir.setdefault(canon(k), s)

    # 2) 兼容：flat 字典
    if isinstance(kb, dict):
        for k, s in (kb.get("variable_directions") or {}).items():
            var_dir.setdefault(canon(k), s)
        for k, s in (kb.get("interaction_directions") or {}).items():
            inter_dir.setdefault(canon(k), s)

    # 3) 兼容：kus 列表
    if isinstance(kb, list):
        for ku in kb:
            for k, s in (ku.get("directions") or {}).items():
                if ":" in k:
                    inter_dir.setdefault(canon(k), s)
                else:
                    var_dir.setdefault(canon(k), s)

    return {
        "var": var_dir, "inter": inter_dir,
        "var_set": set(var_dir.keys()),
        "inter_set": set(inter_dir.keys())
    }

def _apply_knowledge_to_plan(p: dict, kb) -> bool:
    if not kb:
        return False
    changed = False
    es = p.get("expected_sign") or {}
    if not isinstance(es, dict): es = {}
    for x in (p.get("predictors", {}) or {}).get("x", []):
        if x not in es and x in kb["var"]:
            s = kb["var"][x]
            if s in {"+","-"}:
                es[x] = s; changed = True
    keys = set(p.get("interactions_planned", []) or []) | set(p.get("interactions_explore", []) or []) | set(p.get("interactions", []) or [])
    for k in keys:
        k2 = re.sub(r":C\(([^)]+)\)", r":\1", k)
        if k2 not in es and k2 in kb["inter"]:
            s = kb["inter"][k2]
            if s in {"+","-"}:
                es[k2] = s; changed = True
    if changed:
        p["expected_sign"] = es
    return changed

def _prioritize_with_kb_and_caps(p: dict, kb_sets: dict, max_pred: int, max_inter: int, free_ratio: float):
    """
    1) 预测变量：KB 白名单优先；非 KB 仅保留 ceil(max_pred * free_ratio)
    2) 交互同理（对 interactions_planned 生效）
    """
    # ---- predictors.x ----
    X = list((p.get("predictors") or {}).get("x") or [])
    X_kb   = [v for v in X if v in kb_sets["var_set"]]
    X_free = [v for v in X if v not in kb_sets["var_set"]]
    allow_free_pred = max(0, int(math.ceil(max_pred * float(free_ratio or 0))))
    new_X = (X_kb + X_free[:allow_free_pred])[:max_pred]
    # 兜底：避免被清空
    if not new_X and X_free:
        new_X = X_free[:max(1, allow_free_pred, 1)]
    p.setdefault("predictors", {})["x"] = new_X

    # ---- interactions_planned ----
    ip = list(p.get("interactions_planned") or [])
    # 统一 canon 以匹配 KB
    def canon_inter(key: str) -> str:
        return re.sub(r":C\(([^)]+)\)", r":\1", key.strip())
    ip_kb   = [t for t in ip if canon_inter(t) in kb_sets["inter_set"]]
    ip_free = [t for t in ip if canon_inter(t) not in kb_sets["inter_set"]]
    allow_free_inter = max(0, int(math.ceil(max_inter * float(free_ratio or 0))))
    new_ip = (ip_kb + ip_free[:allow_free_inter])[:max_inter]
    # 兜底
    if not new_ip and ip_free:
        new_ip = ip_free[:max(0, allow_free_inter)]
    p["interactions_planned"] = new_ip
    # 其余交互清空，统一走 planned
    p["interactions_explore"] = []
    p["interactions"] = []

# ========== 主流程 ==========
def main():
    args = build_argparser().parse_args()
    forbid_set = {s.strip() for s in (args.forbid_main or "").split(",") if s.strip()}

    # 读取上一步生成的假说
    hypo_path = OUT / "hypotheses.json"
    if not hypo_path.exists():
        raise SystemExit(f"未找到 {hypo_path}，请先完成步骤1。")
    hypotheses = json.loads(hypo_path.read_text(encoding="utf-8"))

    # 构造 Planner 提示
    USER = (
        "以下为待规划的假说(JSON)：\n"
        + json.dumps(hypotheses, ensure_ascii=False, indent=2)
        + "\n\n请基于上述假说生成对应的 Plan（数组），遵循本 Schema：\n"
        + SCHEMA
    )

    # 调 LLM 生成 plans_raw
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    resp = client.chat.completions.create(
        model=args.model_planner,
        messages=[{"role":"system","content": SYSTEM},
                  {"role":"user","content": USER}],
        temperature=0.2, top_p=0.9, seed=42
    )
    raw = resp.choices[0].message.content.strip()
    (OUT / "plans_raw.txt").write_text(raw, encoding="utf-8")

    try:
        plans = json.loads(_extract_json(raw))
    except Exception as e:
        raise SystemExit(f"[FATAL] 解析 Planner 输出失败，请查看 {OUT/'plans_raw.txt'}。错误：{e}")

    if isinstance(plans, dict):
        if isinstance(plans.get("plans"), list):
            plans = plans["plans"]
        else:
            plans = [plans]
    if not isinstance(plans, list):
        raise SystemExit(f"[FATAL] Planner output is not a list; check {OUT/'plans_raw.txt'}.")

    normalized_plans = []
    for idx, item in enumerate(plans):
        p = _coerce_plan_item(item, idx)
        if p is not None:
            normalized_plans.append(p)
    plans = normalized_plans

    # 可用字段集合
    available_vars = detect_available_vars()

    # 逐条清洗
    sanitized = []
    for p in plans:
        q = sanitize_plan(p, available_vars)
        if q:
            sanitized.append(q)
    if not sanitized:
        raise SystemExit("[FATAL] 经过校验后没有可用的计划，请检查 Planner 输出、目标列或数据字段。")

    # 交互/调节注入
    for p in sanitized:
        mods = _infer_mods_for_plan(p, available_vars)
        if mods:
            p["moderators"] = mods
            # 同步交互方向（初始偏置，后续 KB 可能覆盖）
            es = p.get("expected_sign") or {}
            if not isinstance(es, dict): es = {}
            preds = (p.get("predictors", {}) or {}).get("x", [])
            for z in mods:
                for x in preds:
                    x_c, z_c = canon(x), canon(z)
                    key = f"{x_c}:{z_c}"
                    es.setdefault(key, "-" if z_c == "drought_index" else "+")
            p["expected_sign"] = es
        p["interactions_planned"]  = _build_planned_interactions(p, mods)
        raw_inter = p.get("interactions", [])
        p["interactions_explore"]  = _filter_explore_interactions(raw_inter)
        # 清理多余 expected_sign
        es = p.get("expected_sign") or {}
        keep = set(p["interactions_planned"]) | set(p["interactions_explore"]) | set((p.get("predictors",{}) or {}).get("x", []))
        p["expected_sign"] = {k:v for k,v in es.items() if (canon(k.split(":")[0]) in keep or k in keep)}

    # 代理护栏（和 step1 对齐）
    for p in sanitized:
        _apply_proxy_guard(p, forbid_set, available_vars)

    # ===== KB：加载 + 应用方向 + 白名单优先裁剪 =====
    accept_levels = tuple([s.strip() for s in (args.kb_accept_levels or "accept").split(",") if s.strip()])
    kb = _load_knowledge(accept_levels=accept_levels, target_y=TARGET_Y or None)
    kb_changes = 0
    if kb:
        for p in sanitized:
            if _apply_knowledge_to_plan(p, kb):
                kb_changes += 1
    else:
        print("[KB] no knowledge_base.json; skip knowledge augmentation.")

    # 复杂度策略：文件 + 可被 CLI 覆盖
    _comp = _load_complexity_policy()
    if args.max_predictors is not None:
        _comp["max_predictors"] = int(args.max_predictors)
    if args.max_interactions is not None:
        _comp["max_interactions"] = int(args.max_interactions)
    _max_pred = int(_comp.get("max_predictors", 6))
    _max_inter = int(_comp.get("max_interactions", 4))
    _free_ratio = float(_comp.get("free_explore_ratio", 0.15))

    # 先做“KB 白名单优先 + 自由探索比例”裁剪，再做统一 orphan 清理
    if kb:
        kb_sets = {"var_set": kb["var_set"], "inter_set": kb["inter_set"]}
        for _p in sanitized:
            _prioritize_with_kb_and_caps(_p, kb_sets, _max_pred, _max_inter, _free_ratio)
    for _p in sanitized:
        _enforce_complexity_limits(_p, _max_pred, _max_inter)

    print(f"[KB] knowledge applied (sign-updated plans: {kb_changes}); "
          f"policy: max_predictors={_max_pred}, max_interactions={_max_inter}, free_explore_ratio={_free_ratio}")

    # 写出 plans.json
    (OUT / "plans.json").write_text(json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8")

    # 安全打印：缺失 hypothesis_id 时从 plan_id 推断
    cover = []
    for p in sanitized:
        hid = p.get("hypothesis_id")
        if not hid and isinstance(p.get("plan_id"), str):
            m = re.search(r"P-(H\d+)", p["plan_id"])
            if m:
                hid = m.group(1)
        cover.append(hid or p.get("plan_id", "UNKNOWN"))

    print(f"[OK] 规划完成：{OUT/'plans.json'}（{len(sanitized)} 条，覆盖 {sorted(set(cover))}）")

if __name__ == "__main__":
    main()
