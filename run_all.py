# -*- coding: utf-8 -*-
"""
run_all.py
从 step1 到 step7 的总控脚本，支持：
- --n / --n-hypotheses 控制 step1 生成假说数量
- --append-hypotheses 追加模式（续号）
- --auto-yes 冻结评分规则时自动确认
- --topN、--min-decision 控制 Step7 的输出
- --api-key、--base-url 通过 CLI 注入模型密钥/端点（子进程继承）
- --from、--to 跑部分区间

新增（与你现有代码配套）：
- --data-mode {wide,multi} 选择“单张宽表 / 多表（fake_data）”
- --wide-csv 宽表路径（wide 模式必填）
- --auto-complement 宽表缺列时调用 compute_complementary_index.py 自动补齐，并生成 .enhanced.csv
- --target-y 目标变量列名（默认 soil_loss_rate）
- 自动“增强表接力”：Step1 如果生成了 <wide>.enhanced.csv，Step2/3 将自动改用它

本次新增（可选透传，不影响原有调用）：
- --theme                透传给 step1（不传则用 step1 默认）
- --step1-backend        选择 Step1 后端：legacy/langgraph/autogen（非 legacy 时调用 step1_orchestrated.py）
- --step1-model          透传给 step1 的 --model
- --step1-temperature    透传给 step1 的 --temperature
- --epoch                透传给 step9（用于在 outputs/epoch_{k}/ 下归档）
- --evo-alpha / --evo-effect-min / --evo-min-count  透传给 step9 的聚合阈值
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

# ===== [新增] 计时工具（最小增量，不影响原逻辑） =====
import time, datetime
from pathlib import Path as _Path

def _now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")

def _fmt_secs(s: float) -> str:
    s = float(s)
    m, sec = divmod(int(round(s)), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h{m:02d}m{sec:02d}s" if h else (f"{m:d}m{sec:02d}s" if m else f"{sec:d}s")

class _Stopwatch:
    """with _Stopwatch('StepX', sink): 包裹任意步骤；异常不吞"""
    def __init__(self, name, sink_list):
        self.name = name
        self._sink = sink_list
    def __enter__(self):
        self._t0 = time.perf_counter()
        self._start = _now_iso()
        return self
    def __exit__(self, exc_type, exc, tb):
        elapsed = time.perf_counter() - self._t0
        self._sink.append({
            "step": self.name,
            "start": self._start,
            "end": _now_iso(),
            "seconds": round(elapsed, 3)
        })
        print(f"[TIMER] {self.name}: {_fmt_secs(elapsed)}")
        return False
# =====================================================


# === 路径基准：以脚本所在目录为根，统一用绝对路径调用子脚本，避免 CWD 干扰 ===
ROOT = pathlib.Path(__file__).resolve().parent
# 允许通过环境变量/CLI 覆盖输出根目录，支持多目标隔离
OUT = pathlib.Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)

# 固定脚本（step1 动态拼接命令；step5 特殊处理）
STEP_SCRIPTS = {
    2: ["step2_make_plans.py"],
    3: ["step3_make_scripts.py", "--run"],   # 生成并立即运行各 runner
    6: ["step6_llm_explain.py"],
    7: ["step7_select_and_viz.py"],
}

# 统一的决策等级排序（用于 Step7 汇总）
DEC_RANK = {"reject": 0, "revise": 1, "weak-accept": 2, "accept": 3}


# ---------- 小工具：以绝对路径运行同目录下脚本 ----------
def run_py(cmd):
    """
    允许传入 '字符串'（仅脚本名），或 '列表/元组'（脚本名 + 参数）。
    打印实际执行命令，便于排错。
    """
    if isinstance(cmd, (list, tuple)):
        script = cmd[0]
        args = list(cmd[1:])
    else:
        script = cmd
        args = []

    p = ROOT / script
    if not p.exists():
        raise SystemExit(f"找不到脚本：{p}")

    pretty = " ".join(map(str, [sys.executable, str(p), *args]))
    print(f"\n$ {pretty}")
    subprocess.run([sys.executable, str(p), *args], check=True)


# ---------- 评分规则相关 ----------
def policy_path():
    """返回评分规则文件的绝对路径"""
    return OUT / "scoring_policy.json"


def load_json(p):
    """读取 JSON 文件"""
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def dump_json(p, obj):
    """写回 JSON 文件（中文友好）"""
    pathlib.Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def print_policy_summary(pol: dict):
    """命令行输出计分规则关键信息"""
    print("\n==== 计分规则草案（摘要） ====")
    print(f"draft: {pol.get('draft', True)}")
    weights = pol.get("weights") or pol.get("score_weights")
    thresholds = pol.get("thresholds") or pol.get("accept_thresholds")
    if weights:
        print("[权重]", json.dumps(weights, ensure_ascii=False))
    if thresholds:
        print("[阈值]", json.dumps(thresholds, ensure_ascii=False))
    if not weights and not thresholds:
        print(json.dumps(pol, ensure_ascii=False, indent=2))
    print("================================\n")


def ensure_outputs_symlink(out_path: pathlib.Path):
    """
    为未适配 OUTPUT_ROOT 的脚本提供兼容：将仓库根的 outputs 符号链接到指定 out_path。
    若 outputs 已存在且非符号链接且路径不同，则仅提示，不强行覆盖。
    """
    link = ROOT / "outputs"
    try:
        if link.exists() or link.is_symlink():
            try:
                if link.resolve() == out_path.resolve():
                    return
            except Exception:
                pass
            if link.is_symlink():
                link.unlink()
            else:
                # 备份现有 outputs，避免覆盖数据
                ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                backup = link.with_name(f"outputs_backup_{ts}")
                link.rename(backup)
                print(f"[FRESH] 已将现有 outputs 备份为 {backup.name}")
        link.symlink_to(out_path, target_is_directory=True)
    except Exception as e:
        print(f"[WARN] 创建 outputs -> {out_path} 的符号链接失败：{e}")


def ensure_policy_frozen(auto_yes: bool):
    """
    Step5 的行为：
    - 若无 scoring_policy.json 或 draft=True：先 --init-policy 生成草案并确认，置 draft=false；
    - 否则直接执行正式评估。
    """
    pol_file = policy_path()

    # 是否需要“初始化草案”
    need_init = True
    if pol_file.exists():
        try:
            pol = load_json(pol_file)
            need_init = pol.get("draft", True)
        except Exception:
            need_init = True

    # 首次：生成草案并冻结
    if need_init:
        print("\n[Step5] 生成计分规则草案：")
        run_py(["step5_policy_and_eval.py", "--init-policy"])
        pol = load_json(pol_file)
        print_policy_summary(pol)

        if auto_yes:
            print("[auto-yes] 已自动确认冻结。")
        else:
            ans = input("请确认是否冻结规则（y 确认/其他键取消）：").strip().lower()
            if ans != "y":
                print("已取消。你可编辑 outputs/scoring_policy.json 后重跑本脚本。")
                sys.exit(0)

        pol["draft"] = False
        dump_json(pol_file, pol)
        print("[OK] 已写回 draft=false 并冻结。")

    # 再跑正式评估（确定性评分）
    print("\n[Step5] 正式评估（根据冻结规则）：")
    run_py(["step5_policy_and_eval.py"])
    print("[OK] 评分完成。")


def update_target_env_from_outputs():
    """
    尝试从 outputs/current_target_y.txt 读取 Step1 真实选择的 target_y，
    并写回环境变量（用于后续 Step2/Step5/Step9 分桶）。
    """
    cur = OUT / "current_target_y.txt"
    if not cur.exists():
        return None
    try:
        ty = cur.read_text(encoding="utf-8").strip()
    except Exception:
        return None
    if not ty:
        return None
    os.environ["TARGET_Y"] = ty
    print(f"[DATA] detected target_y from outputs/current_target_y.txt -> {ty}")
    return ty


# ---------- Step7：打印 TopN ----------
def print_topN_from_evals(topN: int, min_decision: str):
    """从 outputs/eval_index.json 或 outputs/eval_*.json 汇总，打印 TopN"""
    idx = OUT / "eval_index.json"
    if idx.exists():
        evals = load_json(idx)
    else:
        evals = {}
        for p in OUT.glob("eval_*.json"):
            if p.name == "eval_index.json":
                continue
            pid = p.stem.replace("eval_", "")
            try:
                evals[pid] = load_json(p)
            except Exception:
                pass

    if not evals:
        print("[WARN] 未找到评估结果。")
        return

    rows = []
    for pid, ev in evals.items():
        dec = ev.get("decision", "reject")
        score = ev.get("overall_score_0_100", 0)
        rows.append({"plan_id": pid, "decision": dec, "score": score, "dec_rank": DEC_RANK.get(dec, 0)})

    min_rank = DEC_RANK.get(min_decision, 0)
    keep = [r for r in rows if r["dec_rank"] >= min_rank] or rows[:]
    keep.sort(key=lambda r: (r["dec_rank"], r["score"]), reverse=True)
    top = keep[:topN]

    print("\n===== Top 推荐（Step7 口径）=====")
    for i, r in enumerate(top, 1):
        print(f"{i}. {r['plan_id']}   决策={r['decision']}   分数={r['score']}")
    print("================================\n")


# ---------- 宽表增强表“接力” ----------
def maybe_switch_to_enhanced_in_env():
    """
    若当前是宽表模式且存在 <WIDE_CSV>.enhanced.csv，
    则把环境变量 WIDE_CSV / DATA_WIDE 改为增强表路径（仅影响后续子进程）。
    """
    data_mode = os.getenv("DATA_MODE", "")
    wide_csv = os.getenv("WIDE_CSV", "")
    if data_mode != "wide" or not wide_csv:
        return
    p = pathlib.Path(wide_csv).resolve()
    p_enh = p.with_suffix(".enhanced.csv")
    if p_enh.exists():
        os.environ["WIDE_CSV"] = str(p_enh)
        os.environ["DATA_WIDE"] = str(p_enh)  # step3_make_scripts.py 会读取 DATA_WIDE
        print(f"[DATA] propagate WIDE_CSV -> {p_enh}")
    else:
        # 没有生成增强表也提示一下当前仍使用原表
        print(f"[DATA] mode=wide, wide_csv={p}")


def _backup_file(path: pathlib.Path, tag: str):
    """碰到新的批次时，把历史文件做备份，以免互相污染。"""
    if not path.exists():
        return
    backup = path.with_name(f"{path.name}.bak_{tag}")
    path.rename(backup)
    print(f"[FRESH] {path.name} -> {backup.name}")


def reset_workspace_for_fresh_run(local_only: bool = False):
    """
    彻底切换到一个干净的 outputs/hypotheses/plans 环境，避免新批次受到旧产物影响。
    - 默认模式（local_only=False）：保持原行为，迁移仓库根的 outputs、hypotheses/plans 等，
      清理 scripts/H*_runner.py
    - 本地模式（local_only=True）：仅针对当前 OUT 目录做备份/清空，不触碰仓库根的文件。
    """
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if local_only:
        # 仅在当前 OUTPUT_ROOT 内部清理，避免并行 y 互相干扰
        if OUT.exists() and any(OUT.iterdir()):
            target = OUT.parent / f"{OUT.name}_bak_{ts}"
            shutil.move(str(OUT), str(target))
            print(f"[FRESH][local] 旧 {OUT.name} -> {target}")
        OUT.mkdir(exist_ok=True)
        return

    archive_root = ROOT / "outputs_archive"
    archive_root.mkdir(exist_ok=True)

    if OUT.exists() and any(OUT.iterdir()):
        target = archive_root / f"outputs_{ts}"
        shutil.move(str(OUT), str(target))
        print(f"[FRESH] 旧 outputs -> {target}")
    OUT.mkdir(exist_ok=True)

    for fname in ["hypotheses.json", "hypotheses_raw.txt",
                  "plans.json", "plans_raw.txt"]:
        _backup_file(ROOT / fname, ts)

    scripts_dir = ROOT / "scripts"
    if scripts_dir.exists():
        for runner in scripts_dir.glob("H*_runner.py"):
            runner.unlink()
        pycache = scripts_dir / "__pycache__"
        if pycache.exists():
            shutil.rmtree(pycache)
    print("[FRESH] scripts/H*_runner.py 已清空。")


def _find_latest_hypotheses_snapshot() -> pathlib.Path | None:
    """
    在 outputs/epoch_*/ 或 outputs/epoch_ts_*/ 下找到最新的 hypotheses.json。
    """
    candidates = []
    for patt in ("epoch_*", "epoch_ts_*"):
        candidates += list((OUT / patt).glob("hypotheses.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def sync_latest_hypotheses_to_root():
    """
    若跳过 Step1，可选将最新快照的 hypotheses*.json/hypotheses_raw.txt
    复制到仓库根目录，供 Step2/3 使用。
    """
    latest = _find_latest_hypotheses_snapshot()
    if not latest:
        print("[sync] 未找到 outputs/epoch_*/hypotheses.json，跳过同步。")
        return False

    src_dir = latest.parent
    targets = {
        "hypotheses.json": ROOT / "hypotheses.json",
        "hypotheses_raw.txt": ROOT / "hypotheses_raw.txt",
        "hypotheses_all.json": ROOT / "hypotheses_all.json",
    }
    copied = []
    for name, dst in targets.items():
        sp = src_dir / name
        if sp.exists():
            shutil.copy2(sp, dst)
            copied.append(dst.name)
    print(f"[sync] 已同步最新快照 ({src_dir.name}) 到根目录：{copied or '无可复制文件'}")
    return bool(copied)


# ========================== 主入口 ==========================
def main():
    ap = argparse.ArgumentParser()

    # ---- Step7 输出控制 ----
    ap.add_argument("--topN", type=int, default=3, help="Step7 打印 TopN（默认3）")
    ap.add_argument("--min-decision", default="weak-accept",
                    choices=["reject", "revise", "weak-accept", "accept"],
                    help="推荐最小决策等级筛选（默认 weak-accept）")

    # ---- 冻结规则自动确认 ----
    ap.add_argument("--auto-yes", action="store_true", help="冻结评分规则时自动确认（跳过交互）")

    # ---- 跳过 Step1 时的快照同步 ----
    ap.add_argument("--sync-latest-hypotheses", action="store_true",
                    help="当 from>1 跳过 Step1 时，将 outputs/epoch_*/ 最新 hypotheses*.json 同步到根目录")

    # ---- 选择步骤区间（已放宽到 1..9）----
    ap.add_argument("--from", dest="from_step", type=int, default=1, help="起始步骤（1-9）")
    ap.add_argument("--to", dest="to_step", type=int, default=9, help="结束步骤（1-9）")
    ap.add_argument("--output-root", dest="output_root", type=str, default=None,
                    help="指定输出根目录（默认 ./outputs），用于多目标隔离")
    ap.add_argument("--skip-symlink", action="store_true",
                    help="跳过在仓库根创建 outputs 符号链接（并行模式使用）")
    ap.add_argument("--local-fresh-run", action="store_true",
                    help="仅清理当前 OUTPUT_ROOT，不触碰仓库根 hypotheses/plans/scripts（并行隔离）")

    # ---- API 注入（子进程继承）----
    ap.add_argument("--api-key", dest="api_key")
    ap.add_argument("--base-url", dest="base_url")

    # ---- Step1：生成假说控制 ----
    ap.add_argument("--n-hypotheses", "--n", dest="n_hypotheses", type=int, default=3,
                    help="Step1 生成假说数量（默认3）")
    ap.add_argument("--append-hypotheses", action="store_true",
                    help="Step1 追加模式：将新假说追加到 hypotheses.json 并续号")
    ap.add_argument("--step1-backend", dest="step1_backend",
                    choices=["legacy", "langgraph", "autogen"], default="legacy",
                    help="Step1 生成后端：legacy(默认)/langgraph/autogen；非 legacy 时调用 step1_orchestrated.py")

    # （本次新增的 Step1 透传项，都是可选）
    ap.add_argument("--theme", dest="theme", default=None, help="透传 Step1 的 --theme")
    ap.add_argument("--step1-model", dest="step1_model", default=None, help="透传 Step1 的 --model")
    ap.add_argument("--step1-temperature", dest="step1_temperature", type=float, default=None,
                    help="透传 Step1 的 --temperature")

    # ---- 数据源选择 ----
    ap.add_argument("--data-mode", choices=["wide", "multi"],
                    help="wide=单张宽表; multi=多表流水线(fake_data)")
    ap.add_argument("--wide-csv", type=str, help="当 --data-mode=wide 时，指定宽表 CSV 路径")
    ap.add_argument("--auto-complement", action="store_true",
                    help="Step1 缺列时自动补齐（仅宽表模式）")
    ap.add_argument("--target-y", dest="target_y", default="soil_loss_rate",
                    help="Step1/2/3 使用的目标列名（默认 soil_loss_rate）")
    ap.add_argument("--fresh-run", action="store_true",
                    help="将 outputs/脚本 重置为全新批次，避免旧假说/指标影响本次实验")

    # ---- 是否在末尾生成演化指导 ----
    ap.add_argument("--with-evolution", action="store_true",
                    help="在末尾生成演化指导（Step9），输出到 outputs/evolution_guidance.json")

    # （本次新增：给 Step9 的透传）
    ap.add_argument("--epoch", type=int, default=None, help="透传给 Step9 的 --epoch，用于分轮归档")
    ap.add_argument("--evo-alpha", type=float, default=None, help="透传给 Step9 的 --alpha")
    ap.add_argument("--ku-min-decision", choices=["reject","revise","weak-accept","accept"], default=None)
    ap.add_argument("--ku-min-n", type=int, default=None)
    ap.add_argument("--ku-min-sign-consistency", type=float, default=None)
    ap.add_argument("--ku-min-stability", type=float, default=None)
    ap.add_argument("--ku-tag-proxy", action="store_true")



    args = ap.parse_args()

    # 输出根目录覆写（支持多目标隔离）
    if args.output_root:
        os.environ["OUTPUT_ROOT"] = str(pathlib.Path(args.output_root).resolve())
    global OUT
    OUT = pathlib.Path(os.getenv("OUTPUT_ROOT", ROOT / "outputs")).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    skip_symlink = args.skip_symlink or os.getenv("SKIP_OUTPUTS_SYMLINK") == "1"
    if not skip_symlink:
        ensure_outputs_symlink(OUT)

    if args.fresh_run:
        local_fresh = args.local_fresh_run or os.getenv("LOCAL_FRESH_RUN") == "1"
        reset_workspace_for_fresh_run(local_only=local_fresh)

    # ---- [新增] 全局计时初始化（不改变原流程） ----
    _timings = []
    _run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    _total_t0 = time.perf_counter()
    _total_start = _now_iso()

    # ---- 步骤范围校验（放宽到 1..9）----
    if args.from_step < 1 or args.to_step > 9 or args.from_step > args.to_step:
        raise SystemExit("步骤范围必须在 1..9 且 from<=to")

    # ---- 允许用 CLI 覆盖环境变量（子进程会继承）----
    if args.api_key:
        os.environ["API_KEY"] = args.api_key
    if args.base_url:
        os.environ["BASE_URL"] = args.base_url

    # ---- 数据源设置注入到环境变量 ----
    if args.data_mode:
        os.environ["DATA_MODE"] = args.data_mode
    if args.wide_csv:
        os.environ["WIDE_CSV"] = str(pathlib.Path(args.wide_csv).resolve())
        os.environ["DATA_WIDE"] = os.getenv("WIDE_CSV")  # 供 step3_make_scripts 使用
    # 传递当前目标变量，供 step2/step9/评分策略等使用
    if args.target_y and str(args.target_y).lower() != "auto":
        os.environ["TARGET_Y"] = args.target_y
    os.environ["AUTO_COMPLEMENT"] = "1" if args.auto_complement else "0"

    # 将 epoch 也写入环境（可供下游需要者参考）
    if args.epoch is not None:
        os.environ["RUN_EPOCH"] = str(args.epoch)
        # Step1 快照命名使用 EPOCH 环境变量，保持同步
        os.environ["EPOCH"] = str(args.epoch)

    # 宽表基本校验
    if os.getenv("DATA_MODE") == "wide" and not os.getenv("WIDE_CSV"):
        raise SystemExit("--data-mode=wide 需要同时提供 --wide-csv <路径>")

    # 友好打印当前数据源设置
    print(f"[DATA] mode={os.getenv('DATA_MODE','multi')}, wide_csv={os.getenv('WIDE_CSV','')}, epoch={os.getenv('RUN_EPOCH','-')}")

    # 若跳过 Step1，可选同步最新快照到根目录，避免复用陈旧的假说
    if args.from_step > 1 and args.sync_latest_hypotheses:
        sync_latest_hypotheses_to_root()

    # ---------- Step1 ----------
    if args.from_step <= 1 <= args.to_step:
        print("\n========= Step1 =========")
        step1_script = "step1_make_hypotheses.py" if args.step1_backend == "legacy" else "step1_orchestrated.py"
        cmd = [step1_script, "--n", str(args.n_hypotheses),
               "--target-y", args.target_y]
        if args.step1_backend != "legacy":
            cmd += ["--backend", args.step1_backend]
        if args.append_hypotheses:
            cmd.append("--append")
        if args.auto_complement:
            cmd.append("--auto-complement")
        # 透传给 step1 的新增可选参数（不传则使用 step1 默认值）
        if args.theme:
            cmd += ["--theme", args.theme]
        if args.step1_model:
            cmd += ["--model", args.step1_model]
        if args.step1_temperature is not None:
            cmd += ["--temperature", str(args.step1_temperature)]
        with _Stopwatch("Step1", _timings):
            run_py(cmd)

        # Step1 可能自动选择目标变量，此处同步回环境，确保后续步骤使用真实 target_y
        update_target_env_from_outputs()

    # Step1 后：若是宽表模式且生成了增强表，则把后续步骤的 WIDE_CSV 切到增强表
    with _Stopwatch("SwitchToEnhanced(in-env)", _timings):
        maybe_switch_to_enhanced_in_env()

    # ---------- Step2 / Step3 ----------
    for s in [2, 3]:
        if args.from_step <= s <= args.to_step:
            print(f"\n========= Step{s} =========")
            with _Stopwatch(f"Step{s}", _timings):
                run_py(STEP_SCRIPTS[s])

    # ---------- Step5（冻结 + 评估）----------
    if args.from_step <= 5 <= args.to_step:
        print("\n========= Step5 =========")
        with _Stopwatch("Step5", _timings):
            ensure_policy_frozen(auto_yes=args.auto_yes)

    # # ---------- Step6 ----------
    # if args.from_step <= 6 <= args.to_step:
    #     print("\n========= Step6 =========")
    #     with _Stopwatch("Step6", _timings):
    #         run_py(STEP_SCRIPTS[6])

    # ---------- Step7 ----------
    if args.from_step <= 7 <= args.to_step:
        print("\n========= Step7 =========")
        with _Stopwatch("Step7", _timings):
            cmd = STEP_SCRIPTS[7][:]
            cmd += ["--topN", str(args.topN), "--min-decision", args.min_decision]
            run_py(cmd)
            print_topN_from_evals(args.topN, args.min_decision)

    
    # ---------- Step8（归档&台账） ----------
    if args.from_step <= 8 <= args.to_step:
        print("\n========= Step8 =========")
        with _Stopwatch("Step8", _timings):
            step8_path = ROOT / "step8_log_and_summarize.py"
            if not step8_path.exists():
                raise SystemExit(f"找不到脚本：{step8_path}")
            # 显式捕获输出并检查返回码
            res = subprocess.run(
                [sys.executable, str(step8_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            print(res.stdout)
            if res.returncode != 0:
                print(res.stderr.strip())
                raise SystemExit(f"[ERROR] step8 运行失败，返回码={res.returncode}")
            print("[OK] 已归档 round_* 并更新 ledger/evolution（step8）")

    # ---------- Step9（知识库/演化指导） ----------
    if args.from_step <= 9 <= args.to_step and args.with_evolution:
        print("\n========= Step9 =========")
        with _Stopwatch("Step9", _timings):
            try:
                step9_path = ROOT / "step9_make_evolution_guidance.py"
                if not step9_path.exists():
                    raise SystemExit(f"找不到脚本：{step9_path}")

                cmd = [sys.executable, str(step9_path)]

                # 仅传 step9 真正支持的参数
                if args.epoch is not None:
                    cmd += ["--epoch", str(args.epoch)]
                if args.evo_alpha is not None:
                    cmd += ["--alpha", str(args.evo_alpha)]

                # 把 ku_* 门槛和 proxy 标记透传给 step9
                if getattr(args, "ku_min_decision", None):
                    cmd += ["--ku-min-decision", args.ku_min_decision]
                if getattr(args, "ku_min_n", None) is not None:
                    cmd += ["--ku-min-n", str(args.ku_min_n)]
                if getattr(args, "ku_min_sign_consistency", None) is not None:
                    cmd += ["--ku-min-sign-consistency", str(args.ku_min_sign_consistency)]
                if getattr(args, "ku_min_stability", None) is not None:
                    cmd += ["--ku-min-stability", str(args.ku_min_stability)]
                if getattr(args, "ku_tag_proxy", False):
                    cmd += ["--ku-tag-proxy"]

                # 显式捕获输出并检查返回码
                res = subprocess.run(cmd, check=False, capture_output=True, text=True)
                print(res.stdout)
                if res.returncode != 0:
                    print(res.stderr.strip())
                    raise SystemExit(f"[ERROR] step9 运行失败，返回码={res.returncode}")

                print("[OK] 已生成知识库（step9）")
            except Exception as e:
                print(f"[WARN] 生成知识库失败：{e}")
                raise


    print(f"[ALL DONE] 全流程完成。产物见 {OUT}/（如启用则已归档到 round_*，并更新 ledger/evolution）")

    # ---- [新增] 写入计时产物（不会影响原有产出） ----
    _total_elapsed = time.perf_counter() - _total_t0
    print(f"[TIMER] TOTAL: {_fmt_secs(_total_elapsed)}")

    _payload = {
        "run_id": _run_id,
        "start": _total_start,
        "end": _now_iso(),
        "total_seconds": round(_total_elapsed, 3),
        "steps": _timings,
    }
    OUT.mkdir(exist_ok=True)
    (_Path(OUT) / f"timings_{_run_id}.json").write_text(json.dumps(_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (_Path(OUT) / "timings_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(_payload, ensure_ascii=False) + "\n")

    # ---- [新增] 将本轮假说保存为 seeds，供下一轮 Step1 参考 ----
    try:
        root_hypos = ROOT / "hypotheses.json"
        if root_hypos.exists():
            shutil.copy2(root_hypos, OUT / "hypotheses_seed.json")
            print("[SEED] 已写 outputs/hypotheses_seed.json（供下一轮 Step1 参考演化）")
    except Exception as e:
        print(f"[WARN] 写入 hypotheses_seed 失败：{e}")


if __name__ == "__main__":
    main()
