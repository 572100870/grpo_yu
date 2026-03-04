#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_10x10_evolution.py - 方案B：首轮按 y 分组，后续各自迭代

策略：
1) 选取最多 10 个可用 y，每个 y 拿一个独立输出根 outputs_by_y/<y>
2) 第1轮：对每个 y 跑 run_all（Step1..9），各自 fresh
3) 后续轮次：逐 y 迭代（不互相覆盖），持续更新各自 KB/评分/round_*
"""

import os
import subprocess
import sys
import json
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from pathlib import Path
from pandas.api.types import is_numeric_dtype
from alias_utils import canon_var


def get_available_target_y_vars(csv_path: Path) -> list:
    """从数据文件中获取所有可用的目标变量候选（数值型、非分类、非坐标列）"""
    if not csv_path.exists():
        print(f"[WARN] 数据文件不存在: {csv_path}")
        return []
    try:
        df = pd.read_csv(csv_path, nrows=100)
        exclude_patterns = [
            "year", "latitude", "longitude", "grid_id", "row", "col",
            "id", "index", "name", "type", "category"
        ]
        categorical_vars = set()
        for col in df.columns:
            if not is_numeric_dtype(df[col]):
                categorical_vars.add(col)
            elif df[col].nunique() < 10 and df[col].nunique() < len(df) * 0.1:
                categorical_vars.add(col)

        candidates = []
        for col in df.columns:
            col_lower = col.lower()
            if col in categorical_vars:
                continue
            if any(pattern in col_lower for pattern in exclude_patterns):
                continue
            if is_numeric_dtype(df[col]):
                candidates.append(col)
        return sorted(candidates)
    except Exception as e:
        print(f"[ERROR] 读取数据文件失败: {e}")
        return []

def _int_env(key: str, default: int) -> int:
    """安全读取环境变量中的整数配置。"""
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except Exception:
        return default

def _float_env(key: str, default: float) -> float:
    """安全读取环境变量中的浮点配置。"""
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return float(val)
    except Exception:
        return default


# ============ 自适应 y 机制的可配置阈值（可通过环境变量覆盖） ============
ADAPTIVE_ENABLED = os.getenv("Y_ADAPTIVE_STOP", "1") != "0"
SUCCESS_WINDOW = _int_env("Y_SUCCESS_WINDOW", 3)           # 近 N 轮窗口
SUCCESS_ACCEPT_RATE = _float_env("Y_SUCCESS_ACCEPT_RATE", 0.5)  # 允许 weak-accept
SUCCESS_MIN_SCORE = _float_env("Y_SUCCESS_MIN_SCORE", 60.0)
SUCCESS_MIN_KUS = _int_env("Y_SUCCESS_MIN_KUS", 1)
MIN_EPOCHS_BEFORE_CHECK = _int_env("Y_MIN_EPOCHS_BEFORE_CHECK", 2)

ZERO_PATIENCE = _int_env("Y_ZERO_PATIENCE", 2)             # 近 N 轮失败容忍度
ZERO_MAX_SCORE = _float_env("Y_ZERO_MAX_SCORE", 12.0)

STATUS_PATH = None  # 会在 main() 中根据 outputs_root_base 赋值


def _load_status(path: Path) -> dict:
    """
    读写 y 状态跟踪文件，结构：
    {
      "ys": { y: {status, epochs_run, success_streak, zero_streak, last_epoch, last_accept_rate, last_max_score, last_kb_accept, last_has_eval}},
      "abandoned": [...],
      "converged": [...]
    }
    """
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        obj = {}
    ys = obj.get("ys") or {}
    abandoned = list(dict.fromkeys(obj.get("abandoned") or []))
    converged = list(dict.fromkeys(obj.get("converged") or []))
    obj = {
        "ys": ys,
        "abandoned": abandoned,
        "converged": converged,
    }
    return obj


def _save_status(path: Path, status: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def _summarize_eval(out_root: Path) -> dict:
    """
    从 eval_index.json 汇总本轮的决策与分数。
    """
    eval_path = out_root / "eval_index.json"
    if not eval_path.exists():
        return {
            "has_eval": False,
            "accept_hits": 0,
            "accept_rate": 0.0,
            "max_score": 0.0,
            "avg_score": 0.0,
            "decisions": {},
        }
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "has_eval": False,
            "accept_hits": 0,
            "accept_rate": 0.0,
            "max_score": 0.0,
            "avg_score": 0.0,
            "decisions": {},
        }

    decisions = {}
    scores = []
    accept_hits = 0
    for pid, ev in data.items():
        dec = (ev.get("decision") or "reject").lower()
        sc = ev.get("overall_score_0_100")
        try:
            sc = float(sc)
        except Exception:
            sc = 0.0
        decisions[pid] = dec
        scores.append(sc)
        if dec in ("accept", "weak-accept"):
            accept_hits += 1

    total = max(len(decisions), 1)
    accept_rate = accept_hits / total
    max_score = max(scores) if scores else 0.0
    avg_score = sum(scores) / total if scores else 0.0
    return {
        "has_eval": True,
        "accept_hits": accept_hits,
        "accept_rate": accept_rate,
        "max_score": max_score,
        "avg_score": avg_score,
        "decisions": decisions,
    }


def _count_kb_accept(out_root: Path, target_y: str) -> int:
    kb_path = out_root / "knowledge_base.json"
    if not kb_path.exists():
        return 0
    try:
        kb = json.loads(kb_path.read_text(encoding="utf-8"))
    except Exception:
        return 0
    kus = kb.get("knowledge_units") or []
    cnt = 0
    for ku in kus:
        y = (ku.get("y") or "").strip()
        if y and y != target_y:
            continue
        dec = (ku.get("status") or "").lower()
        if not dec:
            dec = (ku.get("evidence") or {}).get("decision", "").lower()
        if dec in ("accept", "weak-accept"):
            cnt += 1
    return cnt


def _summarize_y(out_root: Path, target_y: str) -> dict:
    eval_info = _summarize_eval(out_root)
    kb_accept = _count_kb_accept(out_root, target_y)
    return {
        **eval_info,
        "kb_accept": kb_accept,
    }


def _update_entry(entry: dict, summary: dict, epoch: int) -> tuple[dict, str | None]:
    """
    更新单个 y 的状态，返回 (entry, status_change)
    status_change 为 "converged"/"abandoned"/None
    """
    entry.setdefault("status", "active")
    entry.setdefault("epochs_run", 0)
    entry.setdefault("success_streak", 0)
    entry.setdefault("zero_streak", 0)
    ra = entry.get("recent_accept_hits")
    rm = entry.get("recent_max_scores")
    if not isinstance(ra, list):
        ra = []
    if not isinstance(rm, list):
        rm = []
    entry["recent_accept_hits"] = ra
    entry["recent_max_scores"] = rm

    entry["epochs_run"] += 1
    entry["last_epoch"] = epoch
    entry["last_accept_rate"] = summary.get("accept_rate", 0.0)
    entry["last_max_score"] = summary.get("max_score", 0.0)
    entry["last_kb_accept"] = summary.get("kb_accept", 0)
    entry["last_has_eval"] = summary.get("has_eval", False)

    # 维护近窗口历史（非连续，也不会因单次失败清零）
    window_size = max(SUCCESS_WINDOW, ZERO_PATIENCE)
    ra = entry["recent_accept_hits"]
    rm = entry["recent_max_scores"]
    ra.append(summary.get("accept_hits", 0))
    rm.append(summary.get("max_score", 0.0))
    if len(ra) > window_size:
        ra.pop(0)
    if len(rm) > window_size:
        rm.pop(0)

    window_accept_hits = sum(ra)
    window_max_score = max(rm) if rm else 0.0

    # 成功/失败判定基于窗口统计
    success_hit = (
        summary.get("has_eval")
        and window_accept_hits > 0
        and window_max_score >= SUCCESS_MIN_SCORE
        and summary.get("accept_rate", 0.0) >= SUCCESS_ACCEPT_RATE
    )
    zero_hit = (
        len(rm) >= ZERO_PATIENCE
        and window_accept_hits == 0
        and window_max_score < ZERO_MAX_SCORE
    )

    entry["success_streak"] = entry.get("success_streak", 0) + 1 if success_hit else 0
    entry["zero_streak"] = entry.get("zero_streak", 0) + 1 if zero_hit else 0

    status_change = None
    if ADAPTIVE_ENABLED and entry["status"] == "active" and epoch >= MIN_EPOCHS_BEFORE_CHECK:
        if (
            entry["success_streak"] >= SUCCESS_WINDOW
            and entry.get("last_kb_accept", 0) >= SUCCESS_MIN_KUS
        ):
            entry["status"] = "converged"
            status_change = "converged"
        elif entry["zero_streak"] >= ZERO_PATIENCE:
            entry["status"] = "abandoned"
            status_change = "abandoned"

    return entry, status_change

def _run_one_y(y: str, epoch: int, root: Path, outputs_root_base: Path,
               wide_csv: Path, n_hypotheses_per_y: int, base_env: dict) -> dict:
    """
    在单独的子进程中跑完一个 y 的本轮迭代，返回状态与日志路径。
    """
    t0 = time.perf_counter()
    out_root = outputs_root_base / y
    out_root.mkdir(parents=True, exist_ok=True)

    base_args = [
        "--from", "1",
        "--to", "9",
        "--n", str(n_hypotheses_per_y),
        "--data-mode", "wide",
        "--wide-csv", str(wide_csv),
        "--target-y", y,
        "--auto-complement",
        "--with-evolution",
        "--auto-yes",
        "--topN", "5",
        "--min-decision", "weak-accept",
        "--epoch", str(epoch),
        "--output-root", str(out_root),
        "--skip-symlink",
    ]
    env = base_env.copy()
    env["SKIP_OUTPUTS_SYMLINK"] = "1"
    env["OUTPUT_ROOT"] = str(out_root)

    if epoch == 1:
        base_args += ["--fresh-run", "--local-fresh-run"]
        env["LOCAL_FRESH_RUN"] = "1"
        print(f"📋 第1轮: y={y} 清空 {out_root} 并生成初始假说")
        # 添加随机延迟，避免10个y变量同时调用API导致限流
        delay = random.uniform(0, 2.0)  # 0-2秒随机延迟
        time.sleep(delay)
    else:
        env.pop("LOCAL_FRESH_RUN", None)
        print(f"📋 轮次 {epoch}: y={y} 基于自身知识库迭代")

    cmd = [sys.executable, str(root / "run_all.py")] + base_args
    result = subprocess.run(cmd, cwd=root, env=env, check=False, capture_output=True, text=True)
    
    # 确保日志目录存在（防止fresh-run清空目录后的竞态条件）
    log_path = out_root / "logs" / f"epoch_{epoch}.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    except (OSError, IOError) as e:
        # 如果写入失败，尝试再次创建目录并重试
        time.sleep(0.1)  # 短暂延迟避免竞态
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            log_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        except Exception as e2:
            # 如果仍然失败，至少打印错误信息
            print(f"[WARN] 无法写入日志文件 {log_path}: {e2}", file=sys.stderr)
            print(f"[WARN] stdout: {result.stdout[:500]}...", file=sys.stderr)
            print(f"[WARN] stderr: {result.stderr[:500]}...", file=sys.stderr)

    kb_units = None
    kb_accept = None
    kb_path = out_root / "knowledge_base.json"
    if result.returncode == 0 and kb_path.exists():
        try:
            kb = json.loads(kb_path.read_text(encoding="utf-8"))
            units = kb.get("knowledge_units", [])
            kb_units = len(units)
            kb_accept = sum(1 for u in units if u.get("evidence", {}).get("decision") == "accept")
        except Exception:
            pass

    return {
        "y": y,
        "returncode": result.returncode,
        "log": log_path,
        "kb_units": kb_units,
        "kb_accept": kb_accept,
        "elapsed": time.perf_counter() - t0,
    }


def main():
    root = Path(__file__).resolve().parent

    # 配置
    epochs = 10                # 总轮次
    n_targets = 10             # 同时追踪的 y 数量上限
    n_hypotheses_per_y = 1     # 每个 y 每轮生成的假说数量
    wide_csv = root / "yu_data/黄河地区_10km_2022-2024_子区域数据.csv"
    outputs_root_base = root / "outputs_by_y"

    # 枚举 y
    available_y_vars = get_available_target_y_vars(wide_csv)
    if not available_y_vars:
        print("[ERROR] 无法获取可用的 y 变量候选，退出")
        return

    # 先按列名别名做规范化，确保 target_y 与下游的列/KB 名称一致
    canonical_targets = []
    raw_to_canon = {}
    for y in available_y_vars:
        cy = canon_var(y) or y
        raw_to_canon[y] = cy
        if cy not in canonical_targets:
            canonical_targets.append(cy)
    all_candidates = canonical_targets[:]  # 全量候选池（用于补位）

    # y 状态文件路径
    global STATUS_PATH
    STATUS_PATH = outputs_root_base / "y_status.json"
    status_obj = _load_status(STATUS_PATH)

    # 初始 active 列表：优先保留历史 active，其次从候选池补齐
    active_targets = []
    for y in all_candidates:
        if y in status_obj.get("abandoned", []) or y in status_obj.get("converged", []):
            continue
        entry = status_obj["ys"].setdefault(y, {
            "status": "active",
            "epochs_run": 0,
            "success_streak": 0,
            "zero_streak": 0,
        })
        if entry.get("status", "active") == "active":
            active_targets.append(y)
        if len(active_targets) >= n_targets:
            break

    # 如果还不足，继续从候选池随机补足
    if len(active_targets) < n_targets:
        remaining_pool = [y for y in all_candidates if y not in active_targets
                          and y not in status_obj.get("abandoned", [])
                          and y not in status_obj.get("converged", [])]
        random.shuffle(remaining_pool)
        for y in remaining_pool:
            status_obj["ys"].setdefault(y, {
                "status": "active",
                "epochs_run": 0,
                "success_streak": 0,
                "zero_streak": 0,
            })
            active_targets.append(y)
            if len(active_targets) >= n_targets:
                break

    targets = active_targets
    # 默认并发数：如果y变量数>5，限制为5，避免API限流
    print("=" * 80)
    print("🎯 假说演化模式启动（按 y 分组独立迭代）")
    print("=" * 80)
    print(f"迭代轮数: {epochs}")
    print(f"每个 y 每轮假说数: {n_hypotheses_per_y}")
    print(f"选取 y 变量（当前 active）: {targets}")
    default_workers = min(5, len(targets)) if len(targets) > 5 else len(targets)
    workers = max(1, min(len(targets), _int_env("Y_PARALLEL_WORKERS", default_workers)))
    parallel = workers > 1
    print(f"并发度(初始): {workers}（环境变量 Y_PARALLEL_WORKERS 可覆盖）")
    if raw_to_canon:
        print(f"列名规范化映射: {raw_to_canon}")
    print(f"输出根: {outputs_root_base}/<y>")
    if ADAPTIVE_ENABLED:
        print(f"[ADAPTIVE] 收敛/放弃启用：window={max(SUCCESS_WINDOW, ZERO_PATIENCE)}, "
              f"accept_rate>={SUCCESS_ACCEPT_RATE}, score>={SUCCESS_MIN_SCORE}, "
              f"kb_accept>={SUCCESS_MIN_KUS}, zero_patience={ZERO_PATIENCE}, zero_max_score<{ZERO_MAX_SCORE}")
    else:
        print("[ADAPTIVE] 已禁用（Y_ADAPTIVE_STOP=0）")
    print("=" * 80)
    print()

    base_env = os.environ.copy()

    if not targets:
        print("[ERROR] 无可用的 active y，退出。")
        return

    epoch_target_y_map = {}

    for i in range(1, epochs + 1):
        if not targets:
            print(f"[STOP] 第 {i} 轮开始前，active y 为空，提前结束。")
            break

        # 按当前 active 记录本轮目标
        epoch_target_y_map[i] = list(targets)

        # 每轮根据当前 active 重新设置并发度
        default_workers = min(5, len(targets)) if len(targets) > 5 else len(targets)
        workers = max(1, min(len(targets), _int_env("Y_PARALLEL_WORKERS", default_workers)))
        parallel = workers > 1

        print(f"\n{'='*80}")
        print(f"🔄 EPOCH {i}/{epochs} - 按 y 分组迭代")
        print(f"{'='*80}\n")
        print(f"[ACTIVE] {targets} | workers={workers}")

        results = []
        if parallel:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(_run_one_y, y, i, root, outputs_root_base, wide_csv, n_hypotheses_per_y, base_env): y for y in targets}
                for fut in as_completed(fut_map):
                    res = fut.result()
                    results.append(res)
                    if res["returncode"] == 0:
                        kb_info = ""
                        if res["kb_units"] is not None:
                            kb_info = f" | KB: {res['kb_units']} 条, accept={res['kb_accept']}"
                        print(f"✅ y={res['y']} 完成 ({res['elapsed']:.1f}s){kb_info} 日志: {res['log']}")
                    else:
                        print(f"⚠️  y={res['y']} 失败 rc={res['returncode']} 日志: {res['log']}")
        else:
            for y in targets:
                res = _run_one_y(y, i, root, outputs_root_base, wide_csv, n_hypotheses_per_y, base_env)
                results.append(res)
                if res["returncode"] == 0:
                    kb_info = ""
                    if res["kb_units"] is not None:
                        kb_info = f" | KB: {res['kb_units']} 条, accept={res['kb_accept']}"
                    print(f"✅ y={res['y']} 完成 ({res['elapsed']:.1f}s){kb_info} 日志: {res['log']}")
                else:
                        print(f"⚠️  y={res['y']} 失败 rc={res['returncode']} 日志: {res['log']}")

        ok = [r for r in results if r.get("returncode") == 0]
        bad = [r for r in results if r.get("returncode") != 0]
        print(f"🔎 EPOCH {i} 汇总：成功 {len(ok)}/{len(targets)}，失败 {len(bad)}")
        if bad:
            print("失败列表：", {r['y']: r['returncode'] for r in bad})

        # ====== 更新 y 状态 & 自适应调度 ======
        round_converged, round_abandoned = [], []
        for res in results:
            y = res["y"]
            out_root = outputs_root_base / y
            summary = _summarize_y(out_root, y)
            entry = status_obj["ys"].get(y, {})
            entry, change = _update_entry(entry, summary, i)
            status_obj["ys"][y] = entry

            if change == "converged":
                round_converged.append(y)
                status_obj["converged"] = list(dict.fromkeys(status_obj.get("converged", []) + [y]))
            if change == "abandoned":
                round_abandoned.append(y)
                status_obj["abandoned"] = list(dict.fromkeys(status_obj.get("abandoned", []) + [y]))

            print(f"[SUMMARY][{y}] eval={'Y' if summary.get('has_eval') else 'N'} "
                  f"accept_rate={summary.get('accept_rate', 0):.2f} "
                  f"max_score={summary.get('max_score', 0):.1f} "
                  f"kb_accept={summary.get('kb_accept', 0)} "
                  f"streaks(succ={entry.get('success_streak')}, zero={entry.get('zero_streak')}) "
                  f"status={entry.get('status')}")

        # 维护下轮 active 列表
        next_active = []
        for y in targets:
            if status_obj["ys"].get(y, {}).get("status") == "active":
                next_active.append(y)

        # 补位：从全量候选中选择未被放弃/收敛且未在 active 的 y
        if len(next_active) < n_targets:
            remaining_pool = [y for y in all_candidates
                              if y not in next_active
                              and status_obj["ys"].get(y, {}).get("status", "active") == "active"
                              and y not in status_obj.get("abandoned", [])
                              and y not in status_obj.get("converged", [])]
            random.shuffle(remaining_pool)
            for y in remaining_pool:
                if y not in status_obj["ys"]:
                    status_obj["ys"][y] = {
                        "status": "active",
                        "epochs_run": 0,
                        "success_streak": 0,
                        "zero_streak": 0,
                    }
                next_active.append(y)
                if len(next_active) >= n_targets:
                    break

        targets = next_active

        if round_converged or round_abandoned:
            print(f"[ADAPTIVE] 收敛: {round_converged or '-'} | 放弃: {round_abandoned or '-'}")
        if not targets:
            print("[ADAPTIVE] 无可继续的 y，提前结束迭代。")
            _save_status(STATUS_PATH, status_obj)
            break

        # 持久化状态
        _save_status(STATUS_PATH, status_obj)
        print()

    mapping_path = outputs_root_base / "epoch_target_y_mapping.json"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.write_text(json.dumps(epoch_target_y_map, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print("🎉 所有轮次完成！")
    print("=" * 80)
    print(f"结果位置: {outputs_root_base}/<y>/ (独立工作区)")
    print(f"y 变量映射: {mapping_path}")
    for epoch, y_list in sorted(epoch_target_y_map.items()):
        print(f"  Epoch {epoch}: {y_list}")


if __name__ == "__main__":
    main()
