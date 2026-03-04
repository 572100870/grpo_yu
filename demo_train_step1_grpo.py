# -*- coding: utf-8 -*-
"""
demo_train_step1_grpo.py — Step1 强化学习 GRPO Demo (v2.0 - 修复版)

将 Step1（假说生成）作为策略模型 πθ，在固定的下游环境（Step2/3/5）里
进行 GRPO 训练的最小可运行示例。

v2.0 更新 (2026-01-13):
- 添加 beta (KL 系数) 防止模式崩塌
- 添加 ref_model 防止灾难性遗忘
- 增加 num_generations 到 8，提升训练信号稳定性
- 添加 max_grad_norm 梯度裁剪
- 添加 warmup_steps
- 添加训练监控回调
- 优化 Reward 设计，添加更细粒度的惩罚

使用方法：
1. 先运行基线：
   export OUTPUT_ROOT=/tmp/grpo_step1_rl/base
   python run_all.py --from 1 --to 5 --data-mode multi --n 1 \
       --target-y soil_loss_rate --fresh-run --local-fresh-run \
       --skip-symlink --auto-yes

2. 准备 states.jsonl：
   python prepare_rl_states.py

3. 运行训练：
   conda activate trl-env
   CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py
"""

import os
import json
import shutil
import tempfile
import subprocess
import sys
import hashlib
import logging
from pathlib import Path
from typing import List, Set, Optional

import torch
from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback

# TRL 0.23+ 的导入方式
try:
    from trl import GRPOTrainer, GRPOConfig
except ImportError:
    from trl import GRPOTrainer
    from trl.trainer.grpo_config import GRPOConfig

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(Path(__file__).parent / "rl_demo.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# 配置参数
# ============================================================================

MODEL_NAME = "Qwen/Qwen2-0.5B-Instruct"  # 或本地路径
BASE_ENV = Path("/tmp/grpo_step1_rl/base")  # 基线产物目录
STATES_PATH = Path("/tmp/grpo_step1_rl/states.jsonl")  # 状态数据
OUTPUT_DIR = Path("./grpo_step1_demo_output")  # 训练输出目录
ROOT = Path(__file__).resolve().parent  # 项目根目录

# ============================================================================
# GRPO 训练超参数 (v2.0 - 根据最新最佳实践调整)
# ============================================================================

GRPO_CONFIG = {
    # 核心 GRPO 参数
    "num_generations": 8,        # 每个 prompt 生成的候选数 (原 2 → 8)
    "beta": 0.04,                # KL 散度系数，防止模式崩塌 (新增)

    # 批次设置
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,  # 原 2 → 4
    "generation_batch_size": 4,

    # 生成参数
    "temperature": 0.8,          # 略微提高探索性 (原 0.7 → 0.8)
    "max_new_tokens": 1024,

    # 训练参数
    "learning_rate": 1e-6,       # 略微降低，更稳定 (原 5e-6 → 1e-6)
    "max_steps": 500,            # 正式训练步数 (原 5 → 500)
    "logging_steps": 10,

    # 稳定性参数 (新增)
    "max_grad_norm": 1.0,        # 梯度裁剪
    "warmup_steps": 50,          # warmup
    "warmup_ratio": 0.1,

    # 保存设置
    "save_steps": 100,
    "save_total_limit": 3,
}

# 决策奖励加成
DEC_BONUS = {
    "accept": 0.20,
    "weak-accept": 0.10,
    "revise": 0.0,
    "reject": -0.05,
}

# ============================================================================
# Reward Shaping 配置 (v2.0 - 更细粒度的惩罚分层)
# ============================================================================

REWARD_CONFIG = {
    # 门禁失败惩罚 (分层设计，让模型能从"接近正确"的尝试中学习)
    "gate_penalties": {
        "empty_output": -1.0,           # 完全没有输出
        "no_json_structure": -0.95,     # 没有 JSON 结构
        "json_parse_failed": -0.8,      # 有 JSON 结构但解析失败
        "wrong_array_length": -0.7,     # JSON 解析成功但数组长度错误
        "missing_required_field": -0.6, # 缺少必需字段 (variables.y 等)
        "invalid_variable": -0.5,       # 变量不在可用列表中 (结构正确)
        "invalid_sign": -0.55,          # expected_sign 格式错误
        "constraint_violation": -0.6,   # 违反复杂度/时空约束
    },

    # 环境评测失败
    "env_failure": -1.0,

    # 子分数 shaping 权重
    "direction_weight": 0.05,
    "stability_weight": 0.05,
}

# ============================================================================
# 变量别名和验证
# ============================================================================

ALIASES = {
    "NDVI": "NDVI_mean",
    "land_use": "landuse",
    "total_rainfall": "annual_total_precip",
    "extreme_rain_days": "extreme_rain_days_p95",
    "precip": "annual_total_precip",
    "precipitation": "annual_total_precip",
    "temp": "temperature",
}

# 默认可用变量集合（从 fake_data 流水线）
DEFAULT_AVAILABLE_VARS = {
    "soil_loss_rate", "slope", "elevation", "soil_organic_carbon", "pH",
    "NDVI_mean", "landuse", "cropland_ratio",
    "rainfall_intensity", "annual_total_precip", "extreme_rain_days_p95", "drought_index",
    "year", "latitude", "longitude",
}

# 时空变量（用于约束校验）
SPATIOTEMP_VARS = {"year", "latitude", "longitude"}

# 简单缓存：action_hash -> reward（避免重复评测相同假说）
_reward_cache: dict = {}


def canon_var(v: str) -> str:
    """变量名归一化"""
    return ALIASES.get(v.strip(), v.strip())


def parse_available_vars_from_prompt(prompt: str) -> Set[str]:
    """从 prompt 文本中解析可用变量列表"""
    import re
    # 查找 "可用变量：xxx, yyy, zzz" 模式
    match = re.search(r'可用变量[：:]\s*([^\n]+)', prompt)
    if match:
        vars_str = match.group(1)
        return {v.strip() for v in vars_str.split(',') if v.strip()}
    return set()


# ============================================================================
# JSON 修复和提取逻辑
# ============================================================================

def extract_and_repair_json(text: str) -> str:
    """
    从模型输出中提取并修复 JSON 数组。

    处理常见问题：
    1. 前后有多余文本
    2. 代码围栏 ```json ... ```
    3. 智能引号
    4. 尾部逗号
    5. 缺少外层方括号
    6. 多个 JSON 对象连续输出
    """
    import re

    if not text or not text.strip():
        return ""

    text = text.strip()

    # 1. 去掉代码围栏
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    text = text.strip()

    # 2. 智能引号 -> 普通引号
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")

    # 3. 中文标点 -> 英文
    text = text.replace('，', ',').replace('：', ':')

    # 4. 尝试找到 JSON 数组的边界
    # 查找第一个 '[' 和最后一个 ']'
    start = text.find('[')
    end = text.rfind(']')

    if start != -1 and end != -1 and end > start:
        text = text[start:end+1]
    elif text.startswith('{'):
        # 如果是单个对象，包装成数组
        # 找第一个完整的对象（匹配括号）
        first_obj = extract_first_json_object(text)
        if first_obj:
            text = '[' + first_obj + ']'
        else:
            end = text.rfind('}')
            if end != -1:
                text = '[' + text[:end+1] + ']'

    # 5. 移除尾部逗号 (,] 或 ,})
    text = re.sub(r',\s*([}\]])', r'\1', text)

    # 6. Python 布尔/None -> JSON
    text = re.sub(r'\bTrue\b', 'true', text)
    text = re.sub(r'\bFalse\b', 'false', text)
    text = re.sub(r'\bNone\b', 'null', text)

    # 7. 修复 }{ -> }, {
    text = re.sub(r'\}\s*\{', '}, {', text)

    return text


def extract_first_json_object(text: str) -> str:
    """
    提取文本中第一个完整的 JSON 对象。
    使用括号匹配而非正则表达式。
    """
    if not text.startswith('{'):
        return ""

    depth = 0
    in_string = False
    escape = False

    for i, c in enumerate(text):
        if escape:
            escape = False
            continue
        if c == '\\':
            escape = True
            continue
        if c == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return text[:i+1]

    return ""


def try_parse_action(text: str) -> tuple:
    """
    尝试解析 action，返回 (parsed_json_str, error_msg)。
    如果成功，返回修复后的 JSON 字符串；否则返回 None 和错误信息。
    """
    if not text or not text.strip():
        return None, "empty text"

    # 先尝试直接解析
    try:
        arr = json.loads(text)
        if isinstance(arr, list) and len(arr) == 1:
            return text, None
    except json.JSONDecodeError:
        pass

    # 尝试修复
    repaired = extract_and_repair_json(text)
    if not repaired:
        return None, "could not extract JSON"

    try:
        arr = json.loads(repaired)
        if isinstance(arr, list):
            if len(arr) == 1:
                return repaired, None
            elif len(arr) > 1:
                # 只取第一个
                return json.dumps([arr[0]], ensure_ascii=False), None
            else:
                return None, "empty array after repair"
        elif isinstance(arr, dict):
            # 单个对象，包装成数组
            return json.dumps([arr], ensure_ascii=False), None
        else:
            return None, f"unexpected type: {type(arr)}"
    except json.JSONDecodeError as e:
        return None, f"JSON parse error after repair: {e}"


# ============================================================================
# 门禁检查（Action 合法性验证）
# ============================================================================

def validate_hypothesis(
    hyp: dict,
    available_vars: Set[str],
    require_spatiotemp: bool = True,
    require_interaction: bool = False,
    max_x: int = 8,
    max_inter: int = 5,
) -> tuple:
    """
    验证单条假说是否合法：
    1) 必须是 dict
    2) 必须有 variables.y, variables.x, expected_sign
    3) 变量必须在 available_vars 中
    4) expected_sign 的键必须是变量或 a:b 形式交互项
    5) 复杂度约束：x 数量、交互项数量
    6) 时空约束：至少包含一个时空变量（可选）
    7) 交互约束：至少包含一个交互项（可选）

    返回: (is_valid, error_message)
    """
    if not isinstance(hyp, dict):
        return False, "hypothesis must be a dict"

    variables = hyp.get("variables", {})
    if not isinstance(variables, dict):
        return False, "variables must be a dict"

    y = variables.get("y")
    if not y:
        return False, "missing variables.y"

    x_list = variables.get("x", [])
    if not isinstance(x_list, list) or len(x_list) == 0:
        return False, "variables.x must be a non-empty list"

    # 复杂度约束：x 数量
    if len(x_list) > max_x:
        return False, f"too many x variables: {len(x_list)} > {max_x}"

    # 检查变量是否在可用集合中
    for x in x_list:
        cx = canon_var(x)
        if cx not in available_vars:
            return False, f"variable '{x}' not in available_vars"

    # 时空约束
    if require_spatiotemp:
        has_spatiotemp = any(canon_var(x) in SPATIOTEMP_VARS for x in x_list)
        if not has_spatiotemp:
            return False, f"must include at least one spatio-temporal variable: {SPATIOTEMP_VARS}"

    expected_sign = hyp.get("expected_sign", {})
    if not isinstance(expected_sign, dict):
        return False, "expected_sign must be a dict"

    # 统计交互项
    interaction_count = 0
    for k, v in expected_sign.items():
        if ":" in k:
            interaction_count += 1
            parts = k.split(":", 1)
            for p in parts:
                cp = canon_var(p)
                if cp not in available_vars:
                    return False, f"interaction variable '{p}' not in available_vars"
        else:
            ck = canon_var(k)
            if ck not in available_vars:
                return False, f"sign variable '{k}' not in available_vars"

        if str(v).strip() not in {"+", "-"}:
            return False, f"expected_sign['{k}'] must be '+' or '-', got '{v}'"

    # 复杂度约束：交互项数量
    if interaction_count > max_inter:
        return False, f"too many interactions: {interaction_count} > {max_inter}"

    # 交互约束
    if require_interaction and interaction_count == 0:
        return False, "must include at least one interaction term"

    return True, ""


def validate_action(
    action_json: str,
    available_vars: Set[str],
    require_spatiotemp: bool = True,
    require_interaction: bool = False,
) -> tuple:
    """
    验证 Action（完整的 JSON 数组）：
    1) JSON 可解析
    2) 必须是长度=1 的数组
    3) 内部假说合法

    返回: (is_valid, error_message)
    """
    try:
        arr = json.loads(action_json)
    except json.JSONDecodeError as e:
        return False, f"JSON parse error: {e}"

    if not isinstance(arr, list):
        return False, "action must be a JSON array"

    if len(arr) != 1:
        return False, f"action must have exactly 1 hypothesis, got {len(arr)}"

    is_valid, err = validate_hypothesis(
        arr[0], available_vars,
        require_spatiotemp=require_spatiotemp,
        require_interaction=require_interaction,
    )
    if not is_valid:
        return False, err

    return True, ""


# ============================================================================
# 环境评测函数
# ============================================================================

def _compute_action_hash(action_json: str, target_y: str) -> str:
    """计算 action 的哈希值用于缓存"""
    content = f"{action_json}|{target_y}"
    return hashlib.md5(content.encode()).hexdigest()[:16]


def run_environment(
    hyp_json_str: str,
    target_y: str = "soil_loss_rate",
    data_mode: str = "multi",
    base_env: Optional[Path] = None,
    run_all_path: Optional[Path] = None,
    use_cache: bool = True,
    timeout: int = 180,
) -> float:
    """
    运行环境评测（Step2 -> Step5），返回 reward。

    Args:
        hyp_json_str: 假说 JSON 字符串（数组形式）
        target_y: 目标变量
        data_mode: 数据模式
        base_env: 基线环境目录
        run_all_path: run_all.py 路径
        use_cache: 是否使用缓存
        timeout: 超时时间（秒）

    Returns:
        reward 值，失败返回 -1.0
    """
    if base_env is None:
        base_env = BASE_ENV
    if run_all_path is None:
        run_all_path = ROOT / "run_all.py"

    # 检查缓存
    if use_cache:
        cache_key = _compute_action_hash(hyp_json_str, target_y)
        if cache_key in _reward_cache:
            logger.info(f"[CACHE HIT] {cache_key}")
            return _reward_cache[cache_key]

    # 创建隔离目录
    tmp_dir = Path(tempfile.mkdtemp(prefix="step1_rl_"))

    try:
        # 复制基线产物（知识库、评分规则等）
        if base_env.exists():
            for item in ["knowledge_base.json", "scoring_policy.json", "data_requirements.json"]:
                src = base_env / item
                if src.exists():
                    shutil.copy2(src, tmp_dir / item)

        # 复制 alias_utils.py 到临时目录（解决 runner 脚本的导入问题）
        alias_utils_src = ROOT / "alias_utils.py"
        if alias_utils_src.exists():
            shutil.copy2(alias_utils_src, tmp_dir / "alias_utils.py")

        # 写入假说
        try:
            arr = json.loads(hyp_json_str)
        except Exception:
            return -1.0

        (tmp_dir / "hypotheses.json").write_text(
            json.dumps(arr, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # 设置环境变量
        env = os.environ.copy()
        env.update({
            "OUTPUT_ROOT": str(tmp_dir),
            "TARGET_Y": target_y,
            "DATA_MODE": data_mode,
        })

        # 运行 Step2 -> Step5
        cmd = [
            sys.executable, str(run_all_path),
            "--from", "2", "--to", "5",
            "--skip-symlink", "--local-fresh-run", "--auto-yes",
        ]

        result = subprocess.run(
            cmd,
            check=True,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )

        # 读取评测结果
        eval_idx_path = tmp_dir / "eval_index.json"
        if not eval_idx_path.exists():
            logger.warning(f"eval_index.json not found in {tmp_dir}")
            return -1.0

        eval_idx = json.loads(eval_idx_path.read_text(encoding="utf-8"))
        if not eval_idx:
            return -1.0

        # 取第一条记录
        rec = next(iter(eval_idx.values()))

        # 计算 reward
        r = rec.get("overall_score_0_100", 0) / 100.0

        # 决策加成
        decision = rec.get("decision", "reject")
        r += DEC_BONUS.get(decision, 0.0)

        # 子分数 shaping
        subs = rec.get("subscores", {})
        r += 0.05 * subs.get("direction", 0) / 100.0
        r += 0.05 * subs.get("stability", 0) / 100.0

        reward = float(r)

        # 写入缓存
        if use_cache:
            _reward_cache[cache_key] = reward

        return reward

    except subprocess.TimeoutExpired:
        logger.error(f"Environment evaluation timed out after {timeout}s, tmp_dir={tmp_dir}")
        return -1.0
    except subprocess.CalledProcessError as e:
        logger.error(f"Environment evaluation failed: {e}, stderr={e.stderr[:500] if e.stderr else 'N/A'}")
        return -1.0
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return -1.0
    finally:
        # 清理临时目录
        shutil.rmtree(tmp_dir, ignore_errors=True)


def reward_from_env(
    completions: List[str],
    prompts: Optional[List[str]] = None,
    **kwargs
) -> List[float]:
    """
    GRPO reward 函数：对每个 completion 运行环境评测。

    v2.0 更新:
    - 使用 REWARD_CONFIG 中的细粒度惩罚
    - 更好的错误分类
    - 详细的日志记录

    Args:
        completions: 模型生成的文本列表
        prompts: 对应的 prompt 列表（可选）
        **kwargs: 其他参数（包含 prompt 元信息）

    Returns:
        reward 列表
    """
    rewards = []
    penalties = REWARD_CONFIG["gate_penalties"]

    # 尝试从 kwargs 获取元信息
    if prompts is None:
        prompts = kwargs.get("prompts", [{}] * len(completions))

    for i, completion in enumerate(completions):
        prompt_info: dict = {}
        if prompts and i < len(prompts):
            p = prompts[i]
            if isinstance(p, str):
                # 如果 prompt 是字符串，尝试解析 available_vars
                parsed_vars = parse_available_vars_from_prompt(p)
                prompt_info = {
                    "prompt": p,
                    "target_y": "soil_loss_rate",
                    "available_vars": parsed_vars if parsed_vars else None,
                }
            elif isinstance(p, dict):
                prompt_info = p

        target_y = prompt_info.get("target_y", "soil_loss_rate") if isinstance(prompt_info, dict) else "soil_loss_rate"

        # 从 state 获取 available_vars，否则使用默认值
        available_vars = set(prompt_info.get("available_vars") or []) if isinstance(prompt_info, dict) else set()
        if not available_vars:
            available_vars = DEFAULT_AVAILABLE_VARS

        # ===== 1. 检查输出是否为空 =====
        if not completion or not completion.strip():
            logger.warning(f"[GATE] Empty output for sample {i}")
            rewards.append(penalties["empty_output"])
            continue

        # ===== 2. 尝试修复 JSON =====
        repaired_json, repair_err = try_parse_action(completion)
        if repaired_json is None:
            logger.warning(f"[GATE] Could not parse/repair action: {repair_err}")

            # 细粒度惩罚：根据输出内容判断
            if '{' not in completion and '[' not in completion:
                # 完全没有 JSON 结构
                reward = penalties["no_json_structure"]
                logger.debug(f"[GATE] No JSON structure found")
            else:
                # 有 JSON 结构但解析失败
                reward = penalties["json_parse_failed"]
                logger.debug(f"[GATE] JSON structure found but parse failed")

            rewards.append(reward)
            continue

        # ===== 3. 门禁检查（使用修复后的 JSON）=====
        is_valid, err = validate_action(
            repaired_json, available_vars,
            require_spatiotemp=False,  # demo 阶段放宽
            require_interaction=False,
        )
        if not is_valid:
            logger.warning(f"[GATE] Invalid action: {err}")

            # 细粒度惩罚：根据错误类型
            if "not in available_vars" in err:
                reward = penalties["invalid_variable"]
            elif "must be '+' or '-'" in err:
                reward = penalties["invalid_sign"]
            elif "missing" in err.lower():
                reward = penalties["missing_required_field"]
            elif "must have exactly 1" in err:
                reward = penalties["wrong_array_length"]
            elif "too many" in err or "must include" in err:
                reward = penalties["constraint_violation"]
            else:
                reward = penalties["missing_required_field"]  # 默认

            rewards.append(reward)
            continue

        # ===== 4. 环境评测 =====
        reward = run_environment(
            hyp_json_str=repaired_json,
            target_y=target_y,
            data_mode="multi",
            base_env=BASE_ENV,
        )
        rewards.append(reward)
        logger.info(f"[REWARD] sample {i}: {reward:.3f}")

    return rewards


# ============================================================================
# 数据集准备
# ============================================================================

def load_states_dataset(states_path: Path) -> Dataset:
    """
    从 states.jsonl 加载状态数据集。

    GRPO 需要的数据格式：
    - prompt: 输入文本
    - 可选的其他字段用于 reward 计算
    """
    if not states_path.exists():
        raise FileNotFoundError(
            f"States file not found: {states_path}\n"
            "请先运行: python prepare_rl_states.py"
        )

    rows = []
    for line in states_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            # GRPO 需要 'prompt' 字段
            if "prompt" in row:
                rows.append(row)

    if not rows:
        raise ValueError("No valid states found in states.jsonl")

    return Dataset.from_list(rows)


# ============================================================================
# 训练监控回调 (v2.0 新增)
# ============================================================================

class GRPOMonitorCallback(TrainerCallback):
    """
    监控 GRPO 训练状态，检测潜在问题：
    - 模式崩塌（reward 方差过低）
    - 梯度异常
    - KL 散度过大
    """

    def __init__(self):
        self.reward_history = []
        self.warning_count = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        step = state.global_step

        # 记录关键指标
        reward_mean = logs.get("reward", logs.get("reward_mean", None))
        reward_std = logs.get("reward_std", None)
        kl_div = logs.get("kl", logs.get("kl_div", None))
        loss = logs.get("loss", None)

        # 构建日志消息
        msg_parts = [f"Step {step}"]
        if reward_mean is not None:
            msg_parts.append(f"reward={reward_mean:.3f}")
            self.reward_history.append(reward_mean)
        if reward_std is not None:
            msg_parts.append(f"std={reward_std:.3f}")
        if kl_div is not None:
            msg_parts.append(f"kl={kl_div:.4f}")
        if loss is not None:
            msg_parts.append(f"loss={loss:.4f}")

        logger.info("[MONITOR] " + " | ".join(msg_parts))

        # 检测模式崩塌
        if reward_std is not None and reward_std < 0.01:
            self.warning_count += 1
            logger.warning(
                f"⚠️ [MONITOR] Low reward variance ({reward_std:.4f}), "
                f"possible mode collapse! (warning #{self.warning_count})"
            )

        # 检测 KL 散度过大
        if kl_div is not None and kl_div > 0.5:
            logger.warning(
                f"⚠️ [MONITOR] High KL divergence ({kl_div:.4f}), "
                "policy may be diverging too far from reference!"
            )

        # 检测 NaN
        if loss is not None and (loss != loss or abs(loss) > 1e6):  # NaN check
            logger.error(
                f"🔴 [MONITOR] Abnormal loss detected ({loss}), "
                "training may be unstable!"
            )

    def on_train_end(self, args, state, control, **kwargs):
        logger.info("=" * 60)
        logger.info("[MONITOR] Training Summary")
        logger.info("=" * 60)
        logger.info(f"  Total steps: {state.global_step}")
        logger.info(f"  Warnings: {self.warning_count}")
        if self.reward_history:
            logger.info(f"  Final reward (last 10 avg): {sum(self.reward_history[-10:]) / min(10, len(self.reward_history)):.3f}")
            logger.info(f"  Best reward: {max(self.reward_history):.3f}")
        logger.info("=" * 60)


# ============================================================================
# 主训练逻辑
# ============================================================================

def main():
    print("=" * 60)
    print("Step1 GRPO Demo Training")
    print("=" * 60)

    # 检查基线环境
    if not BASE_ENV.exists():
        print(f"[ERROR] Base environment not found: {BASE_ENV}")
        print("请先运行基线：")
        print("  export OUTPUT_ROOT=/tmp/grpo_step1_rl/base")
        print("  python run_all.py --from 1 --to 5 --data-mode multi --n 1 \\")
        print("      --target-y soil_loss_rate --fresh-run --local-fresh-run \\")
        print("      --skip-symlink --auto-yes")
        sys.exit(1)

    # 检查状态文件
    if not STATES_PATH.exists():
        print(f"[ERROR] States file not found: {STATES_PATH}")
        print("请先运行: python prepare_rl_states.py")
        sys.exit(1)

    print(f"[CONFIG] Model: {MODEL_NAME}")
    print(f"[CONFIG] Base environment: {BASE_ENV}")
    print(f"[CONFIG] States file: {STATES_PATH}")
    print(f"[CONFIG] Output dir: {OUTPUT_DIR}")

    # 1) 加载 tokenizer
    print("\n[1/4] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2) 加载数据集
    print("\n[2/4] Loading dataset...")
    dataset = load_states_dataset(STATES_PATH)
    print(f"  Loaded {len(dataset)} samples")

    # 3) 配置 GRPO
    print("\n[3/4] Configuring GRPO trainer...")
    print("  Using v2.0 configuration with stability improvements")

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    # 打印关键配置
    print(f"  - num_generations: {GRPO_CONFIG['num_generations']}")
    print(f"  - beta (KL coef): {GRPO_CONFIG['beta']}")
    print(f"  - learning_rate: {GRPO_CONFIG['learning_rate']}")
    print(f"  - max_steps: {GRPO_CONFIG['max_steps']}")
    print(f"  - max_grad_norm: {GRPO_CONFIG['max_grad_norm']}")

    config = GRPOConfig(
        output_dir=str(OUTPUT_DIR),

        # ===== 批次设置 =====
        per_device_train_batch_size=GRPO_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=GRPO_CONFIG["gradient_accumulation_steps"],

        # ===== GRPO 核心参数 (v2.0 修复) =====
        num_generations=GRPO_CONFIG["num_generations"],     # 8 (原 2)
        generation_batch_size=GRPO_CONFIG["generation_batch_size"],
        beta=GRPO_CONFIG["beta"],                           # 0.04 (新增: KL 约束)

        # ===== 生成参数 =====
        temperature=GRPO_CONFIG["temperature"],
        generation_kwargs={
            "max_new_tokens": GRPO_CONFIG["max_new_tokens"],
            "do_sample": True,
        },

        # ===== 训练参数 =====
        learning_rate=GRPO_CONFIG["learning_rate"],
        max_steps=GRPO_CONFIG["max_steps"],
        logging_steps=GRPO_CONFIG["logging_steps"],

        # ===== 稳定性参数 (v2.0 新增) =====
        max_grad_norm=GRPO_CONFIG["max_grad_norm"],         # 梯度裁剪
        warmup_steps=GRPO_CONFIG["warmup_steps"],           # warmup

        # ===== 保存设置 =====
        save_strategy="steps",
        save_steps=GRPO_CONFIG["save_steps"],
        save_total_limit=GRPO_CONFIG["save_total_limit"],

        # ===== 精度 =====
        bf16=bf16_ok,
        fp16=not bf16_ok and torch.cuda.is_available(),

        # ===== 日志 =====
        report_to=[],  # 关闭 wandb，使用自定义回调
    )

    # 4) 初始化 Trainer (v2.0: 添加 ref_model 和回调)
    print("\n[4/4] Initializing trainer...")
    print("  - Adding reference model for KL constraint")
    print("  - Adding monitor callback for stability tracking")

    trainer = GRPOTrainer(
        model=MODEL_NAME,
        ref_model=MODEL_NAME,              # v2.0 新增: 参考模型，防止灾难性遗忘
        reward_funcs=reward_from_env,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[GRPOMonitorCallback()],  # v2.0 新增: 训练监控
    )

    # 开始训练
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    trainer.train()

    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Output saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
