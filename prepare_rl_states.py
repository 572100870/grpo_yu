# -*- coding: utf-8 -*-
"""
prepare_rl_states.py — 准备 RL 训练的状态数据

将 Step1 的 prompt 快照转换为 GRPO 训练所需的 states.jsonl 格式。

使用方法：
1. 先运行基线获得 prompt 快照：
   export OUTPUT_ROOT=/tmp/grpo_step1_rl/base
   python run_all.py --from 1 --to 5 --data-mode multi --n 1 \
       --target-y soil_loss_rate --fresh-run --local-fresh-run \
       --skip-symlink --auto-yes

2. 运行本脚本：
   python prepare_rl_states.py
   # 或指定多个源目录：
   python prepare_rl_states.py --sources /tmp/grpo_step1_rl/base /path/to/other
   # 多目标 y：
   python prepare_rl_states.py --target-ys soil_loss_rate,sediment_yield

3. 输出文件：
   /tmp/grpo_step1_rl/states.jsonl
"""

import argparse
import json
import hashlib
import re
from pathlib import Path
from typing import List, Dict, Any, Set


def create_simplified_prompt(target_y: str, available_vars: List[str]) -> str:
    """
    创建简化版 prompt，更适合小模型。
    使用具体变量名作为示例，避免模型复制占位符。
    """
    vars_list = available_vars[:10]  # 限制变量数量
    vars_str = ", ".join(vars_list)

    # 选择两个实际变量作为示例
    ex_var1 = vars_list[0] if len(vars_list) > 0 else "slope"
    ex_var2 = vars_list[1] if len(vars_list) > 1 else "NDVI_mean"

    prompt = f'''生成关于"{target_y}"的科学假说，输出JSON数组。

可用变量列表：{vars_str}

输出格式示例：
[{{"id": "H1", "statement": "坡度增加会加剧土壤流失", "variables": {{"y": "{target_y}", "x": ["{ex_var1}", "{ex_var2}"]}}, "expected_sign": {{"{ex_var1}": "+", "{ex_var2}": "-"}}}}]

规则：
1. 只输出JSON数组，无其他文字
2. x变量必须从可用变量列表中选择2-5个
3. expected_sign只能是"+"或"-"

输出：'''

    return prompt


def extract_state_from_prompt(prompt_path: Path, target_y: str = None, simplify: bool = False) -> Dict[str, Any]:
    """
    从 step1_evo_prompt.md 提取 state 信息。

    Args:
        prompt_path: prompt 文件路径
        target_y: 目标变量名（如果 None，尝试从文件中解析）
        simplify: 是否使用简化版 prompt

    Returns:
        state dict，包含 prompt, target_y, available_vars 等字段
    """
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    prompt_text = prompt_path.read_text(encoding="utf-8")

    # 尝试从 prompt 中提取 target_y
    if target_y is None:
        match = re.search(r'目标变量 y 固定为 "([^"]+)"', prompt_text)
        if match:
            target_y = match.group(1)
        else:
            target_y = "soil_loss_rate"

    # 提取 available_vars
    available_vars = []
    match = re.search(r'可用变量[：:]\s*([^\n]+)', prompt_text)
    if match:
        vars_str = match.group(1)
        available_vars = [v.strip() for v in vars_str.split(',') if v.strip()]

    # 如果需要简化 prompt
    if simplify and available_vars:
        prompt_text = create_simplified_prompt(target_y, available_vars)

    return {
        "prompt": prompt_text,
        "target_y": target_y,
        "available_vars": available_vars,
        "source_file": str(prompt_path),
        "simplified": simplify,
    }


def compute_state_hash(state: Dict[str, Any]) -> str:
    """计算 state 的哈希值用于去重"""
    # 使用 prompt 的前 1000 字符 + target_y 计算哈希
    content = f"{state.get('prompt', '')[:1000]}|{state.get('target_y', '')}"
    return hashlib.md5(content.encode()).hexdigest()[:16]


def collect_states_from_dir(base_dir: Path, target_y: str = None, simplify: bool = False) -> List[Dict[str, Any]]:
    """
    从目录中收集所有可用的 state。

    查找顺序：
    1. base_dir/step1_evo_prompt.md
    2. base_dir/epoch_*/step1_evo_prompt.md
    3. base_dir/epoch_ts_*/step1_evo_prompt.md

    Args:
        base_dir: 基线目录
        target_y: 目标变量

    Returns:
        state 列表
    """
    states = []

    # 直接在目录下查找
    direct_prompt = base_dir / "step1_evo_prompt.md"
    if direct_prompt.exists():
        try:
            state = extract_state_from_prompt(direct_prompt, target_y, simplify=simplify)
            states.append(state)
        except Exception as e:
            print(f"[WARN] Failed to extract from {direct_prompt}: {e}")

    # 在 epoch_* 子目录中查找
    for pattern in ["epoch_*", "epoch_ts_*"]:
        for epoch_dir in sorted(base_dir.glob(pattern)):
            prompt_path = epoch_dir / "step1_evo_prompt.md"
            if prompt_path.exists():
                try:
                    state = extract_state_from_prompt(prompt_path, target_y, simplify=simplify)
                    states.append(state)
                except Exception as e:
                    print(f"[WARN] Failed to extract from {prompt_path}: {e}")

    return states


def build_diverse_states(
    base_state: Dict[str, Any],
    n_samples: int = 10,
    target_ys: List[str] = None,
) -> List[Dict[str, Any]]:
    """
    基于单个 state 构建多样化的训练样本。

    可以通过替换 target_y 来增加多样性。

    Args:
        base_state: 基础 state
        n_samples: 生成样本数
        target_ys: 可选的多个目标变量

    Returns:
        多样化的 state 列表
    """
    if target_ys is None:
        target_ys = ["soil_loss_rate"]

    states = []
    for i in range(n_samples):
        state = base_state.copy()
        # 轮流使用不同的 target_y
        state["target_y"] = target_ys[i % len(target_ys)]
        state["sample_idx"] = i
        states.append(state)

    return states


def main():
    parser = argparse.ArgumentParser(description="Prepare RL states from Step1 prompts")
    parser.add_argument(
        "--sources",
        nargs="+",
        type=str,
        default=["/tmp/grpo_step1_rl/base"],
        help="Source directories containing step1_evo_prompt.md",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/tmp/grpo_step1_rl/states.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--target-y",
        type=str,
        default=None,
        help="Override target_y (default: extract from prompt)",
    )
    parser.add_argument(
        "--duplicate",
        type=int,
        default=1,
        help="Duplicate each state N times (for larger training set)",
    )
    parser.add_argument(
        "--target-ys",
        type=str,
        default=None,
        help="Comma-separated list of target_y values to collect (e.g., soil_loss_rate,sediment_yield)",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        default=True,
        help="Remove duplicate states based on content hash (default: True)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to output (for sampling)",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        default=False,
        help="Use simplified prompts (shorter, easier for small models)",
    )

    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 解析多目标 y
    target_ys = None
    if args.target_ys:
        target_ys = [y.strip() for y in args.target_ys.split(',') if y.strip()]

    all_states = []
    seen_hashes: Set[str] = set()

    for source in args.sources:
        source_path = Path(source)
        if not source_path.exists():
            print(f"[WARN] Source directory not found: {source_path}")
            continue

        print(f"[INFO] Collecting states from: {source_path}")
        if args.simplify:
            print(f"  Using simplified prompts for small models")

        # 如果指定了多目标 y，遍历每个目标
        if target_ys:
            for ty in target_ys:
                ty_dir = source_path / ty
                if ty_dir.exists():
                    states = collect_states_from_dir(ty_dir, ty, simplify=args.simplify)
                else:
                    states = collect_states_from_dir(source_path, ty, simplify=args.simplify)
                print(f"  Found {len(states)} state(s) for target_y={ty}")
                all_states.extend(states)
        else:
            states = collect_states_from_dir(source_path, args.target_y, simplify=args.simplify)
            print(f"  Found {len(states)} state(s)")
            all_states.extend(states)

    if not all_states:
        print("[ERROR] No states collected!")
        print("请先运行基线生成 step1_evo_prompt.md：")
        print("  export OUTPUT_ROOT=/tmp/grpo_step1_rl/base")
        print("  python run_all.py --from 1 --to 5 --data-mode multi --n 1 \\")
        print("      --target-y soil_loss_rate --fresh-run --local-fresh-run \\")
        print("      --skip-symlink --auto-yes")
        return

    # 去重
    if args.dedupe:
        deduped = []
        for state in all_states:
            h = compute_state_hash(state)
            if h not in seen_hashes:
                seen_hashes.add(h)
                deduped.append(state)
        if len(deduped) < len(all_states):
            print(f"[INFO] Deduplication: {len(all_states)} -> {len(deduped)} states")
        all_states = deduped

    # 采样
    if args.max_samples and len(all_states) > args.max_samples:
        import random
        random.shuffle(all_states)
        all_states = all_states[:args.max_samples]
        print(f"[INFO] Sampled {args.max_samples} states")

    # 复制样本以扩大训练集
    if args.duplicate > 1:
        original_count = len(all_states)
        expanded = []
        for i in range(args.duplicate):
            for state in all_states:
                new_state = state.copy()
                new_state["duplicate_idx"] = i
                expanded.append(new_state)
        all_states = expanded
        print(f"[INFO] Duplicated {original_count} states x{args.duplicate} = {len(all_states)} samples")

    # 写入 JSONL
    with output_path.open("w", encoding="utf-8") as f:
        for state in all_states:
            f.write(json.dumps(state, ensure_ascii=False) + "\n")

    print(f"\n[OK] Wrote {len(all_states)} states to: {output_path}")
    print("\n下一步：运行 GRPO 训练")
    print("  CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py")


if __name__ == "__main__":
    main()
