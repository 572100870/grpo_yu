# -*- coding: utf-8 -*-
"""
test_rl_pipeline.py — Step1 RL 链路快速验证

在不启动完整 GRPO 训练的情况下，验证：
1. 门禁检查逻辑
2. 环境评测链路
3. Reward 计算

使用方法：
1. 先运行基线：
   export OUTPUT_ROOT=/tmp/grpo_step1_rl/base
   python run_all.py --from 1 --to 5 --data-mode multi --n 1 \
       --target-y soil_loss_rate --fresh-run --local-fresh-run \
       --skip-symlink --auto-yes

2. 运行验证：
   python test_rl_pipeline.py
"""

import json
import sys
from pathlib import Path

# 添加项目路径
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from demo_train_step1_grpo import (
    validate_action,
    validate_hypothesis,
    run_environment,
    reward_from_env,
    DEFAULT_AVAILABLE_VARS,
    BASE_ENV,
)


def test_gate_check():
    """测试门禁检查逻辑"""
    print("\n" + "=" * 60)
    print("Test 1: Gate Check (Action Validation)")
    print("=" * 60)

    # 测试用例
    test_cases = [
        # (描述, action_json, expected_valid)
        (
            "Valid hypothesis with spatiotemp",
            json.dumps([{
                "id": "H1",
                "statement": "坡度增加导致土壤流失增加",
                "variables": {
                    "y": "soil_loss_rate",
                    "x": ["slope", "annual_total_precip", "year"]
                },
                "expected_sign": {"slope": "+", "annual_total_precip": "+"},
                "scope": {"space": "黄土高原", "time": "2000-2025"},
            }]),
            True,
        ),
        (
            "Invalid JSON",
            "not a json",
            False,
        ),
        (
            "Not an array",
            json.dumps({"id": "H1"}),
            False,
        ),
        (
            "Empty array",
            json.dumps([]),
            False,
        ),
        (
            "Multiple hypotheses",
            json.dumps([{"id": "H1"}, {"id": "H2"}]),
            False,
        ),
        (
            "Missing variables.y",
            json.dumps([{
                "id": "H1",
                "statement": "test",
                "variables": {"x": ["slope", "year"]},
                "expected_sign": {"slope": "+"},
            }]),
            False,
        ),
        (
            "Variable not in available_vars",
            json.dumps([{
                "id": "H1",
                "statement": "test",
                "variables": {"y": "soil_loss_rate", "x": ["unknown_var", "year"]},
                "expected_sign": {"unknown_var": "+"},
            }]),
            False,
        ),
        (
            "Invalid sign value",
            json.dumps([{
                "id": "H1",
                "statement": "test",
                "variables": {"y": "soil_loss_rate", "x": ["slope", "year"]},
                "expected_sign": {"slope": "positive"},  # should be "+"
            }]),
            False,
        ),
        (
            "Valid with interaction and spatiotemp",
            json.dumps([{
                "id": "H1",
                "statement": "坡度与降雨交互影响土壤流失",
                "variables": {"y": "soil_loss_rate", "x": ["slope", "annual_total_precip", "latitude"]},
                "expected_sign": {"slope": "+", "slope:annual_total_precip": "+"},
            }]),
            True,
        ),
    ]

    passed = 0
    failed = 0

    for desc, action_json, expected_valid in test_cases:
        is_valid, err = validate_action(action_json, DEFAULT_AVAILABLE_VARS)
        status = "PASS" if is_valid == expected_valid else "FAIL"

        if status == "PASS":
            passed += 1
        else:
            failed += 1

        print(f"  [{status}] {desc}")
        if status == "FAIL":
            print(f"        Expected: {expected_valid}, Got: {is_valid}")
            if err:
                print(f"        Error: {err}")

    print(f"\n  Results: {passed}/{len(test_cases)} passed")
    return failed == 0


def test_environment_call():
    """测试环境评测链路（需要基线环境存在）"""
    print("\n" + "=" * 60)
    print("Test 2: Environment Evaluation")
    print("=" * 60)

    if not BASE_ENV.exists():
        print(f"  [SKIP] Base environment not found: {BASE_ENV}")
        print("  请先运行基线。")
        return None

    # 构造一个合法的假说（使用与 Test 3 相同的简单格式）
    test_hypothesis = [{
        "id": "H_TEST",
        "statement": "测试假说：NDVI 增加降低土壤流失",
        "variables": {
            "y": "soil_loss_rate",
            "x": ["NDVI_mean"]
        },
        "expected_sign": {"NDVI_mean": "-"},
    }]

    action_json = json.dumps(test_hypothesis, ensure_ascii=False)
    print(f"  Testing with hypothesis: {test_hypothesis[0]['id']}")

    # 调用环境
    reward = run_environment(
        hyp_json_str=action_json,
        target_y="soil_loss_rate",
        data_mode="multi",
        base_env=BASE_ENV,
    )

    print(f"  Reward: {reward:.3f}")

    if reward == -1.0:
        print("  [WARN] Environment returned -1.0, check logs above")
        return False
    else:
        print("  [PASS] Environment evaluation completed successfully")
        return True


def test_reward_function():
    """测试 reward 函数批量调用"""
    print("\n" + "=" * 60)
    print("Test 3: Reward Function (Batch)")
    print("=" * 60)

    if not BASE_ENV.exists():
        print(f"  [SKIP] Base environment not found: {BASE_ENV}")
        return None

    # 构造多个 completion
    completions = [
        # 合法
        json.dumps([{
            "id": "H1",
            "statement": "坡度增加导致土壤流失增加",
            "variables": {"y": "soil_loss_rate", "x": ["slope", "year"]},
            "expected_sign": {"slope": "+"},
        }]),
        # 非法 JSON
        "invalid json",
        # 合法但变量不同
        json.dumps([{
            "id": "H2",
            "statement": "NDVI 增加降低土壤流失",
            "variables": {"y": "soil_loss_rate", "x": ["NDVI_mean", "year"]},
            "expected_sign": {"NDVI_mean": "-"},
        }]),
    ]

    prompts = [
        {"target_y": "soil_loss_rate"},
        {"target_y": "soil_loss_rate"},
        {"target_y": "soil_loss_rate"},
    ]

    print(f"  Testing with {len(completions)} completions...")

    rewards = reward_from_env(completions, prompts)

    print(f"  Rewards: {rewards}")

    # 第二个应该是 -1（非法）
    if rewards[1] != -1.0:
        print("  [FAIL] Invalid JSON should return -1.0")
        return False

    print("  [PASS] Reward function works correctly")
    return True


def main():
    print("=" * 60)
    print("Step1 RL Pipeline Verification")
    print("=" * 60)

    results = {}

    # Test 1: 门禁检查
    results["gate_check"] = test_gate_check()

    # Test 2: 环境评测（需要基线）
    results["environment"] = test_environment_call()

    # Test 3: Reward 函数（需要基线）
    results["reward_func"] = test_reward_function()

    # 汇总
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    for name, result in results.items():
        if result is None:
            status = "SKIPPED"
        elif result:
            status = "PASSED"
        else:
            status = "FAILED"
        print(f"  {name}: {status}")

    all_passed = all(r is True for r in results.values() if r is not None)
    any_skipped = any(r is None for r in results.values())

    if all_passed and not any_skipped:
        print("\n[OK] All tests passed! Ready for GRPO training.")
        print("\nNext step:")
        print("  python prepare_rl_states.py")
        print("  CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py")
    elif any_skipped:
        print("\n[INFO] Some tests were skipped (need base environment)")
        print("To run full verification, first create the base environment:")
        print("  export OUTPUT_ROOT=/tmp/grpo_step1_rl/base")
        print("  python run_all.py --from 1 --to 5 --data-mode multi --n 1 \\")
        print("      --target-y soil_loss_rate --fresh-run --local-fresh-run \\")
        print("      --skip-symlink --auto-yes")
    else:
        print("\n[ERROR] Some tests failed. Please check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
