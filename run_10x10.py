#!/usr/bin/env python3
# 快速跑：生成 10 条假说并连续迭代 10 轮（每轮全流程 1-8 步，可选 Step9）

import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    cmd = [
        sys.executable, str(root / "run_loop.py"),
        "10",                 # 迭代轮数
        "--n", "10",          # 每轮生成 10 条假说
        "--fresh-run",        # 首轮清空旧 outputs/script
        # 不再跳过 Step1：每轮重新生成/演化假说（结合知识库、示例）
        "--with-evolution",   # 启用 step9
        "--auto-yes",         # 冻结规则自动确认
        "--topN", "5",
        "--min-decision", "weak-accept",
    ]
    print(" ".join(map(str, cmd)))
    subprocess.run(cmd, check=True, cwd=root)


if __name__ == "__main__":
    main()
