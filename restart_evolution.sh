#!/bin/bash
# 重启演化任务，使用 nohup 后台运行

cd /root/autodl-tmp/slh/grpo_yu

# 激活环境
source /root/autodl-tmp/envs/trl-env/bin/activate

# 后台运行，输出重定向到日志文件
nohup python run_10x10_evolution.py > evolution_run.log 2>&1 &

# 显示进程 ID
echo "任务已启动，进程 ID: $!"
echo "查看日志: tail -f evolution_run.log"
echo "查看进程: ps aux | grep run_10x10_evolution"




