# train_grpo_qwen.py
from datasets import load_dataset
import torch
from transformers import AutoTokenizer
from trl import GRPOTrainer
from trl.trainer.grpo_config import GRPOConfig  # ← 关键：用你这版里的 GRPOConfig

model_name = "Qwen/Qwen2-0.5B-Instruct"

# 1) tokenizer（兜底 pad_token）
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# 2) 数据（先取 1% 试跑）
dataset = load_dataset("trl-lib/tldr", split="train[:1%]")

# 3) 简单奖励函数
def reward_num_unique_chars(completions, **kwargs):
    return [len(set(c)) for c in completions]

# 4) 把训练超参数放进 GRPOConfig（你这版签名要求）
bf16_ok = torch.cuda.is_bf16_supported()
cfg = GRPOConfig(
    output_dir="./grpo-qwen2-mini",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=2,           # 或 2/4
    generation_batch_size=4,     # 保持不变也行
    learning_rate=5e-6,
    logging_steps=5,
    max_steps=50,               # ← 放这里
    save_steps=0,
    report_to=[],               # 先关闭 wandb
    bf16=bf16_ok,
    fp16=not bf16_ok,
)

# 5) 初始化 Trainer —— 注意参数名对应签名
trainer = GRPOTrainer(
    model=model_name,
    reward_funcs=reward_num_unique_chars,
    args=cfg,                         # ← 关键
    train_dataset=dataset,
    processing_class=tokenizer,       # ← 关键（本版叫 processing_class）
)

# 6) 开跑
trainer.train()
