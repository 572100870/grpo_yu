# Step1 强化学习（GRPO）Demo 操作手册

目标：把 Step1（`step1_make_hypotheses.py`）当作策略 πθ，在固定的下游环境（Step2/3/5）里跑一个可复现的强化学习 demo。本文只改策略模型，不改环境评分逻辑。

## 0. 关键文件对齐
- 总控：`run_all.py`（用 `--from/--to` 控制步骤，`--output-root` 隔离产物，`--skip-symlink` 适合并发）
- Step1：`step1_make_hypotheses.py` → `hypotheses.json` + `step1_evo_prompt.md` + `step1_evo_actions.md`
- Step2：`step2_make_plans.py`（planner，temperature=0.2, seed=42）
- Step3：`step3_make_scripts.py --run`（coder + 运行，temperature=0.1, seed=42）
- Step5：`step5_policy_and_eval.py`（确定性打分，输出 `eval_index.json`）
- GRPO 骨架：`train_grpo_qwen.py`（需要将 reward 函数替换为本项目的环境调用）

## 1. 环境准备
1) Python 3.10，安装依赖（GPU 场景建议虚拟环境）：
```bash
pip install -r requirements.txt
```
2) LLM 鉴权（Step1/2/3 用到）：  
```bash
export API_KEY=你的DashScope或其他兼容Key
export BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1  # 视实际端点调整
```
3) 模型/算力（示例用 Qwen2-0.5B-Instruct；单卡 8GB 即可跑 GRPO demo）。

## 2. 基线跑通并冻结评分（一次性）
目的：产出一个“干净的环境基线”供 RL 复用，确保 `scoring_policy.json` 为 `draft=false`。
```bash
export OUTPUT_ROOT=/tmp/grpo_step1_rl/base
python run_all.py \
  --from 1 --to 5 \
  --data-mode multi \        # 默认 fake_data 流水线
  --n 1 \                    # Step1 只生成1条，便于后续对齐 RL 的 n=1
  --target-y soil_loss_rate \
  --fresh-run --local-fresh-run \
  --skip-symlink --auto-yes
```
得到的关键产物：`$OUTPUT_ROOT/hypotheses.json`、`knowledge_base.json`、`scoring_policy.json(draft=false)`、`step1_evo_prompt.md`、`step1_evo_actions.md`。

## 3. 准备 RL 的 state 数据
用 Step1 的 prompt 当作 state。最简做法：直接复用基线 run 产出的 prompt 快照。
```bash
# 把本轮 prompt 存成 JSONL，后续可直接喂给 GRPO dataset
cat <<'PY' > /tmp/grpo_step1_rl/states.py
import json, pathlib
prompt = pathlib.Path("/tmp/grpo_step1_rl/base/step1_evo_prompt.md").read_text()
out = pathlib.Path("/tmp/grpo_step1_rl/states.jsonl")
out.write_text(json.dumps({"prompt": prompt, "target_y": "soil_loss_rate"}, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out)
PY
python /tmp/grpo_step1_rl/states.py
```
若要多样化 state，可多跑几次 Step1（不同目标 y/不同数据子集），收集多份 `step1_evo_prompt.md` 追加到 JSONL。

## 4. 环境接口与 reward 口径
- **State**：Step1 prompt 文本（建议保持原样文本；必要字段也可结构化存档）。
- **Action**：长度=1 的假说 JSON 数组（内含 `variables.y/x`、`expected_sign`、`scope/notes` 等）。
- **门禁检查（进入环境前）**：  
  1) JSON 可解析；2) 关键字段存在；3) 变量都在 `available_vars`（或经 `alias_utils.canon_var` 归一后可命中）；4) 满足复杂度/交互/时空变量约束。失败则 `reward=-1`，不跑环境。
- **环境调用（对合法 action）**：为每条候选创建独立输出目录并执行：
```bash
OUTPUT_ROOT=/tmp/grpo_step1_rl/rollout_<id> \
TARGET_Y=soil_loss_rate DATA_MODE=multi \
python run_all.py --from 2 --to 5 --skip-symlink --local-fresh-run --auto-yes
# 需事先把 action 写到 $OUTPUT_ROOT/hypotheses.json
```
- **Reward 读取**：`$OUTPUT_ROOT/eval_index.json`（键为 plan_id）。建议：
  - `R_main = overall_score_0_100 / 100`
  - bonus(decision)：accept +0.20, weak-accept +0.10, revise +0.00, reject -0.05
  - 轻量 shaping：`0.05*(direction/100) + 0.05*(stability/100)`
- **Episode**：一次生成（n=1）→ 一次评测 → 结束（contextual bandit）。
- **噪声控制**：训练时可把 `step2_make_plans.py` 和 `step3_make_scripts.py` 里的 `temperature` 临时改为 0，并保持 seed=42。

## 5. Demo 训练脚本（基于 `train_grpo_qwen.py` 骨架）
下面示例展示如何把环境 reward 接到 GRPO。可存为 `demo_train_step1_grpo.py`。
```python
import os, json, shutil, tempfile, subprocess, sys
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer
from trl import GRPOTrainer
from trl.trainer.grpo_config import GRPOConfig

MODEL = "Qwen/Qwen2-0.5B-Instruct"
BASE_ENV = Path("/tmp/grpo_step1_rl/base")  # 基线产物
STATES = Path("/tmp/grpo_step1_rl/states.jsonl")  # 第3步生成的 prompts

# 1) tokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

# 2) state 数据集
rows = [json.loads(l) for l in STATES.read_text().splitlines() if l.strip()]
ds = Dataset.from_list(rows)

# 3) 环境评测函数
DEC_BONUS = {"accept":0.20, "weak-accept":0.10, "revise":0.0, "reject":-0.05}
def reward_from_env(completions, prompts, **kwargs):
    rewards = []
    for hyp_json, state in zip(completions, prompts):
        # 门禁：必须是长度=1的 JSON 数组
        try:
            arr = json.loads(hyp_json)
            assert isinstance(arr, list) and len(arr) == 1
        except Exception:
            rewards.append(-1.0); continue

        # 为该 rollout 建立隔离目录
        tmp = Path(tempfile.mkdtemp(prefix="step1_rl_"))
        shutil.copytree(BASE_ENV, tmp, dirs_exist_ok=True)  # 拷贝知识库/评分规则等
        (tmp / "hypotheses.json").write_text(json.dumps(arr, ensure_ascii=False, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env.update({
            "OUTPUT_ROOT": str(tmp),
            "TARGET_Y": state.get("target_y", "soil_loss_rate"),
            "DATA_MODE": "multi",
        })
        cmd = [sys.executable, str(Path(__file__).parent / "run_all.py"),
               "--from", "2", "--to", "5", "--skip-symlink", "--local-fresh-run", "--auto-yes"]
        try:
            subprocess.run(cmd, check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            eval_idx = json.loads((tmp / "eval_index.json").read_text())
            rec = next(iter(eval_idx.values()))
            r = rec["overall_score_0_100"] / 100.0
            r += DEC_BONUS.get(rec.get("decision",""), 0.0)
            subs = rec.get("subscores", {})
            r += 0.05 * subs.get("direction", 0) / 100.0 + 0.05 * subs.get("stability", 0) / 100.0
            rewards.append(float(r))
        except Exception:
            rewards.append(-1.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return rewards

# 4) GRPO 配置（小步长 demo）
cfg = GRPOConfig(
    output_dir="./grpo_step1_demo",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    num_generations=2,
    generation_batch_size=2,
    learning_rate=5e-6,
    logging_steps=1,
    max_steps=5,        # demo：先跑 5 steps 看链路是否通
    save_steps=0,
    report_to=[],
    bf16=True,
)

trainer = GRPOTrainer(
    model=MODEL,
    reward_funcs=reward_from_env,
    args=cfg,
    train_dataset=ds,
    processing_class=tok,
)

trainer.train()
```
运行：
```bash
CUDA_VISIBLE_DEVICES=0 python demo_train_step1_grpo.py
```
若想并发评测多个候选，请确保 `--skip-symlink --local-fresh-run` 且每条样本有独立 `OUTPUT_ROOT`。

## 6. 快速排错清单
- `ModuleNotFoundError: openai`：确认已 `pip install -r requirements.txt`，并设置 `API_KEY/BASE_URL`。
- `scoring_policy.json` 反复被覆盖或 draft=true：先完成第2步基线跑并冻结；训练时复用该基线目录拷贝。
- 评测结果缺失：检查 `eval_index.json` 是否产生；若 Step2/3 报错，通常是变量不在 `available_vars`、JSON 格式不合法或数据列缺失。
- 噪声过大：临时把 Step2/3 的 temperature 改为 0；或者减小 `num_generations`/并发度。

## 7. 下一步可选优化
- 扩充 state 样本（多目标 y、多数据切片）；在 reward 中加入“重复惩罚/探索奖励”。
- 将门禁与 reward 写成独立模块，便于单元测试与并发评测。
- 训练完成后，用 `--step1-model` 透传新的策略模型再跑一轮 `run_all.py` 验证离线收益。 
