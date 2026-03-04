# 🧬 假说演化模式使用说明

## 📋 概述

`run_10x10_evolution.py` 实现了**假说演化模式**，让假说能够根据评估结果自动演化改进。

## 🔄 工作原理

### 演化流程

```
第1轮: Step1(生成假说) → Step2-8(评估) → Step9(更新知识库)
第2轮: Step1(基于知识库生成新假说) → Step2-8(评估) → Step9(更新知识库)
...
第10轮: Step1(基于前9轮知识库生成新假说) → Step2-8(评估) → Step9(更新知识库)
```

### 核心机制

1. **知识库驱动假说生成**
   - Step1 读取 `outputs/knowledge_base.json`
   - 基于知识库中的 accept/weak-accept 假说生成新假说
   - 知识库包含变量方向、显著性等关键信息

2. **每轮知识库更新**
   - Step9 评估本轮假说结果
   - 更新知识库，记录高质量假说
   - 下一轮 Step1 自动使用最新知识库

3. **演化方向**
   - 复制成功的变量组合（accept 假说）
   - 探索新变量组合（未覆盖的知识）
   - 避免重复失败的假说（reject 假说）

## 🚀 使用方法

### 基本用法

```bash
python run_10x10_evolution.py
```

### 配置参数

如需修改参数，直接编辑 `run_10x10_evolution.py` 中的配置：

```python
epochs = 10           # 迭代轮数
n_hypotheses = 10     # 每轮生成假说数
wide_csv = "路径/到/数据.csv"  # 数据路径
target_y = "soil_loss_rate"    # 目标变量
```

## 📊 输出结果

### 文件位置

1. **假说文件**
   - `hypotheses.json` - 当前使用的假说（每轮更新）
   - `outputs/epoch_ts_YYYYMMDD_HHMMSS/hypotheses.json` - 假说快照

2. **知识库**
   - `outputs/knowledge_base.json` - 累积的知识库（每轮更新）

3. **评估结果**
   - `outputs/round_XXX/` - 每轮的完整评估结果
   - `outputs/final_scores_all.csv` - 最新评估结果

### 查看演化过程

```bash
# 查看各轮假说
ls -lth outputs/epoch_ts_*/hypotheses.json

# 查看知识库演化
cat outputs/knowledge_base.json | jq '.knowledge_units | length'

# 查看每轮评估结果
cat outputs/round_*/final_scores.csv
```

## 🔍 对比固定模式 vs 演化模式

| 特性 | 固定模式 (`run_10x10.py`) | 演化模式 (`run_10x10_evolution.py`) |
|------|---------------------------|-----------------------------------|
| Step1 执行 | 仅第1轮 | 每轮都执行 |
| 假说变化 | 10轮完全一致 | 每轮可能不同 |
| 知识库影响 | 仅第1轮 | 每轮都受影响 |
| 适用场景 | 固定假说重复评估 | 假说演化改进 |

## 📈 预期效果

### 演化特征

1. **初期（1-3轮）**
   - 知识库较小，假说多样化
   - 探索各种变量组合

2. **中期（4-7轮）**
   - 知识库积累成功经验
   - 假说倾向于使用成功的变量组合
   - 减少 reject 假说比例

3. **后期（8-10轮）**
   - 知识库成熟
   - 假说质量提升
   - 更多 accept/weak-accept 假说

### 验证方法

```bash
# 统计各轮 accept 数量
for round in outputs/round_*/final_scores_all.csv; do
    echo "$(basename $(dirname $round)): $(grep -c accept $round) accept"
done

# 对比第1轮和第10轮假说
diff outputs/epoch_ts_*/hypotheses.json | head -20
```

## ⚙️ 高级配置

### 调整演化强度

如需更激进的演化，可以：

1. 修改 Step1 的 `--temperature` 参数（增加随机性）
2. 调整知识库过滤阈值（`min_decision`）
3. 修改探索比例（`explore_ratio`）

### 自定义演化策略

修改 `step1_make_hypotheses.py` 中的提示词模板，调整：
- 知识库使用方式
- 新假说探索策略
- 变量组合偏好

## 🐛 故障排除

### 假说没有演化

- 检查 Step9 是否正常更新知识库
- 检查 `outputs/knowledge_base.json` 是否更新
- 查看 Step1 日志，确认是否读取了知识库

### 知识库未更新

- 确保 `--with-evolution` 参数已传递
- 检查 Step9 是否正常执行
- 查看 `outputs/epoch_N/knowledge_base.json` 是否存在

### 假说质量下降

- 检查数据是否一致
- 查看知识库是否包含错误信息
- 调整假说生成参数（temperature, max_x 等）

## 📝 示例输出

```
🎯 假说演化模式启动
================================================================================
迭代轮数: 10
每轮假说数: 10
数据路径: /root/autodl-tmp/slh/grpo_yu/yu_data/黄河地区_10km_2022-2024_子区域数据.csv
目标变量: soil_loss_rate
================================================================================

================================================================================
🔄 EPOCH 1/10 - 假说演化轮次
================================================================================

📋 第一轮：清空旧输出并生成初始假说
[KB] 加载完成：0 条（按无知识处理）
[OK] hypotheses.json 已写入，共 10 条

...

================================================================================
🔄 EPOCH 2/10 - 假说演化轮次
================================================================================

📋 第2轮：基于第1轮的知识库演化生成新假说
[KB] 加载完成：3 条（源：outputs/knowledge_base.json；target_y='soil_loss_rate'；min_decision>=weak-accept）
[OK] hypotheses.json 已写入，共 10 条
   知识库状态: 10 条知识单元，2 条 accept

...
```

## 🎓 总结

演化模式让系统能够：
- ✅ 自动学习成功的假说模式
- ✅ 避免重复失败的假说
- ✅ 逐步提升假说质量
- ✅ 实现真正的假说演化

开始使用：
```bash
python run_10x10_evolution.py
```

