# PDE-PRM: Process Reward Model for PDE Reasoning

A **learned Process Reward Model (PRM)** 是一个通过 SymPy 自动进行步骤级标注（Step-level labeling）训练而成的学习型过程奖励模型 (Learned PRM)。该模型无需任何人工标注，通过对 PDE（偏微分方程）问题的候选项进行重排序（Reranking），其性能显著优于传统的关键词匹配启发式方法。

> **项目背景**: 本项目基于 前置项目 GRPO-PDE[https://huggingface.co/tmr1q84/SIMPLE-PDE-Qwen2.5-3B] 求解流水线开发。原始流水线的过程奖励依赖于关键词匹配（按顺序检测“分离变量”、“傅里叶”等词汇）。本项目识别了该启发式方法的脆弱性，并引入学习型 PRM 取而代之。

---

## 核心结果

### Best-of-16 重排序实验 (500 个问题)

| Strategy | Pass@1 | vs Random | vs KeywordPRM |
|----------|--------|-----------|---------------|
| Random@16 (baseline) | 0.6717 | — | −1.03 pp |
| OutcomeRM@16 (majority vote) | 0.7440 | +7.23 pp | +6.20 pp |
| KeywordPRM@16 (启发式) | 0.6820 | +1.03 pp | — |
| **LearnedPRM@16 (last step)** ★ | **0.8600** | **+18.83 pp** | **+17.80 pp** |
| LearnedPRM@16 (min / weakest-link) | 0.8140 | +14.23 pp | +13.20 pp |
| LearnedPRM@16 (mean) | 0.8120 | +14.03 pp | +13.00 pp |
| LearnedPRM@16 (prod) | 0.7920 | +12.03 pp | +10.99 pp |
| Oracle@16 (upper bound) | 0.9240 | +25.23 pp | — |

**Best aggregation: `last` (仅使用最后一步的分数)** — 最后一步的完整前缀包含了所有推理步骤的信息，对最终正确性的预测能力最强。

### Best-of-K Scaling (LearnedPRM, mean聚合策略)

| K | Pass@1 | vs Random |
|---|--------|-----------|
| 1 | 0.6880 | +1.63 pp |
| 2 | 0.7440 | +7.23 pp |
| 4 | 0.7960 | +12.43 pp |
| 8 | 0.8160 | +14.43 pp |
| 16 | 0.8120 | +14.03 pp |


在 K=8 之后收益开始递减 —— 大部分有效信号在 8 个候选项中即可被捕获。

---

## Method

### 核心思想：基于 SymPy 的自动标注

本项目完全无需人工标注。标签通过验证器自动衍生：

```
PDE 问题 → vLLM 生成 (×16) → SymPy 验证 → 正确/错误 标签
                                      → 步骤拆解 → (问题, 前缀_k, 标签) 数据对
```

- **正确解**中的所有步骤 → 标签为 `1`
- **错误解**中的所有步骤 → 标签为 `0`

### 为什么选择 CausalLM + "是/否" logit 而非 RewardTrainer?

| Approach | Problem |
|----------|---------|
| `trl.RewardTrainer` | 期望成对的（选优/剔除）数据；而我们拥有的是单实例的 BCE 标签。 |
| `AutoModelForSequenceClassification` | 随机初始化一个新的分类头，会丢弃预训练模型中已有的数学知识。 |
| **CausalLM + "是/否" logit** ✓ | 复用所有预训练数学知识；在最后一个 Token 位置对 `logit("是") − logit("否")` 进行二元交叉熵 (BCE) 训练。 |

### 聚合策略

对于包含 N 个步骤的推理链，PRM 对每个前缀 `steps[:k]` 进行评分，并采用以下方式聚合：

| 策略 | 公式 | 说明 |
|----------|---------|-----------|
| `mean` | `mean(logit_diffs)` | 整个步骤链的平均置信度 |
| `min` | `min(logit_diffs)` | 弱点环节（木桶效应）：一步错，则全盘错 |
| `last` ★ | `logit_diffs[-1]` | 最后一个前缀包含所有信息，最具信息量 |
| `prod` | `Σ log σ(logit_diffs)` | 所有步骤均正确的联合概率 |

---

## Pipeline

### Step 1: 候选项生成 (`prm/generate_candidates.py`)

- 针对 3,039 个 PDE 问题，每个生成 16 个候选项 → 共计 48,624 个样本。
- 平均正确率：68%（理想范围 40%–70%）。
- **关键发现**：含有多项式初始条件 (如 `(L-x)`) 的问题系统性失败 → 为模型提供了高价值的负样本。

### Step 2: 数据集构建 (`prm/build_prm_dataset.py`)

```
Train: 158,411 实例  (正样本比例 = 0.40, 经过下采样平衡)
Val:   30,114 实例   (正样本比例 = 0.67, 自然分布, 按问题粒度划分)
```

**验证集划分策略**：在问题层面（Problem-level）进行划分（10% 的问题划入验证集），而非实例层面———这能有效防止同一问题的不同步骤前缀同时出现在训练集和验证集中导致的训练泄露。

### Step 3: PRM 训练 (`prm/train_prm.py`)

- **基础模型**: `Qwen/Qwen2.5-Math-1.5B-Instruct`
- **微调**: LoRA (r=8, α=16, dropout=0.05) 作用于 q/k/v/o/gate/up/down 投影层
- **训练配置**: DeepSpeed ZeRO-2, 2×GPU, bf16, 3 epochs
- **损失函数**: 在最后一个非 Padding 位置对 `logit("是") − logit("否")` 计算 BCE Loss。
- **填充**: 由于 Flash Attention 2 的要求，采用左侧 Padding(Left-padding)。

| Epoch | Val AUC | Step |
|-------|---------|------|
| 1 | 0.7068 | 4,951 |
| 2 | 0.7059 | 9,902 |
| 3 | **0.7270** ★ | 14,853 |


### Step 4: 重排序评估 (`prm/evaluate_reranking.py`)

- 执行 4 种聚合策略 × Best-of-K 扫描 (K=1,2,4,8,16)。
- 详细数据请参见上文结果表格。

---

## 提示词格式

训练与推理阶段必须使用完全一致的 Prompt：

```
System: 你是一位数学专家，擅长评估偏微分方程推理过程的正确性。

User: 【问题】
{problem}

【已完成的推理步骤（第{k}/{N}步）】
{step_1}
{step_2}
...
{step_k}

该推理过程是否正确（能否最终推导出正确答案）？请只回答"是"或"否"。
```

---

## 复现

### 环境配置

```bash
conda activate openr1  # Python 3.11, transformers, peft, deepspeed, accelerate, flash-attn, vllm
```

### Step 1: 生成候选项

```bash
python prm/generate_candidates.py \
    --model_path Qwen/Qwen2.5-Math-1.5B-Instruct \
    --output_path prm_data/candidates_raw.jsonl \
    --n_per_problem 16
```

### Step 2: 构建数据集

```bash
python prm/build_prm_dataset.py \
    --candidates_path prm_data/candidates_raw.jsonl \
    --train_path prm_data/prm_train.jsonl \
    --val_path   prm_data/prm_val.jsonl
```

### Step 3: 训练 PRM

```bash
accelerate launch --config_file configs/zero2_2gpu.yaml prm/train_prm.py \
    --model_path Qwen/Qwen2.5-Math-1.5B-Instruct \
    --train_path prm_data/prm_train.jsonl \
    --val_path   prm_data/prm_val.jsonl \
    --output_dir prm_data/prm_model \
    --num_epochs 3 \
    --per_device_batch_size 8 \
    --grad_accum 2
```

### Step 4: 模型评估

```bash
# 全量消融实验 (4 种聚合策略 + Best-of-K 扫描)
python prm/evaluate_reranking.py \
    --candidates_path prm_data/candidates_raw.jsonl \
    --prm_model_path  prm_data/prm_model/checkpoint-14853 \
    --output_dir      prm_data/eval_results \
    --n_problems      500 \
    --ablation
```

---

## File Structure

```
pde-prm/
├── README.md
├── configs/
│   └── zero2_2gpu.yaml          # DeepSpeed ZeRO-2, 2-GPU, bf16
├── pde/
│   └── pde_verifier.py          # PDE verification script
├── prm/
│   ├── generate_candidates.py   # vLLM candidate generation
│   ├── build_prm_dataset.py     # step splitting + labeling
│   ├── train_prm.py             # PRM training (LoRA + DeepSpeed)
│   └── evaluate_reranking.py    # reranking evaluation
└── prm_data/
    ├── candidates_raw.jsonl     # 3039 problems × 16 candidates
    ├── prm_train.jsonl          # 158K training instances
    ├── prm_val.jsonl            # 30K validation instances
    └── prm_model/
        └── checkpoint-14853/    # Best checkpoint (AUC=0.727, epoch 3)
```

---

## 注意事项

1. **PRMCollator 中的左侧 Padding**: Flash Attention 2 要求真实 Token 必须靠右对齐。

   ```python
   offset = max_len - ids.size(0)
   padded_ids[i, offset:] = ids      # real tokens → right
   padded_masks[i, offset:] = mask   # pad fills left
   ```

2. **`enable_input_require_grads()`**: 在使用 LoRA 结合梯度检查点（Gradient Checkpointing）时，必须在调用 `get_peft_model()` 之前执行此函数。

3. **验证集划分**: 严格按照*Problem*进行 10% 划分，以彻底消除步骤前缀在训练/验证集间的交叉泄露。
