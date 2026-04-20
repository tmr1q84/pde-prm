"""
核心设计：
- 使用 HuggingFace Trainer 自动处理多卡训练、梯度检查点、混合精度、日志与断点保存，无需手写训练循环。
- 自定义损失：在最后一个 token 位置对 (logit_yes - logit_no) 计算二元交叉熵（BCE）。
- 自定义 compute_metrics：每个 epoch 计算 AUC、Accuracy、F1。
- 通过 peft 库的 LoRA 实现参数高效微调。

"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

# 常量
SYSTEM_PROMPT = "你是一位数学专家，擅长评估偏微分方程推理过程的正确性。"
MAX_SEQ_LEN = 3072


# Prompt 构建
def build_prompt(problem: str, partial_steps: list, step_index: int, step_total: int) -> str:
    steps_text = "\n".join(partial_steps)
    return (
        f"【问题】\n{problem}\n\n"
        f"【已完成的推理步骤（第{step_index}/{step_total}步）】\n"
        f"{steps_text}\n\n"
        f"该推理过程是否正确（能否最终推导出正确答案）？请只回答\u201c是\u201d或\u201c否\u201d。"
    )


# 数据预处理
def load_jsonl(path: str, max_samples: Optional[int] = None, seed: int = 42) -> list:
    instances = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    instances.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if max_samples and max_samples < len(instances):
        random.seed(seed)
        instances = random.sample(instances, max_samples)
    return instances


def preprocess(instances: list, tokenizer, max_seq_len: int) -> Dataset:
    """将 JSONL 实例转换为 HuggingFace Dataset（已 tokenize）"""
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    for inst in instances:
        prompt = build_prompt(
            problem=inst["problem"],
            partial_steps=inst["partial_steps"],
            step_index=inst["step_index"],
            step_total=inst["step_total"],
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_len,
            padding=False,
        )
        input_ids_list.append(enc["input_ids"])
        attention_mask_list.append(enc["attention_mask"])
        labels_list.append(float(inst["label"]))

    return Dataset.from_dict({
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "label": labels_list,
    })


# Collator：动态 padding
@dataclass
class PRMCollator:
    pad_token_id: int

    def __call__(self, features):
        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        attention_masks = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]
        labels = torch.tensor([f["label"] for f in features], dtype=torch.float)

        max_len = max(ids.size(0) for ids in input_ids)
        padded_ids = torch.full((len(features), max_len), self.pad_token_id, dtype=torch.long)
        padded_masks = torch.zeros(len(features), max_len, dtype=torch.long)

        for i, (ids, mask) in enumerate(zip(input_ids, attention_masks)):
            offset = max_len - ids.size(0)
            padded_ids[i, offset:] = ids
            padded_masks[i, offset:] = mask

        return {
            "input_ids": padded_ids,
            "attention_mask": padded_masks,
            "labels": labels,
        }


# 自定义 Trainer：覆盖 compute_loss 和 prediction_step
def get_yes_no_ids(tokenizer):
    yes_id = tokenizer.encode("是", add_special_tokens=False)[0]
    no_id  = tokenizer.encode("否", add_special_tokens=False)[0]
    return yes_id, no_id


class PRMTrainer(Trainer):
    """
    Custom Trainer that:
    1. Computes logit_yes - logit_no at the last non-pad position
    2. Applies BCE loss
    3. Returns logit_diffs for metric computation
    """

    def __init__(self, yes_id: int, no_id: int, **kwargs):
        super().__init__(**kwargs)
        self.yes_id = yes_id
        self.no_id = no_id
        self.bce = nn.BCEWithLogitsLoss()

    def _get_logit_diffs(self, model, input_ids, attention_mask):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (B, L, V)
        seq_lens = attention_mask.sum(dim=1) - 1  # (B,)
        B = input_ids.size(0)
        last_logits = logits[torch.arange(B, device=logits.device), seq_lens]  # (B, V)
        return last_logits[:, self.yes_id] - last_logits[:, self.no_id]  # (B,)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        input_ids      = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        labels         = inputs["labels"]  # (B,) float

        logit_diffs = self._get_logit_diffs(model, input_ids, attention_mask)
        loss = self.bce(logit_diffs, labels)

        if return_outputs:
            return loss, {"logit_diffs": logit_diffs}
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        labels = inputs["labels"]

        with torch.no_grad():
            with torch.amp.autocast("cuda"):
                logit_diffs = self._get_logit_diffs(
                    model, inputs["input_ids"], inputs["attention_mask"]
                )
                loss = self.bce(logit_diffs, labels)

        if prediction_loss_only:
            return loss.detach(), None, None

        return loss.detach(), logit_diffs.detach(), labels.detach()


# compute_metrics
def make_compute_metrics(threshold: float = 0.0):
    """
    logit_diffs > 0 → predict "是" (correct=1)
    threshold=0.0 因为 logit_diff=0 意味着概率相同
    """
    def compute_metrics(eval_pred):
        logit_diffs, labels = eval_pred
        labels = labels.astype(int)
        probs = 1 / (1 + np.exp(-logit_diffs))  # sigmoid
        preds = (logit_diffs > threshold).astype(int)

        try:
            auc = roc_auc_score(labels, probs)
        except Exception:
            auc = float("nan")

        acc = accuracy_score(labels, preds)
        f1  = f1_score(labels, preds, zero_division=0)
        pos_rate = preds.mean()

        return {
            "auc":      round(float(auc), 4),
            "accuracy": round(float(acc), 4),
            "f1":       round(float(f1),  4),
            "pred_pos_rate": round(float(pos_rate), 4),
        }
    return compute_metrics


# AUC 打印 Callback（每 epoch 结束后打印醒目提示）
class AUCLogCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            auc = metrics.get("eval_auc", float("nan"))
            acc = metrics.get("eval_accuracy", float("nan"))
            f1  = metrics.get("eval_f1", float("nan"))
            step = state.global_step
            print(f"\n{'='*50}")
            print(f"  [Step {step}] AUC={auc:.4f}  Acc={acc:.4f}  F1={f1:.4f}")
            if auc >= 0.80:
                print("  ★ AUC >= 0.80，模型效果良好！")
            elif auc < 0.70:
                print("  ⚠ AUC < 0.70，效果不理想，考虑调参")
            print(f"{'='*50}\n")


# 主函数
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",   type=str, default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--train_path",   type=str, default="prm_data/prm_train.jsonl")
    parser.add_argument("--val_path",     type=str, default="prm_data/prm_val.jsonl")
    parser.add_argument("--output_dir",   type=str, default="prm_data/prm_model")
    parser.add_argument("--num_epochs",   type=int, default=3)
    parser.add_argument("--per_device_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum",   type=int, default=2)
    parser.add_argument("--lr",           type=float, default=2e-4)
    parser.add_argument("--max_seq_len",  type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--lora_r",       type=int, default=8)
    parser.add_argument("--lora_alpha",   type=int, default=16)
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--smoke_test",   action="store_true",
                        help="500 train + 100 val + 1 epoch，验证流程")
    args = parser.parse_args()

    set_seed(args.seed)

    if args.smoke_test:
        args.num_epochs = 1
        print("[Smoke Test] 500 训练 + 100 验证, 1 epoch")

    # ---------- Tokenizer ----------
    print(f"[tokenizer] {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    yes_id, no_id = get_yes_no_ids(tokenizer)
    print(f"  '是' id={yes_id}  '否' id={no_id}")

    # ---------- Data ----------
    print("[data] 加载 & tokenize...")
    max_train = 500 if args.smoke_test else None
    max_val   = 100 if args.smoke_test else None

    train_raw = load_jsonl(args.train_path, max_train, args.seed)
    val_raw   = load_jsonl(args.val_path,   max_val,   args.seed)
    print(f"  train={len(train_raw)}  val={len(val_raw)}")

    train_dataset = preprocess(train_raw, tokenizer, args.max_seq_len)
    val_dataset   = preprocess(val_raw,   tokenizer, args.max_seq_len)

    # ---------- Model ----------
    print(f"[model] 加载 {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.enable_input_require_grads()  # 必须在 gradient checkpointing + LoRA 下开启

    # ---------- LoRA ----------
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---------- TrainingArguments ----------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        bf16_full_eval=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # evaluation & saving
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        # logging
        logging_steps=1,
        logging_first_step=True,
        report_to=["wandb"] if not args.smoke_test else [],
        run_name="pde-prm",
        # misc
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        seed=args.seed,
        remove_unused_columns=False,  
    )

    # ---------- Trainer ----------
    collator = PRMCollator(pad_token_id=tokenizer.pad_token_id)

    trainer = PRMTrainer(
        yes_id=yes_id,
        no_id=no_id,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        compute_metrics=make_compute_metrics(threshold=0.0),
        callbacks=[AUCLogCallback()],
    )

    # ---------- Train ----------
    print("\n[训练开始]")
    trainer.train()

    # ---------- 保存最优 ----------
    best_dir = Path(args.output_dir) / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(f"\n[完成] 最优模型保存至 {best_dir}")

    # 打印训练历史
    history = [
        {k: v for k, v in log.items()}
        for log in trainer.state.log_history
        if "eval_auc" in log
    ]
    if history:
        print("\n训练历史（验证集）：")
        for h in history:
            print(f"  epoch={h.get('epoch','-'):.1f}  "
                  f"AUC={h.get('eval_auc',0):.4f}  "
                  f"Acc={h.get('eval_accuracy',0):.4f}  "
                  f"F1={h.get('eval_f1',0):.4f}")
        best_auc = max(h.get("eval_auc", 0) for h in history)
        print(f"\n  最优 AUC: {best_auc:.4f}")
        if best_auc >= 0.80:
            print("  ★ 效果良好，可继续 Reranking 评估")
        elif best_auc < 0.70:
            print("  ⚠ 效果不理想，建议增加 epochs 或调低 lr")

    history_path = Path(args.output_dir) / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)


if __name__ == "__main__":
    main()
