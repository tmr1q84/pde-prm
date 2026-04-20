import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path


# 步骤分割
STEP_BOUNDARIES_RE = re.compile(
    r'(?=\n\s*\d+[.、。]\s)'           # 数字编号换行 "1. " / "1、"
    r'|(?=\n\s*[（(]\d+[）)]\s)'       # 带括号编号 "(1) "
    r'|(?=\n\s*第[一二三四五六七八九十\d]+步)'  # "第一步" / "第1步"
    r'|(?=\n\s*Step\s+\d+)',           # 英文 "Step 1"
    re.MULTILINE
)

# 中文语义断点（仅在编号分割结果过少时作为补充）
SEMANTIC_BOUNDARY_RE = re.compile(
    r'(?<=。)\s*(?=因此|综上|所以|故(?![事名]))',
    re.MULTILINE
)

MIN_STEP_CHARS = 20     # 每步最短字符数（过滤碎片）
MAX_STEPS_PER_CHAIN = 12  # 每条推理链最多取多少步（避免超长链占主导）


def split_steps(reasoning: str) -> list[str]:
    """
    将推理文本分割成步骤列表。
    优先按编号分割，步骤数不足3时退回语义断点，再不足则整体作为一步。
    """
    if not reasoning or len(reasoning.strip()) < MIN_STEP_CHARS:
        return []

    # 方式1：按编号分割
    parts = STEP_BOUNDARIES_RE.split(reasoning)
    steps = [p.strip() for p in parts if p.strip() and len(p.strip()) >= MIN_STEP_CHARS]

    if len(steps) >= 3:
        return steps[:MAX_STEPS_PER_CHAIN]

    # 方式2：按语义断点分割
    parts2 = SEMANTIC_BOUNDARY_RE.split(reasoning)
    steps2 = [p.strip() for p in parts2 if p.strip() and len(p.strip()) >= MIN_STEP_CHARS]

    if len(steps2) >= 3:
        return steps2[:MAX_STEPS_PER_CHAIN]

    # 方式3：按双换行分割（段落）
    parts3 = re.split(r'\n{2,}', reasoning)
    steps3 = [p.strip() for p in parts3 if p.strip() and len(p.strip()) >= MIN_STEP_CHARS]

    if len(steps3) >= 2:
        return steps3[:MAX_STEPS_PER_CHAIN]

    # 兜底：整体作为一步
    if len(reasoning.strip()) >= MIN_STEP_CHARS:
        return [reasoning.strip()]
    return []


# 实例生成
def make_instances_from_chain(
    problem: str,
    reasoning: str,
    label: int,
    problem_correct_rate: float,
    source: str,
    max_prefix_ratio: float = 1.0,
) -> list[dict]:
    """
    从单条推理链生成所有步骤前缀的训练实例。

    max_prefix_ratio: 只取前 max_prefix_ratio 比例的步骤
    （对全对/全错题目限制采样深度，避免数据失衡）
    """
    steps = split_steps(reasoning)
    if not steps:
        return []

    N = len(steps)
    max_k = max(1, int(N * max_prefix_ratio))

    instances = []
    for k in range(1, max_k + 1):
        instances.append({
            "problem": problem,
            "partial_steps": steps[:k],
            "step_index": k,
            "step_total": N,
            "step_position": round(k / N, 3),
            "label": label,
            "source": source,
            "problem_correct_rate": round(problem_correct_rate, 3),
        })

    return instances


# 主数据构建逻辑
def build_dataset(
    candidates_path: str,
    output_dir: str,
    val_ratio: float = 0.10,
    target_pos_neg_ratio: float = 0.40,  # pos / (pos + neg)
    max_candidates_per_problem: int = 16,
    seed: int = 42,
    verbose: bool = True,
):
    random.seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 读取候选数据 ----------
    print("[1/5] 读取候选数据...")
    all_problems = []
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                all_problems.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    print(f"      共 {len(all_problems)} 道题目")

    # ---------- 按 correct_rate 分类 ----------
    mixed_problems  = [p for p in all_problems if 0 < p["correct_rate"] < 1.0]
    all_wrong_probs = [p for p in all_problems if p["correct_rate"] == 0.0]
    all_right_probs = [p for p in all_problems if p["correct_rate"] == 1.0]

    print(f"      混合题目(0<rate<1): {len(mixed_problems)}")
    print(f"      全错题目(rate=0):   {len(all_wrong_probs)}")
    print(f"      全对题目(rate=1):   {len(all_right_probs)}")

    # ---------- 划分 val/train 题目集（在题目层面划分，防止泄漏） ----------
    print("\n[2/5] 划分验证集...")
    all_problem_indices = list(range(len(all_problems)))
    random.shuffle(all_problem_indices)
    val_size = max(1, int(len(all_problems) * val_ratio))
    val_indices = set(all_problem_indices[:val_size])
    train_indices = set(all_problem_indices[val_size:])

    print(f"      训练题目: {len(train_indices)}  验证题目: {len(val_indices)}")

    # ---------- 生成所有实例 ----------
    print("\n[3/5] 生成步骤前缀实例...")

    def process_problem(prob, split: str) -> list[dict]:
        """对一道题的所有候选生成实例"""
        instances = []
        problem_text = prob["problem"]
        correct_rate = prob.get("correct_rate", 0.0)
        candidates = prob.get("candidates", [])[:max_candidates_per_problem]

        is_pure = (correct_rate == 0.0 or correct_rate == 1.0)
        # 纯正/纯负题目：限制只取前50%步骤，减少这类数据的占比
        prefix_ratio = 0.5 if is_pure else 1.0

        for cand in candidates:
            reasoning = cand.get("reasoning", "")
            is_correct = cand.get("is_correct", False)
            label = 1 if is_correct else 0
            source = "correct" if is_correct else "incorrect"

            insts = make_instances_from_chain(
                problem=problem_text,
                reasoning=reasoning,
                label=label,
                problem_correct_rate=correct_rate,
                source=source,
                max_prefix_ratio=prefix_ratio,
            )
            instances.extend(insts)

        return instances

    train_instances = []
    val_instances = []

    for idx, prob in enumerate(all_problems):
        split = "val" if idx in val_indices else "train"
        instances = process_problem(prob, split)
        if split == "val":
            val_instances.extend(instances)
        else:
            train_instances.extend(instances)

        if verbose and (idx + 1) % 500 == 0:
            print(f"      已处理 {idx+1}/{len(all_problems)} 道题...")

    print(f"      生成训练实例: {len(train_instances)}")
    print(f"      生成验证实例: {len(val_instances)}")

    # ---------- 平衡训练集 ----------
    print("\n[4/5] 平衡正负样本...")

    def balance(instances: list[dict], target_ratio: float) -> list[dict]:
        """
        target_ratio = pos_count / total_count
        对多数类降采样，少数类不变。
        """
        pos = [x for x in instances if x["label"] == 1]
        neg = [x for x in instances if x["label"] == 0]

        if not pos or not neg:
            return instances  # 无法平衡，原样返回

        current_ratio = len(pos) / (len(pos) + len(neg))
        print(f"      平衡前: 正={len(pos)}, 负={len(neg)}, ratio={current_ratio:.3f}")

        if current_ratio > target_ratio:
            # 正样本过多，降采样正样本
            target_pos = int(len(neg) * target_ratio / (1 - target_ratio))
            pos = random.sample(pos, min(target_pos, len(pos)))
        else:
            # 负样本过多，降采样负样本
            target_neg = int(len(pos) * (1 - target_ratio) / target_ratio)
            neg = random.sample(neg, min(target_neg, len(neg)))

        balanced = pos + neg
        random.shuffle(balanced)
        print(f"      平衡后: 正={len(pos)}, 负={len(neg)}, ratio={len(pos)/len(balanced):.3f}")
        return balanced

    train_balanced = balance(train_instances, target_pos_neg_ratio)
    # 验证集不做平衡，保留原始分布
    val_balanced = val_instances

    # ---------- 保存 ----------
    print("\n[5/5] 保存数据集...")

    train_path = output_dir / "prm_train.jsonl"
    val_path = output_dir / "prm_val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for inst in train_balanced:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for inst in val_balanced:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    # ---------- 统计报告 ----------
    train_pos = sum(1 for x in train_balanced if x["label"] == 1)
    train_neg = len(train_balanced) - train_pos
    val_pos   = sum(1 for x in val_balanced   if x["label"] == 1)
    val_neg   = len(val_balanced) - val_pos

    # 按步骤位置分析
    pos_positions = [x["step_position"] for x in train_balanced if x["label"] == 1]
    neg_positions = [x["step_position"] for x in train_balanced if x["label"] == 0]
    avg_pos_pos = sum(pos_positions) / len(pos_positions) if pos_positions else 0
    avg_neg_pos = sum(neg_positions) / len(neg_positions) if neg_positions else 0

    # 按步骤数分布
    step_counts = defaultdict(int)
    for inst in train_balanced:
        step_counts[inst["step_total"]] += 1

    stats = {
        "train_total": len(train_balanced),
        "train_positive": train_pos,
        "train_negative": train_neg,
        "train_pos_ratio": round(train_pos / len(train_balanced), 4) if train_balanced else 0,
        "val_total": len(val_balanced),
        "val_positive": val_pos,
        "val_negative": val_neg,
        "val_pos_ratio": round(val_pos / len(val_balanced), 4) if val_balanced else 0,
        "avg_step_position_positive": round(avg_pos_pos, 3),
        "avg_step_position_negative": round(avg_neg_pos, 3),
        "step_count_distribution": dict(sorted(step_counts.items())),
        "source_problems": {
            "mixed": len(mixed_problems),
            "all_wrong": len(all_wrong_probs),
            "all_correct": len(all_right_probs),
        },
    }

    stats_path = output_dir / "prm_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("【PRM 数据集构建完成】")
    print("=" * 60)
    print(f"  训练集: {len(train_balanced):6d} 条  "
          f"(正={train_pos}, 负={train_neg}, ratio={train_pos/len(train_balanced):.2%})")
    print(f"  验证集: {len(val_balanced):6d} 条  "
          f"(正={val_pos}, 负={val_neg})")
    print(f"\n  步骤位置分析（训练集）:")
    print(f"    正样本平均步骤位置: {avg_pos_pos:.3f}  (靠后说明多来自完整链)")
    print(f"    负样本平均步骤位置: {avg_neg_pos:.3f}  (靠前说明早期就出错)")
    print(f"\n  文件:")
    print(f"    {train_path}")
    print(f"    {val_path}")
    print(f"    {stats_path}")
    print("=" * 60)

    # 警告
    if len(train_balanced) < 10000:
        print(f"\n  [警告] 训练集不足10000条（当前{len(train_balanced)}条）")
        print(f"         建议增加 n_problems 或 n_candidates 重新生成候选")
    if stats["train_pos_ratio"] < 0.25 or stats["train_pos_ratio"] > 0.55:
        print(f"\n  [警告] 正负样本比例偏离目标（当前{stats['train_pos_ratio']:.2%}）")
        print(f"         考虑调整 --target_pos_ratio 参数")

    return stats


def preview_split_quality(candidates_path: str, n_samples: int = 5):
    """
    预览步骤分割质量（不生成数据集，仅打印样本）。
    建议在正式运行前先执行此函数检查分割效果。
    """
    print("=" * 60)
    print("步骤分割质量预览（随机抽样）")
    print("=" * 60)

    problems = []
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    problems.append(json.loads(line))
                except:
                    pass

    random.shuffle(problems)
    shown = 0

    for prob in problems:
        if shown >= n_samples:
            break
        for cand in prob.get("candidates", []):
            reasoning = cand.get("reasoning", "")
            if not reasoning:
                continue
            steps = split_steps(reasoning)
            if len(steps) >= 3:
                print(f"\n[样本 {shown+1}] 题目: {prob['problem'][:60]}...")
                print(f"  正确: {cand['is_correct']}  步骤数: {len(steps)}")
                for i, s in enumerate(steps[:4], 1):
                    print(f"  步骤{i}: {s[:80].replace(chr(10), ' ')}...")
                if len(steps) > 4:
                    print(f"  ... (共{len(steps)}步)")
                shown += 1
                break

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Build PRM training dataset from labeled candidates")
    parser.add_argument("--candidates_path", type=str,
                        default="prm_data/candidates_raw.jsonl")
    parser.add_argument("--output_dir", type=str,
                        default="prm_data")
    parser.add_argument("--val_ratio", type=float, default=0.10,
                        help="Fraction of PROBLEMS (not instances) to use for validation")
    parser.add_argument("--target_pos_ratio", type=float, default=0.40,
                        help="Target positive ratio in training set (pos / total)")
    parser.add_argument("--max_candidates", type=int, default=16,
                        help="Max candidates per problem to use")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview_only", action="store_true",
                        help="Only preview step splitting quality, don't build dataset")
    args = parser.parse_args()

    if args.preview_only:
        preview_split_quality(args.candidates_path)
        return

    build_dataset(
        candidates_path=args.candidates_path,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        target_pos_neg_ratio=args.target_pos_ratio,
        max_candidates_per_problem=args.max_candidates,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
