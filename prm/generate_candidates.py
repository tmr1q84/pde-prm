"""
为 PRM 训练数据生成带标注的候选解。

针对 random_pde_data.jsonl 中的每道 PDE 题目：
  - 通过 vLLM（temperature=0.7）生成 N=16 条候选解
  - 从每条候选解中提取 <answer>...</answer> 标签内的 LaTeX 表达式
  - 通过 pde_verifier.py（子进程隔离）将每条候选解与标准答案进行验证
  - 将结果保存为 JSONL 格式：{problem, reference_solution, candidates: [{reasoning, answer, score, is_correct}]}

"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm
from vllm import LLM, SamplingParams


# 配置
SYSTEM_PROMPT = (
    "你是一个专业的数学与物理方程助手。请按步骤详细解答以下偏微分方程问题。"
    "你必须将所有的推理过程放置在 <think>\n 和 \n</think>\n 标签之间，"
    "并将最终的准确解析解（仅包含数学表达式）放置在 <answer>\n 和 \n</answer> 标签之间。\n"
    "【极其重要的输出规范】：\n"
    "1. <answer> 标签内绝对不要包含 \"u(x,t)=\"、\"u=\" 或 \"$$\" 等任何前缀与排版标记！只需直接输出最终表达式。\n"
    "2. 如果解析解包含无穷级数，必须严格写为 \\sum_{n=1}^{\\infty} 的形式，严禁省略求和指标 n=1。\n"
    "3. 如果解由稳态解（或多项式特解）和瞬态解（级数）组成，请保持物理意义上的分离叠加形式"
    "（例如 cx + \\sum...），不要强行合并。"
)

VERIFIER_SCRIPT = Path(__file__).parent / "pde" / "pde_verifier.py"
VERIFY_TIMEOUT = 30 


# 工具函数
def clean_solution_str(s: str) -> str:
    """与 rewards.py 中保持一致的清洗逻辑"""
    for tag in ["\\[", "\\]", "$$", "$"]:
        s = s.replace(tag, "")
    s = re.sub(r"^u\s*(?:\(\s*[xyt]\s*(?:,\s*[xyt]\s*)*\))?\s*=\s*", "", s).strip()
    return s


def extract_answer(text: str) -> str:
    """从模型输出中提取 <answer>...</answer> 之间的内容"""
    match = re.search(r"<answer>\n?(.*?)\n?</answer>", text, re.DOTALL)
    if match:
        return clean_solution_str(match.group(1).strip())
    return ""


def extract_think(text: str) -> str:
    """提取 <think>...</think> 之间的推理内容"""
    match = re.search(r"<think>\n?(.*?)\n?</think>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def verify_answer(pred_str: str, ref_str: str, verifier_script: Path, timeout: int = VERIFY_TIMEOUT) -> float:
    """
    调用 pde_verifier.py 子进程验证答案
    返回 0.0~1.0 的分数。
    """
    if not pred_str or not ref_str:
        return 0.0

    pred_clean = clean_solution_str(pred_str)
    ref_clean = clean_solution_str(ref_str)

    if not pred_clean:
        return 0.0

    payload = json.dumps({"pred": pred_clean, "ref": ref_clean}, ensure_ascii=False)

    try:
        result = subprocess.run(
            [sys.executable, str(verifier_script)],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode == 0:
            score = float(result.stdout.strip())
            return score
        else:
            return 0.0
    except subprocess.TimeoutExpired:
        return 0.0
    except Exception:
        return 0.0


def verify_batch_parallel(items, verifier_script: Path, max_workers: int = 8, timeout: int = VERIFY_TIMEOUT):
    """
    并发验证一批 (pred, ref) 对，返回分数列表（顺序与输入一致）。
    items: list of (pred_str, ref_str)
    """
    scores = [0.0] * len(items)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(verify_answer, pred, ref, verifier_script, timeout): i
            for i, (pred, ref) in enumerate(items)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                scores[idx] = future.result()
            except Exception:
                scores[idx] = 0.0

    return scores


# 主逻辑
def load_problems(data_path: str, n_problems: int, seed: int = 42) -> list:
    """加载 JSONL 数据集，随机采样 n_problems 道题"""
    import random
    random.seed(seed)

    problems = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if item.get("problem") and item.get("solution"):
                    problems.append(item)
            except json.JSONDecodeError:
                continue

    print(f"[数据] 共加载 {len(problems)} 道有效题目")

    if n_problems > 0 and n_problems < len(problems):
        problems = random.sample(problems, n_problems)
        print(f"[数据] 随机采样 {n_problems} 道题目用于候选生成")

    return problems


def build_messages(problem: str) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]


def generate_all_candidates(llm: LLM, problems: list, n_candidates: int, sampling_params: SamplingParams) -> list:
    """
    使用 vLLM 批量生成所有候选解答。
    返回 list[list[str]]，外层按题目顺序，内层是 n_candidates 个模型输出文本。
    """
    # 将每道题复制 n_candidates 次，组成扁平的 messages 列表
    all_messages = []
    problem_indices = []  # 记录每条消息对应哪道题
    for i, item in enumerate(problems):
        msgs = build_messages(item["problem"])
        for _ in range(n_candidates):
            all_messages.append(msgs)
            problem_indices.append(i)

    print(f"[生成] 共 {len(all_messages)} 条推理请求（{len(problems)} 题 × {n_candidates} 候选）")
    print("[生成] 开始 vLLM 批量推理...")

    outputs = llm.chat(messages=all_messages, sampling_params=sampling_params, use_tqdm=True)

    # 按题目重新分组
    grouped = [[] for _ in range(len(problems))]
    for idx, output in zip(problem_indices, outputs):
        grouped[idx].append(output.outputs[0].text)

    return grouped


def process_and_verify(problems: list, grouped_outputs: list, verifier_script: Path, n_workers: int = 8) -> list:
    """
    提取答案、并发验证，返回带标签的结果列表。
    """
    print("[验证] 提取答案并进行 SymPy 验证...")

    # 收集所有需要验证的 (pred, ref) 对
    all_verify_items = []  # list of (pred_str, ref_str)
    item_map = []          # list of (problem_idx, candidate_idx)

    for p_idx, (item, outputs) in enumerate(zip(problems, grouped_outputs)):
        ref = item["solution"]
        for c_idx, output_text in enumerate(outputs):
            pred = extract_answer(output_text)
            all_verify_items.append((pred, ref))
            item_map.append((p_idx, c_idx))

    print(f"[验证] 共 {len(all_verify_items)} 个候选需要验证，使用 {n_workers} 个并发工作线程...")

    scores = verify_batch_parallel(all_verify_items, verifier_script, max_workers=n_workers)

    # 组装结果
    results = []
    for p_idx, item in tqdm(enumerate(problems), total=len(problems), desc="验证候选"):
        candidates = []
        for c_idx, output_text in enumerate(grouped_outputs[p_idx]):
            flat_idx = p_idx * len(grouped_outputs[p_idx]) + c_idx
            score = scores[flat_idx]
            pred_answer = all_verify_items[flat_idx][0]
            candidates.append({
                "reasoning": extract_think(output_text),
                "answer": pred_answer,
                "score": score,
                "is_correct": score >= 0.5,
                "full_output": output_text,  # 保留原始输出，方便调试
            })

        n_correct = sum(1 for c in candidates if c["is_correct"])
        results.append({
            "problem": item["problem"],
            "reference_solution": item["solution"],
            "reference_reasoning": item.get("reasoning", ""),
            "candidates": candidates,
            "n_correct": n_correct,
            "correct_rate": n_correct / len(candidates) if candidates else 0.0,
        })

    return results


def save_results(results: list, output_path: str):
    """保存结果到 JSONL，同时打印统计信息"""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            # 保存时去掉 full_output 节省空间（可选：保留用于调试）
            save_item = {
                "problem": r["problem"],
                "reference_solution": r["reference_solution"],
                "reference_reasoning": r["reference_reasoning"],
                "n_correct": r["n_correct"],
                "correct_rate": r["correct_rate"],
                "candidates": [
                    {
                        "reasoning": c["reasoning"],
                        "answer": c["answer"],
                        "score": c["score"],
                        "is_correct": c["is_correct"],
                    }
                    for c in r["candidates"]
                ],
            }
            f.write(json.dumps(save_item, ensure_ascii=False) + "\n")

    # 统计
    total_problems = len(results)
    total_candidates = sum(len(r["candidates"]) for r in results)
    total_correct = sum(r["n_correct"] for r in results)
    avg_correct_rate = sum(r["correct_rate"] for r in results) / total_problems if total_problems > 0 else 0.0

    # 按正确率分桶
    buckets = {"0%": 0, "1-25%": 0, "26-50%": 0, "51-75%": 0, "76-99%": 0, "100%": 0}
    for r in results:
        cr = r["correct_rate"]
        if cr == 0:
            buckets["0%"] += 1
        elif cr <= 0.25:
            buckets["1-25%"] += 1
        elif cr <= 0.50:
            buckets["26-50%"] += 1
        elif cr <= 0.75:
            buckets["51-75%"] += 1
        elif cr < 1.0:
            buckets["76-99%"] += 1
        else:
            buckets["100%"] += 1

    print("\n" + "=" * 60)
    print("【候选生成完成】统计报告")
    print("=" * 60)
    print(f"  题目总数:        {total_problems}")
    print(f"  候选总数:        {total_candidates}")
    print(f"  正确候选数:      {total_correct}")
    print(f"  平均正确率:      {avg_correct_rate:.1%}")
    print(f"\n  按每题正确候选数分布:")
    for bucket, count in buckets.items():
        bar = "█" * (count * 40 // total_problems) if total_problems > 0 else ""
        print(f"    {bucket:>8}: {count:4d} 题  {bar}")
    print(f"\n  结果已保存至: {output_path}")

    if avg_correct_rate < 0.20:
        print("\n  ⚠️  警告：平均正确率低于20%，正样本可能不足。")
        print("     建议：增加 n_problems 或改用更强基座模型（Qwen2.5-Math-7B）。")
    elif avg_correct_rate > 0.80:
        print("\n  ⚠️  警告：平均正确率高于80%，负样本可能严重不足。")
        print("     建议：换用更难的数据集，或降低采样温度。")
    else:
        print("\n  ✓  正负样本比例良好，可继续数据集构建。")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Generate labeled PRM candidate solutions")
    parser.add_argument("--model_path", type=str, required=True,
                        default="./data/Qwen2.5-3B-GRPO-PDE",
                        help="Path to the trained GRPO model checkpoint")
    parser.add_argument("--data_path", type=str,
                        default="./pde/random_pde_data.jsonl",
                        help="Path to random_pde_data.jsonl")
    parser.add_argument("--output_path", type=str,
                        default="./prm_data/candidates_raw.jsonl",
                        help="Output JSONL path")
    parser.add_argument("--n_candidates", type=int, default=16,
                        help="Number of candidate solutions per problem")
    parser.add_argument("--n_problems", type=int, default=0,
                        help="Number of problems to sample (0 = use all)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--tensor_parallel_size", type=int, default=2,
                        help="Number of GPUs for tensor parallelism")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    parser.add_argument("--verify_workers", type=int, default=16,
                        help="Number of parallel subprocess workers for SymPy verification")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verifier_script", type=str, default="./pde/pde_verifier.py",
                        help="Path to pde_verifier.py (auto-detected if not specified)")
    args = parser.parse_args()

    # 确定 verifier 路径
    if args.verifier_script:
        verifier_script = Path(args.verifier_script)

    if not verifier_script.exists():
        print(f"[错误] 找不到 pde_verifier.py，请用 --verifier_script 参数指定路径")
        sys.exit(1)

    print(f"[配置] 验证器路径: {verifier_script}")
    print(f"[配置] 模型路径:   {args.model_path}")
    print(f"[配置] 数据路径:   {args.data_path}")
    print(f"[配置] 输出路径:   {args.output_path}")
    print(f"[配置] 每题候选数: {args.n_candidates}")
    print(f"[配置] 题目数量:   {args.n_problems if args.n_problems > 0 else '全部'}")

    # Step 1: 加载题目
    problems = load_problems(args.data_path, args.n_problems, seed=args.seed)
    if not problems:
        print("[错误] 没有加载到任何题目，请检查数据路径")
        sys.exit(1)

    # Step 2: 加载 vLLM 模型
    print(f"\n[模型] 正在加载 vLLM: {args.model_path}")
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stop_token_ids=[llm.get_tokenizer().eos_token_id],
    )
    print("[模型] vLLM 加载完成")

    # Step 3: 批量生成候选
    t0 = time.time()
    grouped_outputs = generate_all_candidates(llm, problems, args.n_candidates, sampling_params)
    gen_time = time.time() - t0
    print(f"[生成] 推理完成，耗时 {gen_time/60:.1f} 分钟")

    # Step 4: 验证并打标签
    t1 = time.time()
    results = process_and_verify(problems, grouped_outputs, verifier_script, n_workers=args.verify_workers)
    verify_time = time.time() - t1
    print(f"[验证] 验证完成，耗时 {verify_time/60:.1f} 分钟")

    # Step 5: 保存结果
    save_results(results, args.output_path)


if __name__ == "__main__":
    main()
