"""
Best-of-N 重排序评估

对 candidates_raw.jsonl 中的候选解比较 5 种重排序策略。
每道题从 N=16 个候选解中各选 1 个，以 pass@1 准确率衡量效果。

策略：
  1. Random@N      - 随机选取（基线，重复 100 次取均值）
  2. Oracle@N      - 存在正确解即选正确解（上界）
  3. OutcomeRM@N   - 对提取出的答案进行多数投票，选票数最多的答案；
                     无独立 ORM 模型，以此作为软 ORM 的近似基线
  4. KeywordPRM@N  - 基于关键词匹配的启发式步骤奖励（原始方案）
  5. LearnedPRM@N  - 本项目训练的 PRM：对完整推理链的各步骤分数取均值

"""

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 常量（必须与 train_prm.py 保持一致）
SYSTEM_PROMPT = "你是一位数学专家，擅长评估偏微分方程推理过程的正确性。"
MAX_SEQ_LEN = 3072
BATCH_SIZE = 16  # PRM 推理批次大小

KEYWORD_POSITIVE = [
    r"分离变量", r"separation of variables",
    r"傅里叶", r"Fourier",
    r"特征值", r"eigenvalue",
    r"边界条件", r"boundary condition",
    r"初始条件", r"initial condition",
    r"叠加原理", r"superposition",
    r"正交", r"orthogonal",
    r"本征函数", r"eigenfunction",
    r"稳态", r"steady.?state",
    r"特解", r"particular solution",
    r"通解", r"general solution",
]
KEYWORD_NEGATIVE = [
    r"无法", r"不能", r"错误", r"矛盾",
    r"cannot", r"impossible", r"incorrect",
]


# 步骤分割（与 build_prm_dataset.py 保持一致）
STEP_BOUNDARIES_RE = re.compile(
    r'(?=\n\s*\d+[.、。]\s)'
    r'|(?=\n\s*[（(]\d+[）)]\s)'
    r'|(?=\n\s*第[一二三四五六七八九十\d]+步)'
    r'|(?=\n\s*Step\s+\d+)',
    re.MULTILINE,
)
SEMANTIC_BOUNDARY_RE = re.compile(
    r'(?<=。)\s*(?=因此|综上|所以|故(?![事名]))',
    re.MULTILINE,
)
MIN_STEP_CHARS = 30
MAX_STEPS_PER_CHAIN = 12


def split_steps(reasoning: str) -> list:
    if not reasoning or len(reasoning.strip()) < MIN_STEP_CHARS:
        return []
    parts = STEP_BOUNDARIES_RE.split(reasoning)
    steps = [p.strip() for p in parts if p.strip() and len(p.strip()) >= MIN_STEP_CHARS]
    if len(steps) >= 3:
        return steps[:MAX_STEPS_PER_CHAIN]
    parts2 = SEMANTIC_BOUNDARY_RE.split(reasoning)
    steps2 = [p.strip() for p in parts2 if p.strip() and len(p.strip()) >= MIN_STEP_CHARS]
    if len(steps2) >= 3:
        return steps2[:MAX_STEPS_PER_CHAIN]
    parts3 = re.split(r'\n{2,}', reasoning)
    steps3 = [p.strip() for p in parts3 if p.strip() and len(p.strip()) >= MIN_STEP_CHARS]
    if len(steps3) >= 2:
        return steps3[:MAX_STEPS_PER_CHAIN]
    if len(reasoning.strip()) >= MIN_STEP_CHARS:
        return [reasoning.strip()]
    return []


# Prompt 构建（与 train_prm.py 保持一致）
def build_prompt(problem: str, partial_steps: list, step_index: int, step_total: int) -> str:
    steps_text = "\n".join(partial_steps)
    return (
        f"【问题】\n{problem}\n\n"
        f"【已完成的推理步骤（第{step_index}/{step_total}步）】\n"
        f"{steps_text}\n\n"
        "该推理过程是否正确（能否最终推导出正确答案）？请只回答\u201c是\u201d或\u201c否\u201d。"
    )


# 数据加载
def load_candidates(path: str, max_problems: Optional[int] = None, seed: int = 42) -> list:
    problems = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if item.get("candidates"):
                    problems.append(item)
            except json.JSONDecodeError:
                continue
    if max_problems and max_problems < len(problems):
        random.seed(seed)
        problems = random.sample(problems, max_problems)
    print(f"[data] Loaded {len(problems)} problems")
    return problems


# 策略 1：Random@N
def strategy_random(candidates: list, n_trials: int = 100, seed: int = 42) -> float:
    """对 n_trials 次随机选取的 pass@1 取均值。"""
    rng = random.Random(seed)
    hits = sum(
        rng.choice(candidates)["is_correct"]
        for _ in range(n_trials)
    )
    return hits / n_trials


# 策略 2：Oracle@N
def strategy_oracle(candidates: list) -> float:
    """存在正确候选解则返回 1.0，否则返回 0.0。"""
    return 1.0 if any(c["is_correct"] for c in candidates) else 0.0


# 策略 3：OutcomeRM@N
def strategy_outcome_rm(candidates: list) -> float:
    """
    通过对提取答案进行多数投票来模拟软 OutcomeRM。
    选出出现次数最多的答案；若该答案正确则得分为 1。

    由于没有独立训练的 ORM 模型，以此作为合理的近似基线——
    多数投票与答案质量强相关，且无需额外模型。
    """
    from collections import Counter
    answer_votes: Counter = Counter()
    answer_correct: dict = {}

    for c in candidates:
        ans = c.get("answer", "").strip()
        if ans:
            answer_votes[ans] += 1
            # 只要有一个该答案的候选解正确，就标记为正确
            if c["is_correct"]:
                answer_correct[ans] = True

    if not answer_votes:
        # 兜底：随机选
        return float(random.choice(candidates)["is_correct"])

    best_answer = answer_votes.most_common(1)[0][0]
    return 1.0 if answer_correct.get(best_answer, False) else 0.0


# 策略 4：KeywordPRM@N
def keyword_score(reasoning: str) -> float:
    """
    基于关键词匹配的启发式步骤奖励（原始方案）。
    分数 = (正向关键词命中数 - 负向关键词命中数) / 步骤数，归一化到 [0, 1]。
    """
    steps = split_steps(reasoning)
    if not steps:
        return 0.5  # 中性分

    pos_hits = 0
    neg_hits = 0
    for step in steps:
        for pat in KEYWORD_POSITIVE:
            if re.search(pat, step, re.IGNORECASE):
                pos_hits += 1
                break  # 每步只计一次
        for pat in KEYWORD_NEGATIVE:
            if re.search(pat, step, re.IGNORECASE):
                neg_hits += 1
                break

    n = len(steps)
    raw = (pos_hits - neg_hits) / n  # 范围 [-1, 1]
    return (raw + 1) / 2  # 归一化到 [0, 1]


def strategy_keyword_prm(candidates: list) -> float:
    """选取关键词 PRM 分数最高的候选解，正确则返回 1。"""
    scored = [(keyword_score(c.get("reasoning", "")), c) for c in candidates]
    best = max(scored, key=lambda x: x[0])[1]
    return 1.0 if best["is_correct"] else 0.0


# PRM 模型（用于策略 5）
class LearnedPRM:
    """
    封装训练好的 LoRA PRM，用于推理。
    通过对各步骤前缀的 logit_diff 分数取均值，为完整推理链打分。
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        # 若为 LoRA checkpoint，从基座模型加载 tokenizer
        _adapter_cfg_path = Path(model_path) / "adapter_config.json"
        if _adapter_cfg_path.exists():
            with open(_adapter_cfg_path) as f:
                _adapter_cfg = json.load(f)
            _tokenizer_source = _adapter_cfg.get("base_model_name_or_path", model_path)
        else:
            _tokenizer_source = model_path
        print(f"[PRM] 从 {_tokenizer_source} 加载 tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(
            _tokenizer_source, trust_remote_code=True, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 获取"是"/"否"的 token id
        self.yes_id = self.tokenizer.encode("是", add_special_tokens=False)[0]
        self.no_id  = self.tokenizer.encode("否", add_special_tokens=False)[0]
        print(f"[PRM] '是' id={self.yes_id}  '否' id={self.no_id}")

        print(f"[PRM] 从 {model_path} 加载模型")
        try:
            # 通过 adapter_config.json 判断是否为 PEFT 模型
            if (Path(model_path) / "adapter_config.json").exists():
                with open(Path(model_path) / "adapter_config.json") as f:
                    adapter_cfg = json.load(f)
                base_model_name = adapter_cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-Math-1.5B-Instruct")
                print(f"[PRM] 检测到 LoRA adapter，基座模型：{base_model_name}")
                base = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2",
                )
                self.model = PeftModel.from_pretrained(base, model_path)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2",
                )
        except Exception as e:
            print(f"[PRM] 警告：{e}，回退到直接加载")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )

        self.model.eval()
        self.model.to(device)
        self.device = device
        print(f"[PRM] 模型已加载到 {device}")

    @torch.no_grad()
    def score_steps_batch(self, prompts: list) -> list:
        """
        对一批 prompt 打分，返回 logit_diff 浮点数列表。
        每条 prompt 为经过 apply_chat_template 处理后的完整字符串。
        """
        encodings = self.tokenizer(
            prompts,
            truncation=True,
            max_length=MAX_SEQ_LEN,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        input_ids      = encodings["input_ids"]
        attention_mask = encodings["attention_mask"]

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits  # (B, L, V)

        seq_lens  = attention_mask.sum(dim=1) - 1  # (B,)
        B         = input_ids.size(0)
        last_logits = logits[torch.arange(B, device=logits.device), seq_lens]  # (B, V)
        diffs = (last_logits[:, self.yes_id] - last_logits[:, self.no_id]).cpu().float().tolist()
        return diffs

    def score_chain(self, problem: str, reasoning: str) -> float:
        """
        对完整推理链打分：对所有步骤前缀的 logit_diff 取均值。
        返回标量，值越大表示该推理链越可能正确。
        """
        steps = split_steps(reasoning)
        if not steps:
            return 0.0

        # 为所有 k 步前缀构建 prompt
        prompts = []
        for k in range(1, len(steps) + 1):
            prompt_text = build_prompt(
                problem=problem,
                partial_steps=steps[:k],
                step_index=k,
                step_total=len(steps),
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt_text},
            ]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(text)

        # 分批打分
        all_diffs = []
        for i in range(0, len(prompts), BATCH_SIZE):
            batch = prompts[i: i + BATCH_SIZE]
            all_diffs.extend(self.score_steps_batch(batch))

        return float(np.mean(all_diffs))

    def score_problems_batch(self, problem_candidates: list, agg: str = "mean") -> list:
        """
        对一批题目的所有候选解打分。
        problem_candidates：(problem_str, [candidate_dict, ...]) 的列表
        agg：步骤间的聚合策略
             "mean" - logit_diff 均值（默认）
             "min"  - logit_diff 最小值（弱点环节：一步错则全盘错）
             "last" - 仅取最后一步的分数
             "prod" - sigmoid 概率之积（所有步骤均正确的联合概率）
        返回：与输入结构对应的二维浮点数列表
        """
        # 将所有 (problem, reasoning) 对展平，用于批量推理
        all_items = []  # (problem, reasoning, problem_idx, cand_idx)
        for p_idx, (problem, candidates) in enumerate(problem_candidates):
            for c_idx, cand in enumerate(candidates):
                all_items.append((problem, cand.get("reasoning", ""), p_idx, c_idx))

        # 构建所有步骤级别的 prompt
        all_prompts = []
        step_map    = []  # 每条 prompt 对应的 (p_idx, c_idx)

        for problem, reasoning, p_idx, c_idx in all_items:
            steps = split_steps(reasoning)
            n = len(steps)
            for k in range(1, n + 1):
                prompt_text = build_prompt(
                    problem=problem,
                    partial_steps=steps[:k],
                    step_index=k,
                    step_total=n,
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt_text},
                ]
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                # all_prompts的元素为每个问题的每个候选项的前k步推理链，length = n_probs * n_cands * n_steps，每个候选的推理链步数不一样，均粗略估计为n_steps
                all_prompts.append(text) 
                step_map.append((p_idx, c_idx))

        if not all_prompts:
            result = [[0.0] * len(cands) for _, cands in problem_candidates]
            return result

        # 批量推理
        all_diffs = []
        for i in tqdm(range(0, len(all_prompts), BATCH_SIZE),
                      desc=f"[PRM/{agg}] 步骤打分", leave=False):
            batch = all_prompts[i: i + BATCH_SIZE]
            all_diffs.extend(self.score_steps_batch(batch))

        # 按推理链收集各步骤 diff（保持顺序）
        chain_diffs = {}  # (p_idx, c_idx) -> 对应问题的对应候选项的步骤分diff 列表（有序）
        for diff, (p_idx, c_idx) in zip(all_diffs, step_map):
            key = (p_idx, c_idx)
            chain_diffs.setdefault(key, []).append(diff)

        # 聚合
        def aggregate(diffs: list, strategy: str) -> float:
            if not diffs:
                return 0.0
            if strategy == "mean":
                return float(np.mean(diffs))
            elif strategy == "min":
                return float(np.min(diffs))
            elif strategy == "last":
                return float(diffs[-1])
            elif strategy == "prod":
                # sigmoid 概率之积 → 取对数求和（数值稳定）
                probs = 1.0 / (1.0 + np.exp(-np.array(diffs)))
                return float(np.sum(np.log(probs + 1e-9)))
            return float(np.mean(diffs))

        # 构建输出结构
        result = [[None] * len(cands) for _, cands in problem_candidates]
        for (p_idx, c_idx), diffs in chain_diffs.items():
            result[p_idx][c_idx] = aggregate(diffs, agg)

        # 填充空值（步骤数为 0 的推理链）
        for p_idx, row in enumerate(result):
            for c_idx, v in enumerate(row):
                if v is None:
                    result[p_idx][c_idx] = 0.0

        return result


# 策略 5：LearnedPRM@N（单一聚合策略）
def strategy_learned_prm(candidates: list, chain_scores: list) -> float:
    """选取链式得分最高的候选解，正确则返回 1。"""
    best_idx = int(np.argmax(chain_scores))
    return 1.0 if candidates[best_idx]["is_correct"] else 0.0


# Best-of-K 子采样（用于 N 扫描消融实验）
def strategy_best_of_k(candidates: list, chain_scores: list, k: int, seed: int = 42) -> float:
    """从候选解中随机采样 k 个，选取 PRM 分数最高的，正确则返回 1。"""
    rng = random.Random(seed)
    indices = rng.sample(range(len(candidates)), min(k, len(candidates)))
    sub_scores = [chain_scores[i] for i in indices]
    best_i = indices[int(np.argmax(sub_scores))]
    return 1.0 if candidates[best_i]["is_correct"] else 0.0


# 评估主循环
def evaluate(problems: list, prm: Optional["LearnedPRM"], seed: int = 42,
             ablation_aggs: bool = False, ablation_n: bool = False) -> dict:
    """
    对所有题目运行全部策略。
    ablation_aggs：同时运行 LearnedPRM 的 mean/min/last/prod 四种聚合
    ablation_n：同时运行 K=1,2,4,8,16 的 Best-of-K 扫描
    返回：strategy_name -> 各题得分列表 的字典
    """
    results = {
        "random":      [],
        "oracle":      [],
        "outcome_rm":  [],
        "keyword_prm": [],
    }

    # --- 对所有聚合变体进行 PRM 打分 ---
    agg_scores: dict = {}  # agg_name -> 二维浮点数列表
    if prm is not None:
        for agg in (["mean", "min", "last", "prod"] if ablation_aggs else ["mean"]):
            print(f"[eval] LearnedPRM 打分（agg={agg}）...")
            problem_candidates = [(p["problem"], p["candidates"]) for p in problems]
            agg_scores[agg] = prm.score_problems_batch(problem_candidates, agg=agg)
            print(f"[eval] 完成：{len(problems)} 道题")

        # 主策略默认使用 mean（或消融实验中找到的最优聚合）
        results["learned_prm"] = []
        if ablation_aggs:
            for agg in ["mean", "min", "last", "prod"]:
                results[f"learned_prm_{agg}"] = []
        if ablation_n:
            for k in [1, 2, 4, 8]:  # 16 为默认值
                results[f"learned_prm_N{k}"] = []

    # --- 逐题评估 ---
    for p_idx, prob in enumerate(tqdm(problems, desc="[eval] 评估中")):
        candidates = prob["candidates"]
        if not candidates:
            continue

        results["random"].append(strategy_random(candidates, seed=seed))
        results["oracle"].append(strategy_oracle(candidates))
        results["outcome_rm"].append(strategy_outcome_rm(candidates))
        results["keyword_prm"].append(strategy_keyword_prm(candidates))

        if prm is not None and agg_scores:
            # 主策略（mean）
            scores_mean = agg_scores["mean"][p_idx]
            results["learned_prm"].append(strategy_learned_prm(candidates, scores_mean))

            if ablation_aggs:
                for agg in ["mean", "min", "last", "prod"]:
                    s = agg_scores[agg][p_idx]
                    results[f"learned_prm_{agg}"].append(
                        strategy_learned_prm(candidates, s)
                    )

            if ablation_n:
                scores_for_n = agg_scores.get("min", agg_scores["mean"])[p_idx]
                for k in [1, 2, 4, 8]:
                    results[f"learned_prm_N{k}"].append(
                        strategy_best_of_k(candidates, scores_for_n, k, seed)
                    )
    # results的key为每个策略,对应的value为对应策略下每个问题的得分列表，length = n_probs
    return results


# 分层分析
def stratified_analysis(problems: list, strategy_results: dict) -> dict:
    """
    按题目难度分桶（correct_rate）对结果进行细分。
    """
    buckets = {
        "hard (0%)":    [],
        "medium-hard (1-33%)": [],
        "medium (34-66%)": [],
        "medium-easy (67-99%)": [],
        "easy (100%)":  [],
    }

    def get_bucket(cr: float) -> str:
        if cr == 0.0:   return "hard (0%)"
        if cr <= 0.33:  return "medium-hard (1-33%)"
        if cr <= 0.66:  return "medium (34-66%)"
        if cr < 1.0:    return "medium-easy (67-99%)"
        return "easy (100%)"

    strat_results = {}
    for strategy, scores in strategy_results.items():
        bucket_scores: dict = {b: [] for b in buckets}
        for p_idx, prob in enumerate(problems):
            if p_idx >= len(scores):
                break
            b = get_bucket(prob.get("correct_rate", 0.0))
            bucket_scores[b].append(scores[p_idx])
        strat_results[strategy] = {
            b: (float(np.mean(v)) if v else None)
            for b, v in bucket_scores.items()
        }
    return strat_results


# 结果报告
def print_report(strategy_results: dict, stratified: dict, n_problems: int):
    print("\n" + "=" * 65)
    print(f"  Best-of-N Reranking Evaluation  (N=16, {n_problems} problems)")
    print("=" * 65)

    # Core strategies always shown
    core_order = ["random", "oracle", "outcome_rm", "keyword_prm", "learned_prm"]
    labels = {
        "random":      "Random@16         (baseline)",
        "oracle":      "Oracle@16         (upper bound)",
        "outcome_rm":  "OutcomeRM@16      (majority vote)",
        "keyword_prm": "KeywordPRM@16     (heuristic)",
        "learned_prm": "LearnedPRM@16     (ours, mean) ★",
        "learned_prm_mean": "  LearnedPRM mean",
        "learned_prm_min":  "  LearnedPRM min  ← weakest-link",
        "learned_prm_last": "  LearnedPRM last ← final step",
        "learned_prm_prod": "  LearnedPRM prod ← prob chain",
    }

    random_acc = float(np.mean(strategy_results["random"])) if "random" in strategy_results else 0.0

    print(f"\n{'策略':<38} {'Pass@1':>8}  {'vs 随机':>10}")
    print("-" * 60)
    for key in core_order:
        if key not in strategy_results:
            continue
        acc = float(np.mean(strategy_results[key]))
        delta = acc - random_acc
        delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        print(f"  {labels.get(key, key):<36} {acc:.4f}    {delta_str:>10}")

    # 聚合策略消融
    agg_keys = [k for k in ["learned_prm_mean", "learned_prm_min", "learned_prm_last", "learned_prm_prod"]
                if k in strategy_results]
    if agg_keys:
        print(f"\n--- 聚合策略消融（LearnedPRM）---")
        print(f"{'聚合策略':<38} {'Pass@1':>8}  {'vs 随机':>10}  {'vs 关键词PRM':>12}")
        print("-" * 72)
        kprm = float(np.mean(strategy_results["keyword_prm"])) if "keyword_prm" in strategy_results else 0.0
        for key in agg_keys:
            acc = float(np.mean(strategy_results[key]))
            delta_r = acc - random_acc
            delta_k = acc - kprm
            dr_str = f"+{delta_r:.4f}" if delta_r >= 0 else f"{delta_r:.4f}"
            dk_str = f"+{delta_k:.4f}" if delta_k >= 0 else f"{delta_k:.4f}"
            marker = " ★ 最优" if acc == max(float(np.mean(strategy_results[k])) for k in agg_keys) else ""
            print(f"  {labels.get(key, key):<36} {acc:.4f}    {dr_str:>10}  {dk_str:>12}{marker}")

    # N 扫描消融
    n_keys = sorted([k for k in strategy_results if k.startswith("learned_prm_N")],
                    key=lambda x: int(x.split("N")[1]))
    if n_keys:
        print(f"\n--- Best-of-K 消融（LearnedPRM，最优聚合）---")
        print(f"{'K':>6}  {'Pass@1':>8}  {'vs 随机':>10}")
        print("-" * 30)
        for key in n_keys + (["learned_prm"] if "learned_prm" not in n_keys else []):
            k_label = key.replace("learned_prm_N", "N=").replace("learned_prm", "N=16")
            acc = float(np.mean(strategy_results[key]))
            delta = acc - random_acc
            delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
            print(f"  {k_label:>6}  {acc:.4f}    {delta_str:>10}")

    # 分层结果
    print("\n--- 按题目难度分层 ---")
    bucket_names = ["hard (0%)", "medium-hard (1-33%)", "medium (34-66%)", "medium-easy (67-99%)", "easy (100%)"]
    display_keys = [k for k in core_order if k in stratified]
    header = f"{'策略':<22} " + "  ".join(f"{b[:10]:>10}" for b in bucket_names)
    print(header)
    print("-" * len(header))
    for key in display_keys:
        row = f"  {key:<20} "
        for b in bucket_names:
            v = stratified[key].get(b)
            row += f"  {v:.4f}" if v is not None else "       N/A"
        print(row)

    # 汇总
    if "learned_prm" in strategy_results and "keyword_prm" in strategy_results:
        lprm = float(np.mean(strategy_results["learned_prm"]))
        kprm = float(np.mean(strategy_results["keyword_prm"]))
        print(f"\n  LearnedPRM(mean) vs KeywordPRM: {(lprm-kprm)*100:+.2f} pp")
        # 最优聚合
        if agg_keys:
            best_agg_key = max(agg_keys, key=lambda k: float(np.mean(strategy_results[k])))
            best_agg_acc = float(np.mean(strategy_results[best_agg_key]))
            print(f"  最优聚合（{best_agg_key.split('_')[-1]}）vs KeywordPRM: {(best_agg_acc-kprm)*100:+.2f} pp")

    print("=" * 65)


# 入口
def main():
    global BATCH_SIZE
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates_path", type=str, default="prm_data/candidates_raw.jsonl")
    parser.add_argument("--prm_model_path",  type=str, default="prm_data/prm_model/best",
                        help="训练好的 PRM 路径（LoRA）。传入 'none' 跳过 LearnedPRM。")
    parser.add_argument("--output_dir",      type=str, default="prm_data/eval_results")
    parser.add_argument("--n_problems",      type=int, default=0,
                        help="评估的题目数量（0 = 全部）")
    parser.add_argument("--batch_size",      type=int, default=BATCH_SIZE)
    parser.add_argument("--seed",            type=int, default=42)
    parser.add_argument("--no_prm",          action="store_true",
                        help="跳过 LearnedPRM（仅运行基线策略）")
    parser.add_argument("--ablation",        action="store_true",
                        help="运行聚合策略消融（mean/min/last/prod）和 N 扫描")
    args = parser.parse_args()

    BATCH_SIZE = args.batch_size

    random.seed(args.seed)
    np.random.seed(args.seed)

    # 加载数据
    max_p = args.n_problems if args.n_problems > 0 else None
    problems = load_candidates(args.candidates_path, max_p, args.seed)

    # 加载 PRM
    prm = None
    if not args.no_prm and args.prm_model_path.lower() != "none":
        if Path(args.prm_model_path).exists():
            prm = LearnedPRM(args.prm_model_path)
        else:
            print(f"[warn] PRM 路径 {args.prm_model_path} 不存在，跳过 LearnedPRM")

    # 运行评估
    t0 = time.time()
    strategy_results = evaluate(
        problems, prm, seed=args.seed,
        ablation_aggs=args.ablation,
        ablation_n=args.ablation,
    )
    elapsed = time.time() - t0
    print(f"\n[eval] 总评估耗时：{elapsed:.1f}s")

    # 分层分析
    stratified = stratified_analysis(problems, strategy_results)

    # 打印报告
    print_report(strategy_results, stratified, len(problems))

    # 保存结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "n_problems":   len(problems),
        "strategies":   {k: float(np.mean(v)) for k, v in strategy_results.items()},
        "stratified":   stratified,
        "elapsed_sec":  elapsed,
    }
    summary_path = output_dir / "reranking_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[saved] 汇总结果 -> {summary_path}")

    # 保存逐题得分（用于消融分析）
    per_problem = []
    for p_idx, prob in enumerate(problems):
        row = {
            "problem":      prob["problem"][:80] + "...",
            "correct_rate": prob.get("correct_rate", 0.0),
            "n_correct":    prob.get("n_correct", 0),
            "n_candidates": len(prob["candidates"]),
        }
        for strat, scores in strategy_results.items():
            if p_idx < len(scores):
                row[strat] = scores[p_idx]
        per_problem.append(row)

    detail_path = output_dir / "reranking_per_problem.jsonl"
    with open(detail_path, "w", encoding="utf-8") as f:
        for row in per_problem:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[saved] 逐题结果 -> {detail_path}")


if __name__ == "__main__":
    main()
