#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate Qwen 2.5 Math 1.5B zero-shot on MATH (validation split).

Does:
(1) Load /data/a5-alignment/MATH/validation.jsonl
(2) Format prompts using r1_zero prompt
(3) Generate with vLLM
(4) Score with format+answer rewards
(5) Serialize per-example results to disk + print summary

Run:
  python evaluate_qwen25_math_zeroshot.py \
      --model Qwen/Qwen2.5-Math-1.5B \
      --out results/qwen25_math15b_math_val_r1zero.jsonl \
      --max-new-tokens 512 --temperature 0.0
"""
import argparse
import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Any, Optional
from tqdm import tqdm

from vllm import LLM, SamplingParams
import torch


MATH_VAL_PATH = "data/gsm8k/test.jsonl"


# --------------------------
# Prompting (r1_zero style)
# --------------------------
R1_ZERO_SYSTEM = (
    "A conversation between User and Assistant. The User asks a question, and the "
    "Assistant solves it. The Assistant first thinks about the reasoning process in "
    "the mind and then provides the User with the answer. The reasoning process is "
    "enclosed within <think> </think> and the answer is enclosed within <answer> "
    "</answer> tags, respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>."
)

def format_prompt(problem: str) -> str:
    # Minimal, deterministic completion-style prompt for base model
    # For -Instruct variants you could render a chat template instead, but here we stick to text prompt.
    return f"{R1_ZERO_SYSTEM}\nUser: {problem}\nAssistant: <think>"


# --------------------------
# Reward functions
# --------------------------
RE_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
RE_THINK_TAG  = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
RE_HASH_ANS   = re.compile(r"####\s*(.*)")

def extract_final_answer(text: str) -> str:
    # Prefer explicit <answer> ... </answer>
    m = RE_ANSWER_TAG.search(text)
    if m:
        return m.group(1).strip()
    # Fall back to MATH "#### final" pattern
    m = RE_HASH_ANS.search(text)
    if m:
        return m.group(1).strip()
    # Otherwise, last non-empty line as a weak fallback
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else text.strip()

def format_reward(generation: str) -> float:
    """1 if both <think>...</think> and <answer>...</answer> present in order; else 0."""
    think_ok = RE_THINK_TAG.search(generation) is not None
    answer_ok = RE_ANSWER_TAG.search(generation) is not None
    # Optional: enforce that think appears before answer
    if think_ok and answer_ok:
        tpos = RE_THINK_TAG.search(generation).start()
        apos = RE_ANSWER_TAG.search(generation).start()
        return float(tpos < apos)
    return 0.0

def normalize_ans(s: str) -> str:
    # Strip LaTeX wrappers, spaces, and trivial punctuation; lowercase
    s = s.strip()
    # Remove \boxed{...}
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    # Remove $math$ fences
    s = s.replace("$", "")
    # Collapse spaces, commas, trailing periods
    s = re.sub(r"[\s,]", "", s.lower())
    s = s.rstrip(".")
    return s

def answer_reward(generation: str, reference: str) -> float:
    pred = normalize_ans(extract_final_answer(generation))
    gold = normalize_ans(extract_final_answer(reference))
    return float(pred == gold)


# --------------------------
# Serialization structs
# --------------------------
@dataclass
class EvalRecord:
    id: str
    problem: str
    solution: str
    topic: Optional[str]
    prompt: str
    generation: str
    format_reward: float
    answer_reward: float


# --------------------------
# vLLM evaluation
# --------------------------
@torch.no_grad()
def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], Dict[str, float]],
    prompts: List[str],
    references: List[str],
    meta: List[Dict[str, Any]],
    eval_sampling_params: SamplingParams,
    out_path: str,
) -> None:
    assert len(prompts) == len(references) == len(meta)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"🔁 Generating {len(prompts)} examples...")
    results = vllm_model.generate(prompts, sampling_params=eval_sampling_params)

    n = len(prompts)
    records: List[EvalRecord] = []
    fmt1_ans1 = fmt1_ans0 = fmt0_ans0 = 0

    with open(out_path, "w") as fout:
        for i in tqdm(range(n)):
            text = results[i].outputs[0].text  # single sample
            fmt = format_reward(text)
            ans = answer_reward(text, references[i])
            if fmt == 1 and ans == 1:
                fmt1_ans1 += 1
            elif fmt == 1 and ans == 0:
                fmt1_ans0 += 1
            else:
                fmt0_ans0 += 1

            rec = EvalRecord(
                id=str(meta[i].get("unique_id", i)),
                problem=meta[i]["question"],
                solution=references[i],
                topic=meta[i].get("type"),
                prompt=prompts[i],
                generation=text,
                format_reward=fmt,
                answer_reward=ans,
            )
            fout.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            records.append(rec)

    # Summary
    total = len(records)
    acc = sum(r.answer_reward for r in records) / total
    print("\n=== Summary ===")
    print(f"Total: {total}")
    print(f"(1) format=1, answer=1: {fmt1_ans1}")
    print(f"(2) format=1, answer=0: {fmt1_ans0}")
    print(f"(3) format=0, answer=0: {fmt0_ans0}")
    print(f"Answer EM (overall): {acc*100:.2f}%")
    print(f"Saved to: {out_path}")

    # Show a few examples from each bucket to help with (b)
    def sample_examples(filter_fn, k=3, title="Examples"):
        print(f"\n--- {title} ---")
        shown = 0
        for r in records:
            if filter_fn(r):
                print(f"[id={r.id}] topic={r.topic}  fmt={r.format_reward} ans={r.answer_reward}")
                print(f"Q: {r.problem}")
                print(f"GEN: {extract_final_answer(r.generation)}")
                print(f"GOLD:{extract_final_answer(r.solution)}")
                print()
                shown += 1
                if shown >= k:
                    break

    sample_examples(lambda r: r.format_reward==1 and r.answer_reward==1, title="Correct (format=1, answer=1)")
    sample_examples(lambda r: r.format_reward==1 and r.answer_reward==0, title="Format ok, wrong answer (1,0)")
    sample_examples(lambda r: r.format_reward==0 and r.answer_reward==0, title="Format wrong (0,0)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=MATH_VAL_PATH)
    ap.add_argument("--model", type=str, default="models/Qwen2.5-Math-1.5B")
    ap.add_argument("--dtype", type=str, default="float16")
    ap.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    ap.add_argument("--out", type=str, default="results/qwen25_math15b_math_val_r1zero.jsonl")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    args = ap.parse_args()

    # 1) Load data
    print(f"📚 Loading MATH validation from {args.data}")
    data = []
    with open(args.data, "r") as f:
        for line in f:
            ex = json.loads(line)
            # Expect fields: problem, solution, (maybe) type, id
            data.append(ex)

    problems   = [ex["question"] for ex in data]
    references = [ex["answer"] for ex in data]
    metas      = data

    # 2) Format prompts
    prompts = [format_prompt(p) for p in problems]

    # 3) Create model
    print(f"🚀 Loading model: {args.model}")
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
    )

    sp = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args["max_new_tokens"] if isinstance(args, dict) else args.max_new_tokens,
        stop=[],
    )

    # 4) Evaluate
    def reward_bundle(gen: str, ref: str) -> Dict[str, float]:
        return {
            "format_reward": format_reward(gen),
            "answer_reward": answer_reward(gen, ref),
        }

    evaluate_vllm(
        vllm_model=llm,
        reward_fn=reward_bundle,
        prompts=prompts,
        references=references,
        meta=metas,
        eval_sampling_params=sp,
        out_path=args.out,
    )

if __name__ == "__main__":
    main()