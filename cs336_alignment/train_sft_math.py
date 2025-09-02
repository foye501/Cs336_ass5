# cs336_alignment/train_sft_math.py
import os, json, argparse
from pathlib import Path
from typing import Dict, Any, List
import wandb
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup

from vllm import LLM, SamplingParams
from vllm.model_executor import set_random_seed as vllm_set_random_seed
from unittest.mock import patch

import os, sys, subprocess

def launch_eval_once(model_id, seed, val_prompts, val_refs, val_meta, sampling, out_path):
    tmp = Path(".eval_tmp"); tmp.mkdir(exist_ok=True)
    lock = tmp / "eval.lock"
    if lock.exists():
        # another eval is in progress; skip this one
        return
    lock.touch()

    p_file, r_file, m_file = tmp/"prompts.jsonl", tmp/"refs.jsonl", tmp/"meta.jsonl"
    with p_file.open("w", encoding="utf-8") as f:
        for p in val_prompts: f.write(json.dumps(p) + "\n")
    with r_file.open("w", encoding="utf-8") as f:
        for r in val_refs: f.write(json.dumps(r) + "\n")
    with m_file.open("w", encoding="utf-8") as f:
        for m in val_meta: f.write(json.dumps(m) + "\n")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"                 # pin to GPU:1
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"     # more robust than fork
    cmd = [
        sys.executable, "-m", "cs336_alignment.eval_once",
        "--model_id", model_id,
        "--prompts", str(p_file),
        "--refs", str(r_file),
        "--meta", str(m_file),
        "--out", str(out_path),
        "--seed", str(seed),
        "--max_tokens", str(sampling.max_tokens),
    ]
    # Use Popen but if it fails fast we still clear the lock in the worker (see below)
    subprocess.Popen(cmd, env=env)


# ---- your implemented helpers ----
from tests.adapters import (
    run_tokenize_prompt_and_output,
    run_sft_microbatch_train_step,
    run_get_response_log_probs,   # we’ll use this to compute policy_log_probs
)

# If you have a separate eval util, import it; otherwise we’ll keep a tiny local one:
try:
    from cs336_alignment.eval_vllm import evaluate_vllm  # must return/print as you prefer
    HAVE_EXTERNAL_EVAL = True
except Exception:
    HAVE_EXTERNAL_EVAL = False

# -------------------- misc knobs for H100 --------------------
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

# -------------------- data --------------------
class SFTJsonl(Dataset):
    def __init__(self, path: str):
        self.rows: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                self.rows.append(json.loads(s))
    def __len__(self): 
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        # expect GSM8K-style keys; adapt if your JSONL differs
        q = r.get("question", r.get("problem", ""))
        a = r.get("answer",   r.get("solution", ""))
        return q, a

def build_collate(tokenizer, max_len: int = 4096):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    def collate(batch):
        prompts, responses = zip(*batch)
        tok = run_tokenize_prompt_and_output(list(prompts), list(responses), tokenizer)
        input_ids = tok["input_ids"]
        # ensure tensor + attention_mask
        if isinstance(input_ids, list):
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [t for t in input_ids], batch_first=True, padding_value=pad_id
            )
        attention_mask = (input_ids != pad_id).long()
        return {
            "input_ids": input_ids,
            "labels": tok["labels"],                # expected shape [B, T], with -100 where ignored
            "response_mask": tok["response_mask"],  # [B, T] 1’s on target tokens
            "attention_mask": attention_mask,
        }
    return collate

# -------------------- prompts / reward --------------------
def r1_zero_prompt(q: str) -> str:
    return (
        "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
        "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
        "The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> tags.\n"
        f"User: {q}\nAssistant: <think>"
    )

def default_reward_fn(gen: str, ref: str) -> Dict[str, float]:
    import re
    fmt = int("<answer>" in gen and "</answer>" in gen)
    def last_num(s):
        m = re.findall(r"-?\d+(?:\.\d+)?", s)
        return m[-1] if m else None
    ans = int(last_num(gen) is not None and last_num(gen) == last_num(ref))
    return {"format_reward": fmt, "exact_match": float(ans), "reward": float(fmt * ans)}

# -------------------- vLLM boot + refill weights --------------------
def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float = 0.85) -> LLM:
    from vllm.model_executor import set_random_seed as vllm_set_random_seed
    vllm_set_random_seed(seed)

    world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
    profiling_patch = patch("vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
                            return_value=None)
    with world_size_patch, profiling_patch:
        return LLM(
            model=model_id,
            device=device,                    # e.g., "cuda:1"
            dtype="bfloat16",
            enable_prefix_caching=True,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            tensor_parallel_size=1,
        )

def load_policy_into_vllm_instance(policy, llm: LLM):
    state_dict = policy.state_dict()
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(state_dict.items())

# -------------------- fallback eval (only if you don’t have external) --------------------
@torch.no_grad()
def _local_evaluate_vllm(
    llm: LLM,
    prompts: List[str],
    references: List[str],
    sampling: SamplingParams,
    out_path: Path,
):
    outs = llm.generate(prompts, sampling)
    gens = [o.outputs[0].text for o in outs]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for p, g, r in zip(prompts, gens, references):
        m = default_reward_fn(g, r)
        results.append({"prompt": p, "generation": g, "reference": r, "metrics": m})
    with out_path.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    acc = sum(x["metrics"]["exact_match"] for x in results) / max(1, len(results))
    print(f"✅ Zero-shot Exact Match: {acc*100:.2f}% over {len(results)}")
    print(f"🔍 Results saved to: {out_path}")


wandb.init(
    project="alignment-sft-math",   # choose your project name
    name="qwen2.5-math-1.5B-sft",   # optional: name for this run
    config={
        "model_id": "models/Qwen2.5-Math-1.5B",
        "epochs": 5,
        "batch_size": 8,
        # add more hyperparameters you want tracked
    }
)

# -------------------- training --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--sft_path", type=str, required=True)
    ap.add_argument("--val_path", type=str, required=True)
    ap.add_argument("--batch_size", type=int, default=8)    # H100 can take more; tune up
    ap.add_argument("--grad_accum", type=int, default=4)    # effective batch = batch_size * grad_accum
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max_steps", type=int, default=20000) # hard cap on steps
    ap.add_argument("--epochs", type=int, default=10)        # explicit epochs
    ap.add_argument("--eval_every", type=int, default=200)  # set 0 to disable eval
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit_train_examples", type=int, default=None,
                    help="Limit number of training examples for quick tests (e.g., 128/256/512/1024)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device0 = "cuda:0" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        args.model_id, trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    ).to(device0)
    policy.train()

    # ----- data
    train_ds = SFTJsonl(args.sft_path)
    if args.limit_train_examples is not None:
        # IMPORTANT: slice the underlying rows, not the Dataset object itself
        train_ds.rows = train_ds.rows[:args.limit_train_examples]
    with open(args.val_path, "r", encoding="utf-8") as f:
        val_rows = [json.loads(l) for l in f]
    print(f"Loaded {len(val_rows)} validation rows from {args.val_path}")

    collate = build_collate(tok)
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        drop_last=False, collate_fn=collate, num_workers=4, pin_memory=True, persistent_workers=True
    )

    # ----- optimizer/schedule
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, fused=True if torch.cuda.is_available() else False)
    sched = get_linear_schedule_with_warmup(opt, int(args.max_steps * 0.03), args.max_steps)

    # ----- vLLM for eval (same process; if OOM, set eval_every=0 or move eval to GPU:1 in a separate proc)
    

    # ----- prebuild eval prompts/refs and params
    val_prompts = [r1_zero_prompt(r.get("problem", r.get("question", ""))) for r in val_rows]
    val_refs    = [r.get("answer", r.get("solution", "")) for r in val_rows]
    val_meta    = val_rows  # your eval_vllm expects fields like question/type/unique_id
    eval_sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=256, seed=args.seed)
    eval_dir = Path("eval_logs"); eval_dir.mkdir(parents=True, exist_ok=True)

    micro = 0
    step = 0
    running = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        for batch in loader:
            # to GPU
            for k in ("input_ids", "labels", "response_mask", "attention_mask"):
                batch[k] = batch[k].to(device0, non_blocking=True)

            # 1) compute per-token log-probs via your helper
            out = run_get_response_log_probs(
                model=policy,
                input_ids=batch["input_ids"],
                labels=batch["labels"],
                return_token_entropy=False,
                # if your helper supports it in your version, pass attention_mask and pad_token_id:
                # attention_mask=batch["attention_mask"], pad_token_id=tok.pad_token_id,
            )
            policy_log_probs = out["log_probs"]  # [B, T]

            # mask ignored labels if you use -100
            if (batch["labels"] == -100).any():
                policy_log_probs = policy_log_probs.masked_fill(batch["labels"].eq(-100), 0.0)

            # 2) micro-step (your function handles / grad_accum)
            loss, meta = run_sft_microbatch_train_step(
                policy_log_probs=policy_log_probs,
                response_mask=batch["response_mask"],
                gradient_accumulation_steps=args.grad_accum,
                normalize_constant=1.0,
            )

            micro += 1
            running += float(loss.detach().cpu())

            if micro % args.grad_accum == 0:
                clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                print(f"[epoch {epoch} | step {step}] loss={running:.4f} lr={sched.get_last_lr()[0]:.2e}")
                running = 0.0

                # periodic (blocking) eval
                if args.eval_every and (step % args.eval_every == 0):
                    ckpt_dir = Path(".ckpts") / f"step{step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    policy.save_pretrained(ckpt_dir); tok.save_pretrained(ckpt_dir)
                    
                    art = wandb.Artifact("qwen2p5-math-sft", type="model")
                    art.add_dir(str(ckpt_dir))
                    wandb.log_artifact(art, aliases=[f"step-{step}", "latest"])
                        
                policy.train()

                if step >= args.max_steps:
                    break

        if step >= args.max_steps:
            break

    # ----- save
    out_dir = Path("checkpoints/qwen2p5-math-sft")
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print("Done.")

if __name__ == "__main__":
    main()