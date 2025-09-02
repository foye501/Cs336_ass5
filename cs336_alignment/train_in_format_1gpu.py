# -*- coding: utf-8 -*-
"""
Integrated SFT training + async eval launcher (W&B artifacts).

Usage (example):
CUDA_VISIBLE_DEVICES=0 ./.venv/bin/python -m cs336_alignment.train_integrated \
  --model_id models/Qwen2.5-Math-1.5B \
  --sft_path data/gsm8k/train.jsonl \
  --val_path data/gsm8k/test.jsonl \
  --project alignment-sft-math \
  --entity  your-wandb-entity \
  --run_name qwen2p5-math-1.5B-sft \
  --dataset_size 1024 \
  --batch_size 8 \
  --grad_accum 4 \
  --epochs 3 \
  --save_every 200 \
  --eval_every 400 \
  --eval_gpu 1
"""
import os, sys, json, argparse, shutil, tempfile, subprocess, time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup

import wandb

# H100-friendly knobs
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

# ---- your implemented helpers ----
from tests.adapters import (
    run_tokenize_prompt_and_output,
    run_sft_microbatch_train_step,
    run_get_response_log_probs,
)

import re


# at top-level imports
import glob

def _prune_old_checkpoints(save_root: Path, keep_n: int = 1):
    ckpts = sorted(save_root.glob("qwen2p5-math-sft-step*"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for d in ckpts[keep_n:]:
        shutil.rmtree(d, ignore_errors=True)

def _write_last(save_root: Path, ckpt_dir: Path):
    (save_root / "LAST.txt").write_text(str(ckpt_dir))

def gsm_to_r1(response: str) -> str:
    """Convert GSM/MATH 'solution' or 'answer' to r1 format.
       If it's already r1 (contains </answer>), return as-is.
    """
    s = str(response or "")
    if "</answer>" in s:
        return s  # already r1

    # Split at #### to get final; keep earlier text as the "think"
    if "####" in s:
        reasoning, final = s.split("####", 1)
    else:
        reasoning, final = s, ""

    reasoning = reasoning.strip()
    # final answer is the first token on the first line after ####
    final = final.strip().splitlines()[0] if final.strip() else final.strip()

    # Fallback: if final empty, try last number in the whole solution
    if not final:
        m = re.findall(r"-?\d+(?:\.\d+)?", s)
        final = m[-1] if m else ""

    # Compose r1 response: (optional) reasoning text + tags
    think = reasoning
    if think and not think.endswith((" ", "\n")):
        think += " "
    return f"{think}</think><answer> {final.strip()} </answer>"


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

    def __getitem__(self, i) -> Tuple[str, str]:
        r = self.rows[i]

        # Case A: mined EI rows already in r1 format
        #   {"prompt": "<r1_zero_prompt...<think>", "response": "... </think><answer> ... </answer>"}
        if "prompt" in r and "response" in r:
            return r["prompt"], r["response"]

        # Case B: raw GSM/MATH rows -> build r1 on the fly
        q = r.get("question") or r.get("problem") or ""
        a = r.get("answer") or r.get("solution") or r.get("reference") or ""

        if not q or not a:
            # Graceful no-op (won't crash collate)
            return "", ""

        prompt = r1_zero_prompt(q)               # ends with "...Assistant: <think>"
        answer = gsm_to_r1(a)                    # "... </think><answer> final </answer>"
        return prompt, answer


def build_collate(tokenizer):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def collate(batch):
        prompts, responses = zip(*batch)
        tok = run_tokenize_prompt_and_output(list(prompts), list(responses), tokenizer)
        input_ids = tok["input_ids"]
        if isinstance(input_ids, list):
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [t for t in input_ids], batch_first=True, padding_value=pad_id
            )
        attention_mask = (input_ids != pad_id).long()
        return {
            "input_ids": input_ids,
            "labels": tok["labels"],  # [B, T], -100 where ignored
            "response_mask": tok["response_mask"],  # [B, T], 1 on response tokens
            "attention_mask": attention_mask,
        }

    return collate


# -------------------- simple eval formatting helpers (for prompt construction elsewhere) --------------------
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


# -------------------- async eval launcher (separate GPU) --------------------
def ensure_eval_tmp(val_path: str) -> Tuple[str, str]:
    """Dump prompts/refs once to .eval_tmp/ so eval script can reuse them."""
    tmp_dir = Path(".eval_tmp");
    tmp_dir.mkdir(exist_ok=True)
    p_file = tmp_dir / "prompts.jsonl"
    r_file = tmp_dir / "refs.jsonl"
    if not p_file.exists() or not r_file.exists():
        prompts, refs = [], []
        with open(val_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                q = obj.get("question") or obj.get("problem") or ""
                r = obj.get("solution") or obj.get("answer") or obj.get("reference") or ""
                if q and r:
                    prompts.append(r1_zero_prompt(q))
                    refs.append(r)
        with p_file.open("w", encoding="utf-8") as f:
            for p in prompts: f.write(json.dumps(p) + "\n")
        with r_file.open("w", encoding="utf-8") as f:
            for r in refs: f.write(json.dumps(r) + "\n")
    return str(p_file), str(r_file)


def launch_eval_wandb(
        artifact_name: str,
        out_path: str,
        prompts_path: str,
        refs_path: str,
        eval_gpu: str = "1",
        seed: int = 42,
        max_tokens: int = 256,
        project: str = "alignment-sft-math",
        entity: str = None,
):
    """Fire-and-forget eval process pinned to a specific GPU."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(eval_gpu)
    cmd = [
        sys.executable, "-m", "cs336_alignment.eval_wandb",
        "--artifact", artifact_name,
        "--prompts", prompts_path,
        "--refs", refs_path,
        "--out", out_path,
        "--seed", str(seed),
        "--max_tokens", str(max_tokens),
    ]
    # keep project/entity context through normal W&B config (eval_wandb uses wandb.init)
    if project: env["WANDB_PROJECT"] = project
    if entity:  env["WANDB_ENTITY"] = entity
    subprocess.Popen(cmd, env=env)


# -------------------- training --------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, required=True)
    ap.add_argument("--sft_path", type=str, required=True)
    ap.add_argument("--val_path", type=str, required=True)

    # dataset sizing: one of {128,256,512,1024,0(full)}
    ap.add_argument("--dataset_size", type=int, default=0, help="0=full, else number of examples")

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)

    # checkpointing / eval cadence
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=400)
    ap.add_argument("--eval_gpu", type=str, default="1")
    ap.add_argument("--max_eval_tokens", type=int, default=256)

    # W&B
    ap.add_argument("--project", type=str, default="alignment-sft-math")
    ap.add_argument("--entity", type=str, default=None)
    ap.add_argument("--run_name", type=str, default="qwen2p5-math-1.5B-sft")
    ap.add_argument("--group", type=str, default=None)
    ap.add_argument("--notes", type=str, default=None)
    ap.add_argument("--tags", nargs="*", default=None)

    # disk hygiene
    ap.add_argument("--keep_local_checkpoints", action="store_true",
                    help="Keep local ckpt dirs after logging artifact. Default: delete to save disk.")
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device0 = "cuda:0" if torch.cuda.is_available() else "cpu"

    # --- W&B
    wandb.init(project=args.project, entity=args.entity, name=args.run_name,
               group=args.group, notes=args.notes, tags=args.tags,
               config=vars(args))
    wandb.define_metric("train/step")
    wandb.define_metric("train/*", step_metric="train/step")

    # --- tokenizer & model
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        args.model_id, trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
    ).to(device0)
    policy.train()

    # --- data
    train_ds = SFTJsonl(args.sft_path)
    q, a = train_ds[0]
    print(q)  # should end with "...Assistant: <think>"
    print(a)  # should have "...</think><answer> ... </answer>"
    if args.dataset_size and args.dataset_size > 0:
        train_ds.rows = train_ds.rows[:args.dataset_size]
    collate = build_collate(tok)
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        drop_last=False, collate_fn=collate, num_workers=4, pin_memory=True, persistent_workers=True
    )

    # --- optim & sched
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr,
                            fused=True if torch.cuda.is_available() else False)
    # simple linear warmup: 3% of max_steps
    sched = get_linear_schedule_with_warmup(opt, int(args.max_steps * 0.03), args.max_steps)

    # --- ensure eval prompts/refs exist (reused by all evals)
    prompts_path, refs_path = ensure_eval_tmp(args.val_path)

    # --- training loop
    step = 0
    micro = 0
    running = 0.0

    save_root = Path("checkpoints");
    save_root.mkdir(exist_ok=True)
    artifact_name = "qwen2p5-math-sft"

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        for batch in loader:
            for k in ("input_ids", "labels", "response_mask", "attention_mask"):
                batch[k] = batch[k].to(device0, non_blocking=True)

            # compute per-token log-probs via your helper
            out = run_get_response_log_probs(
                model=policy,
                input_ids=batch["input_ids"],
                labels=batch["labels"],
                return_token_entropy=False,  # keep it light
                # if your implementation supports attention_mask / pad_token_id, add them here
                # attention_mask=batch["attention_mask"], pad_token_id=tok.pad_token_id,
            )
            logp = out["log_probs"]  # [B, T]
            if (batch["labels"] == -100).any():
                logp = logp.masked_fill(batch["labels"].eq(-100), 0.0)

            loss, meta = run_sft_microbatch_train_step(
                policy_log_probs=logp,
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

                wandb.log({
                    "train/step": step,
                    "train/loss": running,
                    "train/lr": sched.get_last_lr()[0],
                })
                print(f"[epoch {epoch} | step {step}] loss={running:.4f} lr={sched.get_last_lr()[0]:.2e}")
                running = 0.0

                # --- SAVE + ARTIFACT every save_every
                if args.save_every and (step % args.save_every == 0):
                    ckpt_dir = save_root / f"qwen2p5-math-sft-step{step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    policy.save_pretrained(ckpt_dir)
                    tok.save_pretrained(ckpt_dir)
                
                    # record "latest" for EI mining
                    _write_last(save_root, ckpt_dir)
                
                    # push to W&B (optional but nice)
                    art = wandb.Artifact(artifact_name, type="model", metadata={"step": step})
                    art.add_dir(str(ckpt_dir))
                    wandb.log_artifact(art, aliases=[f"step-{step}", "latest"])
                
                    # keep only the most recent local checkpoint (tune keep_n if you want more)
                    _prune_old_checkpoints(save_root, keep_n=1)

                # --- ASYNC EVAL every eval_every (reads the W&B artifact; NO training stall)
                if args.eval_every and (step % args.eval_every == 0):
                    alias = f"step-{step}"
                    art_fullname = f"{wandb.run.entity or args.entity}/{args.project}/{artifact_name}:{alias}"
                    out_path = f"eval_logs/{alias}.jsonl"
                    Path("eval_logs").mkdir(exist_ok=True)
                    launch_eval_wandb(
                        artifact_name=art_fullname,
                        out_path=out_path,
                        prompts_path=prompts_path,
                        refs_path=refs_path,
                        eval_gpu=args.eval_gpu,
                        seed=args.seed,
                        max_tokens=args.max_eval_tokens,
                        project=args.project,
                        entity=(wandb.run.entity or args.entity),
                    )

                if step >= args.max_steps:
                    break
        if step >= args.max_steps:
            break

    print("Training finished.")
    wandb.finish()
        # always save a final ckpt
    final_dir = save_root / (f"qwen2p5-math-sft-step{step}" if step > 0 else "qwen2p5-math-sft-final")
    final_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    _write_last(save_root, final_dir)
    
    art = wandb.Artifact(artifact_name, type="model", metadata={"step": step})
    art.add_dir(str(final_dir))
    wandb.log_artifact(art, aliases=[f"step-{step}", "latest"])
    
    # optional: still prune (keeps only the final one)
    _prune_old_checkpoints(save_root, keep_n=1)

if __name__ == "__main__":
    main()