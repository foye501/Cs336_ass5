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
# learner.py
import torch, torch.multiprocessing as mp
from torch.utils.data import DataLoader
import os, sys, json, argparse, shutil, tempfile, subprocess, time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import random
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup

import wandb
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
# H100-friendly knobs
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

# ---- your implemented helpers ----
from tests.adapters import (
    run_tokenize_prompt_and_output,
    run_grpo_microbatch_train_step,
    run_get_response_log_probs,
    run_compute_policy_gradient_loss,
    run_masked_mean,
    run_compute_group_normalized_rewards
)

import re
def extract_gold(s: str) -> str:
    s = str(s).strip()
    if "####" in s:
        return s.split("####")[-1].strip().splitlines()[0]
    return s

import re

def gold_from_r1(s: str) -> str:
    s = str(s)
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", s, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    # fall back to your old behavior (for raw GSM-like refs)
    return extract_gold(s)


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
        answer = gold_from_r1(a)                    # "... </think><answer> final </answer>"
        return prompt, answer


#


# -------------------- simple eval formatting helpers (for prompt construction elsewhere) --------------------
def r1_zero_prompt(q: str) -> str:
    return (
        "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
        "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
        "The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> tags.\n"
        f"User: {q}\nAssistant: <think>"
    )


def load_prompts_refs_from_sft_jsonl(path: str, max_n: int | None = None) -> Tuple[List[str], List[str]]:
    ds = SFTJsonl(path)
    prompts, refs = [], []
    for i in range(len(ds)):
        p, r = ds[i]           # your __getitem__ returns (prompt, response/ref)
        if p and r:
            prompts.append(p)
            refs.append(r)
            if max_n and len(prompts) >= max_n:
                break
    return prompts, refs

# ---- one-time detection + extractor ----
_EXTRACT_CHOSEN = None  # will hold a function once detected

def _detect_logprob_extractor(cand):
    """
    Inspect one step of cand.logprobs and return a fast extractor function.
    Assumes vLLM SamplingParams(logprobs=1 or >0).
    """
    # Take the first step as probe
    probe_step = cand.logprobs[0]
    probe_tid  = list(cand.token_ids)[0]

    # Case A: dict-like {token_id: value}
    if isinstance(probe_step, dict):
        val = probe_step.get(probe_tid, None)
        # (A1) values are floats/ints
        if isinstance(val, (float, int)):
            def extract(c):
                out = []
                for tid, lp_step in zip(list(c.token_ids), c.logprobs):
                    out.append(float(lp_step[tid]))
                return out
            return extract
        # (A2) values are objects with .logprob
        if hasattr(val, "logprob"):
            def extract(c):
                out = []
                for tid, lp_step in zip(list(c.token_ids), c.logprobs):
                    out.append(float(lp_step[tid].logprob))
                return out
            return extract
        # (A3) rare: values are objects with .value
        if hasattr(val, "value"):
            def extract(c):
                out = []
                for tid, lp_step in zip(list(c.token_ids), c.logprobs):
                    out.append(float(lp_step[tid].value))
                return out
            return extract

    # Case B: iterable of TokenLogprob-like objects with .token_id / .logprob
    if isinstance(probe_step, (list, tuple)):
        elem = probe_step[0]
        # expect .token_id & .logprob
        if hasattr(elem, "token_id") and hasattr(elem, "logprob"):
            def extract(c):
                out = []
                for tid, lp_step in zip(list(c.token_ids), c.logprobs):
                    # find the chosen token among candidates
                    chosen = None
                    for t in lp_step:
                        if t.token_id == tid:
                            chosen = t
                            break
                    if chosen is None:
                        # fallback: top-1
                        chosen = lp_step[0]
                    out.append(float(chosen.logprob))
                return out
            return extract
        # variant: .value instead of .logprob
        if hasattr(elem, "value"):
            def extract(c):
                out = []
                for tid, lp_step in zip(list(c.token_ids), c.logprobs):
                    chosen = None
                    for t in lp_step:
                        if getattr(t, "token_id", None) == tid:
                            chosen = t
                            break
                    if chosen is None:
                        chosen = lp_step[0]
                    out.append(float(chosen.value))
                return out
            return extract

    # If none matched, raise with a tiny debug print
    raise RuntimeError(
        f"Unrecognized cand.logprobs format: type(probe_step)={type(probe_step)} "
        f"sample={probe_step}"
    )

def chosen_logprobs_from_cand(cand):
    global _EXTRACT_CHOSEN
    # print(_EXTRACT_CHOSEN)
    if _EXTRACT_CHOSEN is None:
        _EXTRACT_CHOSEN = _detect_logprob_extractor(cand)
        # optional: print once so you know which branch was chosen
        print(f"[actor] chosen extractor: {_EXTRACT_CHOSEN.__name__ if hasattr(_EXTRACT_CHOSEN,'__name__') else 'lambda'}")
    return _EXTRACT_CHOSEN(cand)

def atomic_save_pretrained(model, tokenizer, out_dir: str):
    import tempfile, os, shutil
    tmp = tempfile.mkdtemp(prefix="ckpt-tmp-")
    model.save_pretrained(tmp, safe_serialization=True)
    tokenizer.save_pretrained(tmp)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)
    return out_dir
# actor.py
import torch, torch.multiprocessing as mp
from vllm import LLM, SamplingParams

def actor_proc(data_q: mp.Queue, ctrl_q: mp.Queue,
               ckpt_path: str, prompts: list[str], refs: list[str],
               seed: int, G: int = 4, actor_cuda_id: int = 0) -> None:
    import os, torch
    os.environ["CUDA_VISIBLE_DEVICES"] = str(actor_cuda_id)  # isolate this proc to one GPU
    torch.cuda.set_device(0)  # index 0 relative to the new visibility
    
    def make_llm(path):
        from vllm import LLM, SamplingParams
        llm = LLM(model=path, dtype="bfloat16", gpu_memory_utilization=0.7,
                  trust_remote_code=True, enable_prefix_caching=True,
                  tensor_parallel_size=1)
        samp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1024,min_tokens=4,
                              n=G, seed=seed, stop=["</answer>"],
                              include_stop_str_in_output=True, logprobs=1)
        return llm, samp, llm.get_tokenizer()

    llm, samp, tok = make_llm(ckpt_path)
    while True:
        # --- roll out a chunk with current snapshot ---
        idxs = random.sample(range(len(prompts)), k=256)
        chunk_prompts = [prompts[i] for i in idxs]
        chunk_refs    = [refs[i]    for i in idxs]

        outs = llm.generate(chunk_prompts, samp)

        # … build rewards/advantages as you already do, then:
        rollout_texts = []
        repeated_gts = []
        # Build rollout dicts per candidate
        for o, prompt,r in zip(outs, chunk_prompts,chunk_refs ):
            gt = gold_from_r1(r)
    
            for cand in o.outputs:
                repeated_gts.append(gt)
                rollout_texts.append(cand.text)
    
        ad,rewards, _ = run_compute_group_normalized_rewards(
                    r1_zero_reward_fn,
                rollout_texts,
                repeated_gts,
                G,
                1e-8,
                normalize_by_std=True
                )
        K = G
        print("[actor] sample text:", rollout_texts[0][:180], flush=True)
        print("[actor] sample gt:", repeated_gts[0], flush=True)
        for i in range(0, len(rewards), K):
            grp = rewards[i:i+K]
            mu = sum(grp)/K
            sd = (sum((x-mu)*(x-mu) for x in grp)/K) ** 0.5
            print(f"[actor] grp={i//K} mean={mu:.3f} std={sd:.3f}", flush=True)
        flat_idx = 0
        for o, p, r in zip(outs, chunk_prompts, chunk_refs):
            prompt_ids = tok.encode(p, add_special_tokens=False)
            for cand in o.outputs:
                gen_ids = list(cand.token_ids)
                # chosen logprobs per generated token
                gen_lps = chosen_logprobs_from_cand(cand)
    
                input_ids   = prompt_ids + gen_ids
                attn_mask   = [1] * len(input_ids)
                action_mask = [0] * len(prompt_ids) + [1] * len(gen_ids)
    
                old_lp_tok  = [0.0] * len(prompt_ids) + gen_lps
    
                A = ad[flat_idx].item()
                R = rewards[flat_idx].item()
                flat_idx += 1
    
                batch = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask, 
                    "action_mask": action_mask, 
                    "old_logp_tok": old_lp_tok, 
                    "advantages":    A,     # scalar per sample
                    "raw_reward":    R,    # optional for logging
                    "resp_len": int(len(gen_ids)), 
                    "finish_reason": int(getattr(cand, "finish_reason", "stop") == "stop"),
    
                }
                data_q.put(batch)       # <-- send to learner

            # tell learner this rollout is done
        data_q.put({"type": "rollouts_done"})

        # --- wait for learner instruction ---
        msg = ctrl_q.get()                     # blocks here
        if msg.get("type") == "reload" and msg.get("path"):
            new_path = msg["path"]
            import gc
            del llm; gc.collect(); torch.cuda.empty_cache()
            llm, samp, tok = make_llm(new_path)
            continue
        elif msg.get("type") == "stop":
            break
   

    # q.put(None)  # poison pill: no more data




def collate_pad(batch_list, pad_id: int):
    # batch_list: list[dict[str, 1D tensors with varying length]]
    keys = batch_list[0].keys()
    out = {}
    # pad sequence-like fields; scalar stays as-is
    def to_tensor_list(name, dtype):
        return [torch.tensor(b[name], dtype=dtype) for b in batch_list]
        
    def pad_stack_tensors(seqs, pad_val):
        T = max(x.numel() for x in seqs)
        out = torch.full((len(seqs), T), pad_val, dtype=seqs[0].dtype)
        for i, x in enumerate(seqs):
            out[i, :x.numel()] = x
        return out

    input_ids      = to_tensor_list("input_ids",      torch.long)
    attention_mask = to_tensor_list("attention_mask", torch.long)
    action_mask    = to_tensor_list("action_mask",    torch.long)
    old_logp_tok   = to_tensor_list("old_logp_tok",   torch.float32)

    out = {}
    out["input_ids"]      = pad_stack_tensors(input_ids,      pad_id)
    out["attention_mask"] = pad_stack_tensors(attention_mask, 0)
    out["action_mask"]    = pad_stack_tensors(action_mask,    0)
    out["old_logp_tok"]   = pad_stack_tensors(old_logp_tok,   0.0)

    out["advantages"]     = torch.tensor([b["advantages"]    for b in batch_list], dtype=torch.float32)
    out["rewards"]        = torch.tensor([b["raw_reward"]    for b in batch_list], dtype=torch.float32)
    out["resp_len"]       = torch.tensor([b["resp_len"]      for b in batch_list], dtype=torch.int32)
    out["finish_reason"]  = torch.tensor([b["finish_reason"] for b in batch_list], dtype=torch.int8)
    return out

import math, random, os, traceback, time

def learner_proc(
    data_q, ctrl_q, model, tokenizer, device="cuda:1",
    clip_eps=0.2, lr=1e-5, accum_steps=2, max_batch=128,
    eval_prompts=None, eval_refs=None, eval_every=200,
    refresh_every=4, norm_mode="masked_mean",
    epochs_per_rollout=1,          # <-- NEW: how many epochs over same buffer
    wb_kwargs=None,
    max_steps=50                   # <-- keep your 50 for broad; use 200 for focused
):
    wandb.init(**wb_kwargs, settings=wandb.Settings(init_timeout=300))
    start_time = time.time()

    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    PAD = tokenizer.pad_token_id or 0
    step_in_accum = 0
    opt_steps = 0
    since_refresh = 0

    while opt_steps < max_steps:
        # --------- 1) RECEIVE ONE ROLLOUT BUFFER ----------
        buf_all = []
        while True:
            item = data_q.get()
            if isinstance(item, dict) and item.get("type") == "rollouts_done":
                break
            buf_all.append(item)

        if not buf_all:
            # No samples received this cycle; let actor continue with same snapshot
            ctrl_q.put({"type": "reload", "path": None, "step": opt_steps})
            continue

        N = len(buf_all)  # ≈ rollout_batch_size * group_size

        # --------- 2) OFF-POLICY REUSE: EPOCHS OVER SAME BUFFER ----------
        for ep in range(epochs_per_rollout):
            random.shuffle(buf_all)
            for i in range(0, N, max_batch):
                minib = buf_all[i:i+max_batch]

                step_in_accum = train_(
                    minib, model, opt, device, PAD, clip_eps,
                    accum_steps, step_in_accum, norm_mode
                )

                # On accumulation boundary: one optimizer step happened
                if step_in_accum % accum_steps == 0:
                    opt_steps += 1
                    since_refresh += 1
                    wandb.log({
                        "trainer/opt_steps": opt_steps,
                        "time/elapsed_min": (time.time() - start_time) / 60.0
                    })
                    maybe_eval(model, tokenizer, device, eval_prompts, eval_refs, eval_every, opt_steps)
                    if opt_steps >= max_steps:
                        break
            if opt_steps >= max_steps:
                break

        # --------- 3) SNAPSHOT / CONTROL (AFTER EPOCHS) ----------
        if since_refresh >= refresh_every:
            out_dir = f"checkpoints/step_{opt_steps:06d}"
            os.makedirs("checkpoints", exist_ok=True)
            atomic_save_pretrained(model, tokenizer, out_dir)
            ctrl_q.put({"type": "reload", "path": out_dir, "step": opt_steps})
            since_refresh = 0
        else:
            # Actor keeps same snapshot but will generate NEW rollouts
            ctrl_q.put({"type": "reload", "path": None, "step": opt_steps})

    # --------- FINAL SAVE / EVAL / TEARDOWN ----------
    try:
        out_dir = f"checkpoints/step_{opt_steps:06d}"
        os.makedirs("checkpoints", exist_ok=True)
        atomic_save_pretrained(model, tokenizer, out_dir)
        if (eval_prompts is not None) and (opt_steps % eval_every != 0):
            r = eval_once(model, tokenizer, device, eval_prompts, eval_refs)
            wandb.log({"eval/reward_avg": r, "trainer/opt_steps": opt_steps})
    except Exception as e:
        print("[learner] crashed:", repr(e), flush=True)
        traceback.print_exc()
        try:
            ctrl_q.put({"type": "stop", "step": opt_steps, "error": str(e)})
        except Exception:
            pass
        return
    finally:
        try:
            ctrl_q.put({"type":"stop", "step": opt_steps, "note": "finally"})
        except Exception:
            pass

    ctrl_q.put({"type": "stop", "step": opt_steps})
    return
    
def train_(samples, model, opt, device, PAD, clip_eps,accum_steps,step_in_accum,norm_mode):
    # Make a mini-batch (pad on CPU)
    batch = collate_pad(samples, PAD)

    # Move to learner GPU (async since pinned)
    mb = {k: v.to(device, non_blocking=True) for k, v in batch.items()}


    out = model(input_ids=mb["input_ids"],attention_mask=mb["attention_mask"])
    logits = out.logits                            # [B,T,V]
    logprobs = logits.log_softmax(-1)

    # Next-token logp at each position
    next_ids = mb["input_ids"][:,1:]
    lp_next  = torch.gather(logprobs[:, :-1, :], -1, next_ids.unsqueeze(-1)).squeeze(-1)
    pad = torch.zeros(lp_next.size(0), 1, device=device, dtype=lp_next.dtype)
    lp_tok = torch.cat([pad, lp_next], dim=1)
    use_const = (norm_mode != "masked_mean")
    const_factor = 1024 if use_const else None
    grpo_loss, meta = run_grpo_microbatch_train_step(
                    lp_tok,
                mb["action_mask"].to(lp_tok.dtype)  ,
                accum_steps,
                "grpo_clip",
                mb["rewards"],
                mb["advantages"].unsqueeze(1),
        mb["old_logp_tok"],
                cliprange=0.2,
                constant_normalize_factor=const_factor
                    )
    step_in_accum += 1
    with torch.no_grad():
        tok_loss = run_masked_mean(-lp_tok, mb["action_mask"]).mean()  # not used for training; just a proxy
        wandb.log({
            "train/grpo_loss": grpo_loss.item(),
            "train/adv_mean": mb["advantages"].mean().item(),
            "train/reward_mean": mb["rewards"].mean().item(),
            "train/resp_len_mean": mb["resp_len"].float().mean().item(),
            "train/stop_rate": mb["finish_reason"].float().mean().item(),
             "norm/mode": 0 if norm_mode=="masked_mean" else 1,  
        }, commit=True)

    if step_in_accum % accum_steps == 0:
        def grad_l2(model):
            norms = []
            for p in model.parameters():
                if p.grad is not None:
                    norms.append(p.grad.detach().norm(2))
            return torch.norm(torch.stack(norms), 2) if norms else torch.tensor(0.0, device=next(model.parameters()).device)
        
        pre_clip = float(grad_l2(model))
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        wandb.log({"train/grad_norm_raw": pre_clip, "train/grad_norm": float(total_norm)})
        opt.step()
        opt.zero_grad(set_to_none=True)
        wandb.log({"trainer/opt_steps": (step_in_accum // accum_steps)}, commit=True)

    return step_in_accum


@torch.inference_mode()
def eval_batched(
    model,
    tokenizer,
    device: str,
    prompts: List[str],
    refs: List[str],
    batch_size: int = 64,
    max_tokens: int = 256,
    stop_str: str = "</answer>",
    cap: int = 1280,
):
    model.eval()
    N = min(len(prompts), len(refs), cap)
    total = 0.0
    n = 0

    # sane pad
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    assert pad_id is not None, "Tokenizer needs a pad or eos token id."

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch_prompts = prompts[start:end]
        batch_refs    = refs[start:end]

        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        # Greedy decode for eval; you can set temperature/top_p if needed
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,  # harmless if None
        )

        # slice out only the newly generated tokens per row
        new_tokens = []
        for i in range(gen_ids.size(0)):
            new_tokens.append(gen_ids[i, input_ids.size(1):])

        # decode + grade
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=False)

        for text, ref in zip(texts, batch_refs):
            # Optional: truncate at stop_str if present (makes grading cleaner)
            if stop_str in text:
                text = text.split(stop_str, 1)[0] + stop_str

            m = r1_zero_reward_fn(text, extract_gold(ref))
            # If you want all-or-nothing: both correct -> 1 else 0:
            # r = float(m["format_reward"] * m["answer_reward"])
            # If you switched to shaped reward (0.5 + 0.5), just use:
            r = float(m["reward"])

            total += r
            n += 1

    model.train()
    return total / max(1, n)
    
@torch.no_grad()
def eval_once(model, tokenizer, device, prompts, refs, max_tokens=1024):
    return eval_batched(
        model, tokenizer, device, prompts, refs,
        batch_size=64, max_tokens=max_tokens, cap=1280
    )

def maybe_eval(model, tokenizer, device, eval_prompts, eval_refs, eval_every, opt_steps):
    if (eval_prompts is None) or (opt_steps % eval_every != 0):
        return
    try:
        r = eval_once(model, tokenizer, device, eval_prompts, eval_refs)
        wandb.log({"eval/answer_reward": r, "trainer/opt_steps": opt_steps})
    except Exception as e:
        wandb.log({"eval/error": 1})
        print("[eval] failed:", e)

#

def main():
    import os
    mp.set_start_method("spawn", force=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"  # both visible to the parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--norm_mode",
        type=str,
        choices=["masked_mean", "constant"],
        default="masked_mean",
        help="Normalization mode for loss reduction."
    )
    parser.add_argument("--epochs_per_rollout", type=int, default=1,
                    help="How many epochs to train over each rollout buffer (off-policy reuse).")
    parser.add_argument("--accumulate_step", type=int, default=64,)
    args = parser.parse_args()
    lr = args.lr
    q = mp.Queue(maxsize=512)
    ctrl_q = mp.Queue(maxsize=16)  # new
    
    cfg = dict(
        
        accum_steps=args.accumulate_step,
        max_batch=4,
        clip_eps=0.2,
        eval_every=8,   # <-- eval cadence (optimizer steps)
        eval_samples=1280, # number of prompts to eval
        group_size=4,     # G (n in SamplingParams)
        refresh_step=8,
        norm_mode=args.norm_mode,
        epochs_per_rollout=args.epochs_per_rollout,
    )

    wandb.init(project="GRPO_base_line_norm_off_policy", entity="wdongyao-um",
           config=cfg, job_type="train")
    wandb.define_metric("trainer/opt_steps")  # the x-axis
    wandb.define_metric("train/*", step_metric="trainer/opt_steps")
    wandb.define_metric("eval/answer_reward", step_metric="trainer/opt_steps", summary="max")
    
    # (optional) also log LR into config/summary for sweep tables
    wandb.config.update({"lr": lr}, allow_val_change=True)
    wandb.run.summary["lr"] = lr

    run = wandb.run
    wb_kwargs_learner = dict(
        project=run.project,
        entity=run.entity,
        group=run.id,      # optional: group child runs under the parent id
        job_type="learner" # helpful label
    )
    ckpt = "models/Qwen2.5-Math-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True,padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token  # common for decoder-only

    model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    # load your train/eval prompts & refs (strings)
    train_prompts, train_refs =load_prompts_refs_from_sft_jsonl("data/gsm8k/train.jsonl")
    eval_prompts, eval_refs =load_prompts_refs_from_sft_jsonl("data/gsm8k/test.jsonl")
    # eval_prompts  = [...]   # held-out
    # eval_refs     = [...]

    # Spawn processes
    p_actor = mp.Process(
        target=actor_proc,
        args=(q, ctrl_q, ckpt, train_prompts, train_refs, 42, cfg["group_size"], 0),  # pass ctrl_q
    )
    p_learner = mp.Process(
        target=learner_proc,
        kwargs={
            "data_q": q,
            "ctrl_q": ctrl_q,
            "model": model,
            "tokenizer": tokenizer,
            "device": "cuda:1",
            "clip_eps": 0.2 if "clip_eps" not in cfg else cfg["clip_eps"],
            "lr": lr,
            "accum_steps": cfg["accum_steps"],
            "max_batch": cfg["max_batch"],
            "eval_prompts": eval_prompts,
            "eval_refs": eval_refs,
            "eval_every": cfg["eval_every"],
            "refresh_every": cfg["refresh_step"],
            "norm_mode": cfg["norm_mode"],
            "epochs_per_rollout": cfg["epochs_per_rollout"],  # <-- NEW
            "wb_kwargs": wb_kwargs_learner,
            "max_steps": 50,  # or 200 for focused sweep
            },
        )
    p_actor.start(); p_learner.start()
    p_learner.join()
    if p_learner.exitcode != 0:
        print(f"[main] learner exitcode={p_learner.exitcode}; terminating actor.")
        p_actor.terminate()
    else:
        # learner signaled stop; actor should receive it and exit
        p_actor.join(timeout=60)
        if p_actor.is_alive():
            print("[main] actor stuck; terminating.")
            p_actor.terminate()
    wandb.finish()

if __name__ == "__main__":
    main()