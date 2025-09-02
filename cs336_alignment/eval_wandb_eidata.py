# cs336_alignment/eval_wandb_eidata.py
import os, time, json, argparse, tempfile, random
from pathlib import Path
import wandb
from vllm import LLM, SamplingParams
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def extract_gold(s: str) -> str:
    s = str(s).strip()
    if "####" in s:
        return s.split("####")[-1].strip().splitlines()[0]
    return s

def main():
    ap = argparse.ArgumentParser()
    # model source
    ap.add_argument("--artifact", type=str, default=None,
                    help="W&B artifact like entity/proj/qwen2p5-math-sft:step-200 or :latest")
    ap.add_argument("--model_id", type=str, default=None,
                    help="Local HF model path (e.g., models/Qwen2.5-Math-1.5B)")
    # data & outputs
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--refs",    required=True)
    ap.add_argument("--out",     required=True, help="per-candidate log jsonl")
    ap.add_argument("--out_sft", required=True, help="mined SFT jsonl (prompt/response)")
    # mining hyperparams
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--Db", type=int, required=True)
    ap.add_argument("--sample_mode", default="random", choices=["random","first","shard"])
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--min_tokens", type=int, default=4)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--poll_secs", type=int, default=30)
    args = ap.parse_args()

    # ensure dirs
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_sft).parent.mkdir(parents=True, exist_ok=True)

    run = wandb.init(
        project=os.getenv("WANDB_PROJECT", "alignment-sft-math"),
        entity=os.getenv("WANDB_ENTITY") or None,
        job_type="mine",
        name=f"mine-step{args.step}",
        reinit=True,
        config=vars(args),
    )
    wandb.define_metric("step")
    wandb.define_metric("eval/*", step_metric="step")

    # resolve model path
    if args.artifact:
        api = wandb.Api()
        art = None
        while art is None:
            try:
                art = api.artifact(args.artifact)
            except Exception:
                print(f"[mine] waiting for artifact {args.artifact} ...")
                time.sleep(args.poll_secs)
        tmp = tempfile.mkdtemp(prefix="wb-art-")
        ckpt_path = art.download(root=tmp)
        print(f"[mine] using artifact model at: {ckpt_path}")
    elif args.model_id:
        ckpt_path = args.model_id
        print(f"[mine] using local model_id: {ckpt_path}")
    else:
        raise ValueError("Provide either --artifact or --model_id")

    # load full train prompts/refs (strings per line)
    with open(args.prompts, "r", encoding="utf-8") as f:
        all_prompts = [json.loads(l) for l in f]
    with open(args.refs, "r", encoding="utf-8") as f:
        all_refs = [json.loads(l) for l in f]
    assert len(all_prompts) == len(all_refs)
    N_total = len(all_prompts)

    # subsample Db
    rng = random.Random(args.seed + args.step)
    if args.sample_mode == "random":
        idxs = rng.sample(range(N_total), k=min(args.Db, N_total))
    elif args.sample_mode == "first":
        idxs = list(range(min(args.Db, N_total)))
    else:
        shard_size = (N_total + args.num_shards - 1) // args.num_shards
        start = args.shard_idx * shard_size
        end = min(start + shard_size, N_total)
        shard = list(range(start, end))
        idxs = shard[:min(args.Db, len(shard))]

    prompts = [all_prompts[i] for i in idxs]
    refs    = [all_refs[i]    for i in idxs]
    N = len(prompts)
    print(f"[mine] selected {N} questions (Db) from {N_total}")

    # vLLM on current GPU (pin with CUDA_VISIBLE_DEVICES outside)
    llm = LLM(
        model=ckpt_path,
        dtype="bfloat16",
        trust_remote_code=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.40,
        max_num_seqs=1,
    )
    samp = SamplingParams(
        temperature=args.temperature,
        top_p=1.0,
        max_tokens=args.max_tokens,
        min_tokens=args.min_tokens,
        n=args.G,
        seed=args.seed,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )

    kept = 0
    outs = llm.generate(prompts, samp)
    with open(args.out_sft, "w", encoding="utf-8") as f_sft, \
         open(args.out, "w", encoding="utf-8") as f_log:
        for i, (p, o, r) in enumerate(zip(prompts, outs, refs)):
            gt = extract_gold(r)
            for j, cand in enumerate(o.outputs):
                g = cand.text
                m = r1_zero_reward_fn(g, gt)
                f_log.write(json.dumps(
                    {"idx": i, "cand": j, "prompt": p, "generation": g, "reference": r, "gold": gt, "metrics": m},
                    ensure_ascii=False
                ) + "\n")
                if float(m.get("reward", 0.0)) == 1.0:
                    f_sft.write(json.dumps({"prompt": p, "response": g}, ensure_ascii=False) + "\n")
                    kept += 1

    accept_rate = kept / max(1, N * args.G)
    wandb.log({
        "step": args.step,
        "eval/n_questions": N,
        "eval/samples_per_q": args.G,
        "eval/mined_kept": kept,
        "eval/accept_rate": accept_rate,
    })
    print(f"[mine] Db={N} G={args.G} kept={kept} accept_rate={accept_rate:.3f} -> {args.out_sft}")
    wandb.finish()

if __name__ == "__main__":
    main()