# cs336_alignment/eval_wandb.py
import os, time, json, argparse, tempfile
from pathlib import Path
import wandb

from vllm import LLM, SamplingParams
from cs336_alignment.train_sft_math import r1_zero_prompt, default_reward_fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="wdongyao-um/alignment-sft-math/qwen2p5-math-sft:latest")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--poll_secs", type=int, default=30)
    args = ap.parse_args()

    # init a lightweight run (so use_artifact works with project context if you prefer)
    wandb.init(project="alignment-sft-math", entity="wdongyao-um", job_type="eval")

    # Poll for artifact availability
    api = wandb.Api()
    art = None
    while art is None:
        try:
            art = api.artifact(args.artifact)
        except Exception:
            print(f"[eval] Artifact not found yet: {args.artifact}. Retrying in {args.poll_secs}s...")
            time.sleep(args.poll_secs)

    # Download to a temp dir
    tmp = tempfile.mkdtemp(prefix="wb-art-")
    ckpt_path = art.download(root=tmp)   # path with HF files inside
    print(f"[eval] Downloaded artifact to: {ckpt_path}")

    # Load prompts/refs
    prompts = [json.loads(l) for l in open(args.prompts, "r", encoding="utf-8")]
    refs    = [json.loads(l) for l in open(args.refs, "r", encoding="utf-8")]

    # Init vLLM on this GPU (pin via CUDA_VISIBLE_DEVICES outside)
    llm = LLM(model=ckpt_path, dtype="bfloat16", trust_remote_code=True,
              enable_prefix_caching=True, gpu_memory_utilization=0.80)
    samp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
    samp.stop = ["</answer>"]
    samp.include_stop_str_in_output = True

    # Run eval
    outs = llm.generate(prompts, samp)
    gens = [o.outputs[0].text for o in outs]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fmt1_ans1 = fmt1_ans0 = fmt0_ans0 = 0
    em_total = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for p, g, r in zip(prompts, gens, refs):
            m = default_reward_fn(g, r)
            em_total += m["exact_match"]
            if m["format_reward"] == 1 and m["exact_match"] == 1: fmt1_ans1 += 1
            elif m["format_reward"] == 1 and m["exact_match"] == 0: fmt1_ans0 += 1
            else: fmt0_ans0 += 1
            f.write(json.dumps({"prompt": p, "generation": g, "reference": r, "metrics": m}) + "\n")

    n = len(gens)
    acc = em_total / max(1, n)
    print(f"[eval] EM={acc*100:.2f}% over {n}  -> {args.out}")

if __name__ == "__main__":
    main()