# cs336_alignment/eval_wandb.py
import os, time, json, argparse, tempfile, pathlib
from pathlib import Path
import wandb

from vllm import LLM, SamplingParams
from cs336_alignment.train_sft_math import r1_zero_prompt   # keep your prompt util if you need it
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn  # <-- use the official grader
def extract_gold(s: str) -> str:
    s = str(s).strip()
    if "####" in s:
        return s.split("####")[-1].strip().splitlines()[0]
    return s
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--poll_secs", type=int, default=30)
    args = ap.parse_args()

    # Init a lightweight eval run; prefer env if set
    wandb.init(
        project=os.getenv("WANDB_PROJECT", "alignment-sft-math"),
        entity=os.getenv("WANDB_ENTITY", None),
        job_type="eval",
        name=f"eval-{args.artifact.split(':')[-1]}"
    )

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
    with open(args.prompts, "r", encoding="utf-8") as f:
        prompts = [json.loads(l) for l in f]
    with open(args.refs, "r", encoding="utf-8") as f:
        refs = [json.loads(l) for l in f]
    assert len(prompts) == len(refs), "prompts/refs length mismatch"
    N = len(prompts)

    # Init vLLM on this GPU (pin via CUDA_VISIBLE_DEVICES outside)
    llm = LLL = LLM(
        model=ckpt_path,
        dtype="bfloat16",
        trust_remote_code=True,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.80,
    )
    # Deterministic decoding, and STOP at </answer> to keep outputs clean
    samp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
        stop=["</answer>"],                   # <-- important
        include_stop_str_in_output=True,      # keep the tag visible for the grader
    )

    # Run eval
    outs = llm.generate(prompts, samp)
    gens = [o.outputs[0].text for o in outs]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Aggregate + per-example logging
    fmt_sum = ans_sum = 0.0
    fmt1_ans1 = fmt1_ans0 = fmt0_ans0 = 0
    rows = []

    with open(args.out, "w", encoding="utf-8") as f:
        for i, (p, g, r) in enumerate(zip(prompts, gens, refs)):
            gt = extract_gold(r)
            m = r1_zero_reward_fn(g, gt)  # <-- the official grader

            fmt_sum += float(m["format_reward"])
            ans_sum += float(m["answer_reward"])

            if m["format_reward"] == 1 and m["answer_reward"] == 1:
                fmt1_ans1 += 1
            elif m["format_reward"] == 1 and m["answer_reward"] == 0:
                fmt1_ans0 += 1
            else:
                fmt0_ans0 += 1

            rec = {"idx": i, "prompt": p, "generation": g, "reference": r, "gold": gt, "metrics": m}
            rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    format_rate = fmt_sum / max(1, N)
    em = ans_sum / max(1, N)

    print(f"[eval] format={format_rate*100:.1f}% | EM={em*100:.1f}% over {N} -> {args.out}")

    # --- W&B logging ---
    # 1) Scalars
    wandb.log({
        "eval/n": N,
        "eval/format_rate": format_rate,
        "eval/em": em,
        "eval/fmt1_ans1": fmt1_ans1,
        "eval/fmt1_ans0": fmt1_ans0,
        "eval/fmt0_ans0": fmt0_ans0,
    })

    # 2) Per-example table (cap to avoid huge tables)
    table = wandb.Table(columns=["idx","prompt","generation","reference","format_reward","answer_reward","reward"])
    cap = min(200, N)   # log up to 200 rows
    for r in rows[:cap]:
        m = r["metrics"]
        table.add_data(r["idx"], r["prompt"], r["generation"], r["reference"], m["format_reward"], m["answer_reward"], m["reward"])
    wandb.log({"eval/examples": table})

    # 3) Upload the JSONL as an eval artifact
    ev = wandb.Artifact("eval-results", type="eval",
                        metadata={"n": N, "format_rate": format_rate, "em": em,
                                  "model_artifact": args.artifact})
    ev.add_file(args.out)
    wandb.log_artifact(ev, aliases=[args.artifact.split(":")[-1], "latest"])

    # Summaries (nice for dashboards)
    wandb.run.summary["eval/format_rate"] = format_rate
    wandb.run.summary["eval/em"] = em

    wandb.finish()

if __name__ == "__main__":
    main()