# cs336_alignment/eval_once.py
import argparse, json, os, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams
from vllm.model_executor import set_random_seed as vllm_set_random_seed
from cs336_alignment.eval_vllm import evaluate_vllm
from cs336_alignment.train_sft_math import default_reward_fn

LOCK_PATH = Path(".eval_tmp/eval.lock")

def main():
    # take the lock (idempotent)
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.touch(exist_ok=True)

    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--model_id", required=True)
        ap.add_argument("--prompts", required=True)
        ap.add_argument("--refs", required=True)
        ap.add_argument("--meta", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--seed", type=int, default=42)
        ap.add_argument("--max_tokens", type=int, default=256)
        args = ap.parse_args()

        # Helpful logs + safer MP mode
        print(f"[eval_once] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        vllm_set_random_seed(args.seed)
        # Slightly lower utilization to avoid OOM during concurrent starts
        llm = LLM(
            model=args.model_id,
            dtype="bfloat16",
            enable_prefix_caching=True,
            gpu_memory_utilization=0.80,
            trust_remote_code=True,
            tensor_parallel_size=1,
            # enforce_eager=True,   # uncomment if graph capture is flaky
        )

        with open(args.prompts, "r", encoding="utf-8") as f:
            prompts = [json.loads(l) for l in f]
        with open(args.refs, "r", encoding="utf-8") as f:
            refs = [json.loads(l) for l in f]
        with open(args.meta, "r", encoding="utf-8") as f:
            meta = [json.loads(l) for l in f]

        samp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)

        # Your signature: (llm, reward_fn, prompts, references, meta, samp, out_path)
        evaluate_vllm(llm, default_reward_fn, prompts, refs, meta, samp, args.out)

    except Exception as e:
        print(f"[eval_once] ERROR: {e}", file=sys.stderr)
        raise
    finally:
        # Always release the lock
        try: LOCK_PATH.unlink(missing_ok=True)
        except Exception: pass

if __name__ == "__main__":
    main()