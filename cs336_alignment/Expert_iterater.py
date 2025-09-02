# scripts/Expert_iterater.py  (aka run_ei_loop.py)
import os, time, subprocess, argparse, pathlib, tempfile
from wandb import Api

def sh(cmd, env=None):
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd, env=env or os.environ.copy())

def wait_for_artifact(full_name, poll_secs=20, timeout=1800):
    api = Api()
    t0 = time.time()
    while True:
        try:
            api.artifact(full_name); return
        except Exception:
            if time.time() - t0 > timeout:
                raise RuntimeError(f"Timed out waiting for {full_name}")
            time.sleep(poll_secs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="alignment-sft-math")
    ap.add_argument("--entity", default=None)

    ap.add_argument("--prompts", required=True)   # TRAIN prompts (r1_zero)
    ap.add_argument("--refs",    required=True)   # TRAIN refs (raw with ####)
    ap.add_argument("--val_path", default="data/gsm8k/test.jsonl")  # raw VAL jsonl

    ap.add_argument("--start_model_id", default="models/Qwen2.5-Math-1.5B",
                    help="Base model for EI step 1 mining")
    ap.add_argument("--start_artifact", required=True,
                    help="ENTITY/PROJECT/qwen2p5-math-sft:latest (used from step 2 onward)")

    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--Db", type=int, default=1024)
    ap.add_argument("--sample_mode", default="random", choices=["random","first","shard"])
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_tokens", type=int, default=256)

    ap.add_argument("--eval_gpu", default="1")
    ap.add_argument("--train_gpu", default="0")
    args = ap.parse_args()

    pathlib.Path("ei_runs").mkdir(exist_ok=True)

    # what miners will use after step 1
    latest_name = f"{args.entity}/{args.project}/qwen2p5-math-sft:latest"

    for k in range(1, args.iters + 1):
        mined_sft = os.path.abspath(f"ei_runs/ei{k}_mined.jsonl")
        mine_log  = os.path.abspath(f"ei_runs/ei{k}_mine_log.jsonl")

        # ---- Mine on GPU1 ----
        env_eval = os.environ.copy()
        env_eval["CUDA_VISIBLE_DEVICES"] = args.eval_gpu
        env_eval["WANDB_PROJECT"] = args.project
        if args.entity: env_eval["WANDB_ENTITY"] = args.entity

        mine_cmd = [
            "python", "-m", "cs336_alignment.eval_wandb_eidata",
            "--prompts",  args.prompts,
            "--refs",     args.refs,
            "--out",      mine_log,
            "--out_sft",  mined_sft,
            "--step",     str(k),
            "--Db",       str(args.Db),
            "--sample_mode", args.sample_mode,
            "--shard_idx",   str(args.shard_idx),
            "--num_shards",  str(args.num_shards),
            "--G",        str(args.G),
            "--temperature", str(args.temperature),
            "--max_tokens", str(args.max_tokens),
            "--min_tokens", "4",
        ]
        if k == 1:
            mine_cmd += ["--model_id", args.start_model_id]     # base model for step 1
        else:
            mine_cmd += ["--artifact", latest_name]             # latest artifact thereafter

        sh(mine_cmd, env=env_eval)

        # guard: ensure mined file exists and non-empty
        if not os.path.exists(mined_sft):
            raise RuntimeError(f"[EI] mining did not produce {mined_sft}. See log: {mine_log}")
        if os.path.getsize(mined_sft) == 0:
            print(f"[EI] WARNING: {mined_sft} is empty (kept=0). Skipping SFT for step {k}.")
            continue

        # ---- SFT update on GPU0 ----
        env_train = os.environ.copy()
        env_train["CUDA_VISIBLE_DEVICES"] = args.train_gpu
        env_train["WANDB_PROJECT"] = args.project
        if args.entity: env_train["WANDB_ENTITY"] = args.entity

        sh([
            "python", "-m", "cs336_alignment.train_in_format",
            "--model_id", args.start_model_id,     # (trainer runs its own loop; no artifact download needed)
            "--sft_path", mined_sft,
            "--val_path", args.val_path,           # raw val set; trainer builds .eval_tmp/*
            "--project",  args.project,
            "--entity",   args.entity or "",
            "--run_name", f"ei_step{k}_sft",
            "--group",    "expert_iteration",
            "--dataset_size", "0",
            "--batch_size", "4",
            "--grad_accum", "8",
            "--lr", "2e-5",
            "--epochs", "1",
            "--save_every", "200",
            "--eval_every", "400",
            "--eval_gpu", args.eval_gpu,
        ], env=env_train)

        # wait for trainer to push :latest, then next step will mine from it
        wait_for_artifact(latest_name)

if __name__ == "__main__":
    main()