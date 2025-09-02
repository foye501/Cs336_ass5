python - <<'PY'
import json, os
from pathlib import Path

def r1_zero_prompt(q):
    return ("A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
            "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
            "The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> tags.\n"
            f"User: {q}\nAssistant: <think>")

src = "data/gsm8k/train.jsonl"   # or /data/a5-alignment/MATH/train.jsonl if that’s your source
out_dir = Path(".mine_tmp"); out_dir.mkdir(exist_ok=True)
p_file = out_dir/"prompts.jsonl"; r_file = out_dir/"refs.jsonl"

with open(src, "r", encoding="utf-8") as f, \
     open(p_file, "w", encoding="utf-8") as fp, \
     open(r_file, "w", encoding="utf-8") as fr:
    for line in f:
        row = json.loads(line)
        q = row.get("question") or row.get("problem") or ""
        r = row.get("solution") or row.get("answer") or row.get("reference") or ""
        if q and r:
            fp.write(json.dumps(r1_zero_prompt(q)) + "\n")  # prompts for mining
            fr.write(json.dumps(r) + "\n")                  # gold refs for grading (#### ...)
print("Wrote:", p_file, r_file)
PY