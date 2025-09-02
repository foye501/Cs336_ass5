from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from pathlib import Path
from vllm import LLM, SamplingParams
model_name = "models/Qwen2.5-Math-1.5B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

# eval_data = json.load(open("data/gsm8k/test.jsonl"))
test_jsonl = "data/gsm8k/test.jsonl"
out_path = Path("eval_logs/original_model.jsonl")

def r1_zero_prompt(q: str) -> str:
    return (
        "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
        "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
        "The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> tags.\n"
        f"User: {q}\nAssistant: <think>"
    )
llm = LLM(
        model=model_name,
        dtype="bfloat16",
        trust_remote_code=True,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.7,
        )
samp = SamplingParams(
        temperature=1, top_p=1,
        max_tokens=512, seed=42
        )
samp.stop = ["</answer>"]
samp.include_stop_str_in_output = True
with open(test_jsonl, "r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        try:
            ex = json.loads(line)
        except json.JSONDecodeError:
            continue
        
        prompt = r1_zero_prompt(ex["question"])
        ref = ex["answer"]
        
        

        # inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = outs = llm.generate(prompt, samp)
        gens = [o.outputs[0].text for o in outs]
        # gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        # m = strict_metrics(gen_text, ref)
        # fmt_sum += m["format_reward"]
        # em_sum += m["exact_match"]

        fout.write(json.dumps({
            "prompt": prompt,
            "generation": gens,
            "reference": ref,
        }, ensure_ascii=False) + "\n")
