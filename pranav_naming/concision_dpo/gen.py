"""Generate samples with vLLM (offline). Two modes:
  train : K samples per training problem, each problem under one randomly assigned rule -> data/train_samples.jsonl
  eval  : 1 sample per (eval problem, rule) for a given model -> results/eval_<tag>.jsonl (math + HumanEval+)
usage:
  python gen.py train --model Qwen/Qwen3.5-4B --n_gsm 1500 --n_math 1500 --k 8
  python gen.py eval  --model Qwen/Qwen3.5-4B --tag base
  python gen.py eval  --model ./merged --tag dpo
"""
import argparse, json, random, time
from pathlib import Path
from common import *

TRAIN_RULES = ["concise", "25", "50", "100", "200"]
EVAL_RULES = ["none", "concise", "10", "25", "50", "100", "200"]
CODE_RULES = ["none", "concise", "50", "100"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--n_gsm", type=int, default=1500)
    ap.add_argument("--n_math", type=int, default=1500)
    ap.add_argument("--n_eval_gsm", type=int, default=300)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: only this many problems")
    ap.add_argument("--max_model_len", type=int, default=4096)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    llm = LLM(a.model, tokenizer=a.tokenizer or a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.85,
              seed=a.seed, limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    sp = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=a.max_tokens, seed=None)
    rng = random.Random(a.seed)
    jobs = []  # (record, prompt)
    if a.mode == "train":
        probs = train_problems(a.n_gsm, a.n_math, a.seed)
        if a.limit: probs = probs[:a.limit]
        for p in probs:
            rule = rng.choice(TRAIN_RULES)
            jobs.append(({**p, "rule": rule}, render(tok, math_messages(p["problem"], rule))))
        params = SamplingParams(n=a.k, **sp)
        out = Path("data/train_samples.jsonl")
    else:
        probs = eval_problems(a.n_eval_gsm)
        if a.limit: probs = probs[:a.limit]
        for p in probs:
            for rule in EVAL_RULES:
                jobs.append(({**p, "rule": rule, "kind": "math"}, render(tok, math_messages(p["problem"], rule))))
        he = list(load_dataset("evalplus/humanevalplus", split="test"))
        if a.limit: he = he[:max(1, a.limit // 4)]
        for x in he:
            for rule in CODE_RULES:
                jobs.append(({"id": x["task_id"], "src": "humanevalplus", "kind": "code", "entry_point": x["entry_point"],
                              "rule": rule}, render(tok, code_messages(x["prompt"], rule))))
        params = SamplingParams(n=1, **sp)
        out = Path(f"results/eval_{a.tag}.jsonl")
    out.parent.mkdir(exist_ok=True)
    t0 = time.time()
    res = llm.generate([j[1] for j in jobs], params)
    with out.open("w") as fh:
        for (rec, prompt), r in zip(jobs, res):
            for i, o in enumerate(r.outputs):
                text = o.text
                row = {**rec, "sample": i, "text": text, "finish": o.finish_reason, "tokens": len(o.token_ids),
                       "words": n_words(text), "model": a.model, "tag": a.tag}
                if rec.get("kind", "math") == "math":
                    row["pred"] = extract(text); row["ok"] = correct(row["pred"], rec["gold"])
                fh.write(json.dumps(row) + "\n")
    print(f"wrote {out} ({len(jobs)} prompts) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
