"""Thinking budget x output constraint (see PLAN_budget.md).

Budget forcing: generate thinking up to B tokens (stop at </think>). If the budget runs out, append a short
"answer now" note and close the thinking block, then generate the visible answer (max 1024 tokens).
Every call therefore produces an answer; nothing is scored wrong just for being cut off.
Uses the vLLM completions endpoint with the chat template applied locally. Saves the full thinking text.

usage: python budget.py --budgets 1024,2048,4096,8192 --arms base,neutral,json_answer_only,json_answer_first,json_reason_first
Results: results/budget_q4b.jsonl (config field = q4b_b<budget>, so grade.py reports one block per budget).
"""
import argparse, asyncio, json, os, random, time
from pathlib import Path
from openai import AsyncOpenAI
from transformers import AutoTokenizer
from arms import ARMS, BASE_SYSTEM, MATH_TASK
from run import load_items

MODEL = "Qwen/Qwen3.5-4B"
BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
assert "openai.com" not in BASE_URL
FORCE_NOTE = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n"
ANSWER_TOKENS = int(os.environ.get("ANSWER_TOKENS", 4096))
SAMPLING = dict(temperature=0.6, top_p=0.95, extra_body={"top_k": 20})


def build_prompt(tok, arm, problem):
    msgs = [{"role": "system", "content": BASE_SYSTEM + " " + ARMS[arm]},
            {"role": "user", "content": MATH_TASK.format(problem=problem)}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert p.endswith("<think>\n"), p[-50:]
    return p


def answer_prompt(prompt, thinking, forced):
    return prompt + thinking + (FORCE_NOTE if forced else "") + "</think>\n\n"


async def complete(client, prompt, max_tokens, stop=None, seed=0):
    for attempt in range(6):
        try:
            r = await client.completions.create(model=MODEL, prompt=prompt, max_tokens=max_tokens, stop=stop,
                                                seed=seed, **SAMPLING)
            c = r.choices[0]
            return c.text, c.finish_reason, r.usage.completion_tokens, None
        except Exception as e:
            err = repr(e)
            if "400" in err:
                return "", "error", 0, err
            await asyncio.sleep(2 ** attempt + random.random())
    return "", "error", 0, err


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="1024,2048,4096,8192")
    ap.add_argument("--arms", default="base,neutral,json_answer_only,json_answer_first,json_reason_first")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--min_level", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--tag", default="budget_q4b")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY", timeout=1800)
    items = load_items(a.n, a.seed, a.min_level)
    budgets = [int(b) for b in a.budgets.split(",")]
    arms = a.arms.split(",")
    out = Path("results") / f"{a.tag}.jsonl"; out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open():
            r = json.loads(line); done.add((r["budget"], r["arm"], r["id"]))
    rng = random.Random(a.seed)
    order = []
    for b in sorted(budgets):  # small budgets first: a time cap leaves complete curves for them
        for it in items:
            aa = arms[:]; rng.shuffle(aa)
            order += [(b, arm, it) for arm in aa]
    sem = asyncio.Semaphore(a.conc); fh = out.open("a")

    async def one(b, arm, it):
        if (b, arm, it["unique_id"]) in done:
            return
        async with sem:
            t0 = time.time()
            p = build_prompt(tok, arm, it["problem"])
            think, fin1, ntok1, err1 = await complete(client, p, b, stop=["</think>"], seed=a.seed)
            forced = fin1 == "length"
            ans, fin2, ntok2, err2 = ("", "error", 0, err1) if fin1 == "error" else \
                await complete(client, answer_prompt(p, think, forced), ANSWER_TOKENS, seed=a.seed)
            rec = {"config": f"q4b_b{b}", "budget": b, "model": MODEL, "arm": arm, "id": it["unique_id"],
                   "level": it["level"], "subject": it["subject"], "gold": it["answer"],
                   "thinking": think, "thinking_tokens": ntok1, "forced": forced, "thinking_words": len(think.split()),
                   "text": ans, "answer_tokens": ntok2, "finish": fin2, "error": err2,
                   "prompt_tokens": 0, "completion_tokens": ntok1 + ntok2, "reasoning_tokens": ntok1,
                   "latency": time.time() - t0}
            fh.write(json.dumps(rec) + "\n"); fh.flush()

    await asyncio.gather(*[one(*x) for x in order])
    fh.close(); print("done", out)


if __name__ == "__main__":
    asyncio.run(main())
