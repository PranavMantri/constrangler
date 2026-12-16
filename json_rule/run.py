"""Runner for our E2 (math). Resumable: results append to results/<tag>.jsonl.

usage: python run.py --config mini_off --arms base,json_answer_only --n 50 --seed 0
"""
import argparse, asyncio, json, os, random, time
from pathlib import Path
from datasets import load_dataset
from openai import AsyncOpenAI
from arms import ARMS, SCHEMAS, BASE_SYSTEM, MATH_TASK, TWO_PASS_PROMPT

CONFIGS = {
    # name: (served model name, thinking on?)
    "q35_off": ("Qwen/Qwen3.5-35B-A3B", False),
    "q35_on": ("Qwen/Qwen3.5-35B-A3B", True),
    "q4b_off": ("Qwen/Qwen3.5-4B", False),
    "q4b_on": ("Qwen/Qwen3.5-4B", True),
}
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 16000))
BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
assert "openai.com" not in BASE_URL
client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY", timeout=1800)
THINK_RE = __import__("re").compile(r"<think>(.*?)</think>", __import__("re").S)


def load_items(n, seed, min_level):
    d = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = [x for x in d if x["level"] >= min_level]
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


async def call(model, think, system, user, schema=None, schema_name="out", seed=0, max_tokens=None):
    # Qwen recommended sampling: thinking 0.6/0.95, non-thinking 0.7/0.8
    kw = dict(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
              max_tokens=max_tokens or MAX_TOKENS, temperature=0.6 if think else 0.7, top_p=0.95 if think else 0.8, seed=seed,
              extra_body={"chat_template_kwargs": {"enable_thinking": bool(think)}, "top_k": 20})
    if schema is not None:
        kw["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
    for attempt in range(6):
        try:
            t = time.time()
            r = await client.chat.completions.create(**kw)
            u = r.usage
            det = getattr(u, "completion_tokens_details", None)
            msg = r.choices[0].message
            text = msg.content or ""
            thinking = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
            m = THINK_RE.search(text)
            if m:  # server without a reasoning parser: split it ourselves
                thinking, text = m.group(1), THINK_RE.sub("", text).strip()
            elif "</think>" in text:
                thinking, text = text.split("</think>", 1)
            return {
                "text": text,
                "thinking_words": len(thinking.split()),
                "finish": r.choices[0].finish_reason,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "reasoning_tokens": (det.reasoning_tokens if det else 0) or 0,  # usually 0 on vLLM; use thinking_words
                "latency": time.time() - t,
            }
        except Exception as e:  # rate limits / transient
            err = repr(e)
            if "400" in err and "rate" not in err.lower():
                return {"text": "", "finish": "error", "error": err, "thinking_words": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
            await asyncio.sleep(2 ** attempt + random.random())
    return {"text": "", "finish": "error", "error": err, "thinking_words": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_level", type=int, default=3)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    model, think = CONFIGS[a.config]
    arms = a.arms.split(",")
    if "two_pass" in arms and "base" not in arms:
        arms = ["base"] + arms
    items = load_items(a.n, a.seed, a.min_level)
    out = Path("results") / f"{a.tag or a.config}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {}
    if out.exists():
        for line in out.open():
            r = json.loads(line)
            done[(r["arm"], r["id"])] = r
    sem = asyncio.Semaphore(a.conc)
    lock = asyncio.Lock()
    fh = out.open("a")

    async def write(rec):
        async with lock:
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            done[(rec["arm"], rec["id"])] = rec

    async def one(arm, it):
        if (arm, it["unique_id"]) in done:
            return
        async with sem:
            rec = {"config": a.config, "model": model, "think": think, "arm": arm, "id": it["unique_id"],
                   "level": it["level"], "subject": it["subject"], "gold": it["answer"]}
            if arm == "two_pass":
                while ("base", it["unique_id"]) not in done:
                    await asyncio.sleep(1)
                b = done[("base", it["unique_id"])]
                # 2nd pass: same model with no thinking (cheap formatter)
                r = await call(model, False, BASE_SYSTEM, TWO_PASS_PROMPT.format(solution=b["text"]), max_tokens=1024)
                r["first_pass_completion_tokens"] = b["completion_tokens"]
                r["first_pass_thinking_words"] = b["thinking_words"]
            else:
                system = BASE_SYSTEM + " " + ARMS[arm]
                r = await call(model, think, system, MATH_TASK.format(problem=it["problem"]), SCHEMAS.get(arm), seed=a.seed)
            rec.update(r)
            await write(rec)

    # base first so two_pass can reuse it
    # interleave: item-major order with shuffled arms, so a time cap leaves balanced, paired data across arms
    rng = random.Random(a.seed)
    order = []
    for it in items:
        aa = arms[:]; rng.shuffle(aa)
        order += [(arm, it) for arm in aa]
    tasks = [one(arm, it) for arm, it in order]
    await asyncio.gather(*tasks)
    fh.close()
    print(f"wrote {out} ({sum(1 for _ in out.open())} rows)")


if __name__ == "__main__":
    asyncio.run(main())
