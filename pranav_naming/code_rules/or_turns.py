"""Same HumanEval+ side-constraint test as turns.py, but through OpenRouter (free ':free' models only).
Uses chat messages (the provider applies its own chat template), so only single-turn conditions are supported.
Rate-limited (default 18 requests/min) with retry on 429. Writes results/or_<tag>.jsonl in the same row format as
turns.py, so score_turns.py scores it unchanged.

usage: OPENROUTER_API_KEY=... python or_turns.py --model deepseek/deepseek-chat-v3.1:free --think off --n_code 164
"""
import argparse, asyncio, json, os, random, time
from pathlib import Path
from openai import AsyncOpenAI
from datasets import load_dataset
from turns import CODE_TASK, CODE_EXTRA, SYSTEM, RES_ARMS

OR_URL = "https://openrouter.ai/api/v1"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--think", choices=["on", "off"], required=True)
    ap.add_argument("--n_code", type=int, default=0)
    ap.add_argument("--code_arms", default=",".join(RES_ARMS))
    ap.add_argument("--rpm", type=int, default=18)
    ap.add_argument("--max_tokens", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base_url", default=None, help="local OpenAI-compatible server (e.g. llama-server); default OpenRouter")
    ap.add_argument("--system", default=None, help="override system prompt (e.g. '/no_think' for Nemotron)")
    ap.add_argument("--conc", type=int, default=8)
    a = ap.parse_args()
    if a.base_url:
        assert "openai.com" not in a.base_url and "openrouter" not in a.base_url
        client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=1800)
    else:
        assert a.model.endswith(":free"), "only free models (tokens must cost $0)"
        key = os.environ.get("OPENROUTER_API_KEY")
        assert key, "set OPENROUTER_API_KEY"
        client = AsyncOpenAI(base_url=OR_URL, api_key=key, timeout=600)
    think = a.think == "on"
    code = list(load_dataset("evalplus/humanevalplus", split="test"))
    if a.n_code: code = code[:a.n_code]
    out = Path("results") / f"or_{a.tag}.jsonl"; out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open():
            r = json.loads(l)
            if r.get("finish") != "error": done.add((r["arm"], r["id"]))
    rng = random.Random(a.seed); order = []
    for it in code:
        arms = a.code_arms.split(","); rng.shuffle(arms)
        order += [(arm, it) for arm in arms if (arm, it["task_id"]) not in done]
    fh = out.open("a"); interval = 60.0 / a.rpm; next_slot = [time.time()]; lock = asyncio.Lock(); sem = asyncio.Semaphore(a.conc)

    async def slot():
        async with lock:
            wait = next_slot[0] - time.time()
            next_slot[0] = max(next_slot[0], time.time()) + interval
        if wait > 0: await asyncio.sleep(wait)

    async def one(arm, it):
        extra = CODE_EXTRA[arm]
        user = CODE_TASK.format(prompt=it["prompt"]) + ("\n\n" + extra if extra else "")
        msgs = [{"role": "system", "content": a.system if a.system is not None else SYSTEM}, {"role": "user", "content": user}]
        async with sem:
            for attempt in range(8):
                await slot(); t0 = time.time()
                try:
                    r = await client.chat.completions.create(
                        model=a.model, messages=msgs, max_tokens=a.max_tokens, temperature=0.6, seed=a.seed,
                        extra_body=({} if a.base_url else {"reasoning": {"enabled": think}}))
                    m = r.choices[0].message
                    rec = {"kind": "code", "arm": arm, "id": it["task_id"], "think": think, "model": a.model,
                           "entry_point": it["entry_point"], "text": m.content or "",
                           "thinking": getattr(m, "reasoning", None) or "", "finish": r.choices[0].finish_reason,
                           "tokens": r.usage.completion_tokens if r.usage else 0, "latency": time.time() - t0,
                           "provider": getattr(r, "provider", None)}
                    fh.write(json.dumps(rec) + "\n"); fh.flush(); return
                except Exception as e:
                    err = repr(e)
                    if "429" in err or "rate" in err.lower():
                        await asyncio.sleep(min(120, 10 * 2 ** attempt)); continue
                    if attempt >= 3:
                        fh.write(json.dumps({"kind": "code", "arm": arm, "id": it["task_id"], "think": think,
                                             "model": a.model, "entry_point": it["entry_point"], "text": "",
                                             "finish": "error", "error": err, "tokens": 0}) + "\n"); fh.flush(); return
                    await asyncio.sleep(5)

    await asyncio.gather(*[one(arm, it) for arm, it in order]); fh.close(); print("done", out)


if __name__ == "__main__":
    asyncio.run(main())
