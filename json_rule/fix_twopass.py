"""Redo two_pass rows that failed with a context-length error (2nd call asked for 16000 output tokens on top of a long
first-pass solution). Writes corrected rows to results/<config>_twopass_fix.jsonl; grade.py lets these override."""
import asyncio, json, sys
from run import call, CONFIGS, BASE_SYSTEM, TWO_PASS_PROMPT
cfg = sys.argv[1]; model, think = CONFIGS[cfg]
rows = [json.loads(l) for l in open(f"results/{cfg}.jsonl")]
base = {r["id"]: r for r in rows if r["arm"] == "base"}
bad = [r for r in rows if r["arm"] == "two_pass" and r["finish"] == "error"]
async def main():
    out = open(f"results/{cfg}_twopass_fix.jsonl", "a")
    async def one(r):
        res = await call(model, False, BASE_SYSTEM, TWO_PASS_PROMPT.format(solution=base[r["id"]]["text"]), max_tokens=1024)
        r = {**r, **res, "fixed": True}; out.write(json.dumps(r) + "\n"); out.flush()
    await asyncio.gather(*[one(r) for r in bad]); print(f"fixed {len(bad)} rows for {cfg}")
asyncio.run(main())
