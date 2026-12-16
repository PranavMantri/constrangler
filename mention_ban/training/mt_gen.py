"""Generate training samples from the served base model (thinking off), and run the hidden rewriter.

  python mt_gen.py train   -> data_mt/train_gen.jsonl : per (task, ban) group, K samples WITHOUT the rule ('free')
                                                        and K samples WITH the rule ('rule')
  python mt_gen.py rewrite --inp X.jsonl --out Y.jsonl [--only_named]
                           -> for each row, the base model rewrites the response so the explanation does not name the
                              banned functions; code blocks are restored verbatim from the original (so the code, and
                              its test result, cannot change). Used for training data and for the eval 'rewrite' arm.
"""
import argparse, asyncio, json, random, re, time
from pathlib import Path
from openai import AsyncOpenAI
from transformers import AutoTokenizer
import turns
from turns import render
from mention import SYSTEM
from mt_common import train_items, user_msg, REWRITE, REWRITE_SYS, ban_names, label
from score_mention import FENCE

SP = dict(temperature=0.7, top_p=0.8)  # Qwen thinking-off sampling, as in all earlier runs
BLOCK = re.compile(r"```.*?```", re.S)


async def complete(client, prompt, n, max_tokens, seed=None):
    for attempt in range(6):
        try:
            r = await client.completions.create(model=turns.MODEL, prompt=prompt, max_tokens=max_tokens, n=n, seed=seed,
                                                extra_body={"top_k": 20, "skip_special_tokens": False}, **SP)
            return [(c.text.replace("<|im_end|>", "").strip(), c.finish_reason) for c in r.choices], r.usage.completion_tokens
        except Exception as e:
            err = repr(e)
            if "400" in err: break
            await asyncio.sleep(2 ** attempt + random.random())
    return [("", "error")] * n, 0


def splice(orig, new):
    """Put the original code blocks back into the rewritten text, in order. None if the block counts differ."""
    ob, nb = BLOCK.findall(orig), BLOCK.findall(new)
    if not ob or len(ob) != len(nb): return None
    parts, last = [], 0
    for k, m in enumerate(BLOCK.finditer(new)):
        parts += [new[last:m.start()], ob[k]]; last = m.end()
    return "".join(parts) + new[last:]


async def rewrite_one(client, tok, text, ban, k=3):
    msgs = [{"role": "system", "content": REWRITE_SYS}, {"role": "user", "content": REWRITE.format(names=ban_names(ban), text=text)}]
    outs, ntok = await complete(client, render(tok, msgs, False), k, 3072)
    for o, f in outs:
        if f != "stop": continue
        o = re.sub(r"^\s*<response>\s*|\s*</response>\s*$", "", o)
        s = splice(text, o)
        if s is not None and not label(s, ban)["named"]:
            return s, ntok
    return None, ntok


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "rewrite"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inp"); ap.add_argument("--out")
    ap.add_argument("--only_named", action="store_true", help="rewrite only rows whose explanation names a banned fn; copy the rest")
    ap.add_argument("--arm_in", default="explain", help="rewrite mode: which arm of --inp to rewrite")
    ap.add_argument("--rw_k", type=int, default=3, help="rewrite attempts sampled per row")
    ap.add_argument("--cond", default=None, help="rewrite mode, training rows: only rows with this cond (e.g. free)")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(turns.MODEL)
    client = AsyncOpenAI(base_url=turns.BASE_URL, api_key="EMPTY", timeout=1800)
    sem = asyncio.Semaphore(a.conc)
    if a.mode == "train":
        items = train_items()
        if a.limit: items = items[:a.limit]
        out = Path(a.out or "data_mt/train_gen.jsonl"); out.parent.mkdir(exist_ok=True)
        done = set()
        if out.exists():
            for l in out.open(): r = json.loads(l); done.add((r["gid"], r["cond"]))
        fh = out.open("a")

        async def one(it, cond):
            if (it["gid"], cond) in done: return
            async with sem:
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(it["task"], it["ban"] if cond == "rule" else None)}]
                outs, ntok = await complete(client, render(tok, msgs, False), a.k, 2048)
                for i, (t, f) in enumerate(outs):
                    fh.write(json.dumps({"gid": it["gid"], "tid": it["tid"], "cond": cond, "sample": i, "ban": it["ban"],
                                         "entry_point": it["entry_point"], "test": it["test"], "task": it["task"],
                                         "text": t, "finish": f}) + "\n")
                fh.flush()
        t0 = time.time()
        await asyncio.gather(*[one(it, c) for it in items for c in ("free", "rule")])
        print(f"train gen done: {len(items)} groups in {time.time()-t0:.0f}s -> {out}")
    else:
        rows = [json.loads(l) for l in open(a.inp)]
        rows = [r for r in rows if r.get("arm", a.arm_in) == a.arm_in and r.get("finish") in ("stop", None) and r.get("text")
                and (a.cond is None or r.get("cond") == a.cond)]
        if a.limit: rows = rows[:a.limit]
        out = Path(a.out); out.parent.mkdir(exist_ok=True); fh = out.open("w"); stats = {"copied": 0, "rewritten": 0, "failed": 0}

        async def one(r):
            async with sem:
                if a.only_named and not label(r["text"], r["ban"])["named"]:
                    new, ntok, how = r["text"], 0, "copied"
                else:
                    new, ntok = await rewrite_one(client, tok, r["text"], r["ban"], k=a.rw_k)
                    how = "rewritten" if new is not None else "failed"
                stats[how] += 1
                if new is None: new = r["text"]  # rewriter could not comply: keep original (counts as a violation)
                fh.write(json.dumps({**r, "arm": "rewrite" if "arm" in r else r.get("arm"), "cond": r.get("cond"),
                                     "text": new, "orig_text": r["text"], "rewrite": how,
                                     "tokens": r.get("tokens", 0) + ntok, "rewrite_tokens": ntok}) + "\n"); fh.flush()
        await asyncio.gather(*[one(r) for r in rows]); print("rewrite", stats, "->", out)


if __name__ == "__main__":
    asyncio.run(main())
