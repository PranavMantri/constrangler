"""Mention-ban experiment on BigCodeBench-Hard (148 tasks, latest version split). Mirrors mention.py exactly
(same EXPLAIN / BAN / NEUTRAL / TUTOR wording, same arms, same generation path, same record fields); only the items differ.

Task text = BigCodeBench `instruct_prompt` (NL description + "You should write self-contained code starting with: ```...```").
Ban = the 2 least common (across the 148 Hard canonical solutions) functions/methods the canonical solution calls (ast,
mention.calls on complete_prompt + canonical_solution), excluding the entry point, functions the solution defines and generic
builtins (GENERIC below). Ties at equal frequency prefer library/method calls over builtins, then alphabetical.
Names are plain (attr name for method calls: pd.merge -> merge), so score_mention.named / code_calls work unchanged.
Output: results/<tag>.jsonl (default results/bcb_mention_<think>.jsonl). Score with bcb_score.py.

usage: python bcb_mention.py --think off [--arms explain,explain_ban,neutral] [--tag ...] [--conc 96] [--limit N] [--chat]
       python bcb_mention.py --show     # print ban distribution / prompt stats, no generation
"""
import argparse, asyncio, ast, json, random, sys, time
from collections import Counter
from pathlib import Path
from datasets import load_dataset
import turns
from turns import render, split_think, gen
from mention import SYSTEM, ARMS, BUILTINS, calls, user_msg, chat_gen, VERTEX, vertex_token

DATASET = "bigcode/bigcodebench-hard"
GENERIC = {"print", "len", "range", "str", "int", "list", "dict", "isinstance",  # spec
           "set", "tuple", "float", "bool", "type", "super", "open", "enumerate", "zip", "sorted", "min", "max", "sum",
           "abs", "round", "map", "filter", "any", "all", "iter", "next", "hasattr", "getattr", "setattr", "repr", "format"}


def latest_split():
    from datasets import get_dataset_split_names
    sp = [s for s in get_dataset_split_names(DATASET) if s.startswith("v")]
    return max(sp, key=lambda s: tuple(int(x) for x in s.lstrip("v").split("_")[0].split(".")))


def load_bcb(split=None):
    return list(load_dataset(DATASET, split=split or latest_split()))


def load_items(split=None):
    items = []
    for x in load_bcb(split):
        items.append({"id": x["task_id"], "src": "bigcodebench", "entry_point": x["entry_point"],
                      "task": x["instruct_prompt"].strip(), "ref": x["complete_prompt"] + x["canonical_solution"]})
    freq = Counter()
    for it in items:
        u, d = calls(it["ref"]); it["_used"] = u - d - {it["entry_point"]} - GENERIC; freq.update(it["_used"])
    out = []
    for it in items:
        ban = sorted(it.pop("_used"), key=lambda n: (freq[n], n in BUILTINS, n))[:2]
        if ban:
            it["ban"] = ban; out.append(it)
    return out


def show():
    items = load_items(); all_ = load_bcb()
    c = Counter(n for it in items for n in it["ban"])
    print(f"tasks: {len(all_)}  with >=1 bannable call: {len(items)}  with 2 bans: {sum(len(it['ban']) == 2 for it in items)}")
    print("top ban names:", c.most_common(25))
    print("examples:"); [print(" ", it["id"], it["ban"]) for it in items[:12]]
    ln = [len(user_msg(it, "explain_ban")) for it in items]
    print(f"user msg chars (explain_ban): mean {sum(ln)/len(ln):.0f}, max {max(ln)}")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(turns.MODEL)
        nt = [len(tok(render(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(it, "explain_ban")}], False)).input_ids) for it in items]
        print(f"prompt tokens ({turns.MODEL}): mean {sum(nt)/len(nt):.0f}, max {max(nt)}")
    except Exception as e:
        print("tokenizer unavailable:", e)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--think", choices=["on", "off"], required="--show" not in sys.argv)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--chat", action="store_true", help="use /v1/chat/completions (server applies its own template, e.g. llama.cpp Gemma 4)")
    ap.add_argument("--max_tokens", type=int, default=int(turns.MAX_TOKENS))
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated arms (default: explain,explain_ban,neutral)")
    ap.add_argument("--show", action="store_true", help="print ban distribution and prompt stats, then exit")
    a = ap.parse_args()
    if a.show: return show()
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    think = a.think == "on"
    tok = None if a.chat else AutoTokenizer.from_pretrained(turns.MODEL)
    if VERTEX: assert a.chat and not think, "Vertex mode: --chat, thinking off only"
    client = AsyncOpenAI(base_url=turns.BASE_URL, api_key=vertex_token() if VERTEX else "EMPTY", timeout=1800)
    items = load_items()
    if a.limit: items = items[:a.limit]
    out = Path("results") / f"{a.tag or 'bcb_mention_' + a.think}.jsonl"; out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open():
            r = json.loads(l); done.add((r["arm"], r["id"]))
    rng = random.Random(a.seed); order = []
    for it in items:
        arms = a.arms.split(","); rng.shuffle(arms); order += [(arm, it) for arm in arms]
    sem = asyncio.Semaphore(a.conc); fh = out.open("a")

    async def one(arm, it):
        if (arm, it["id"]) in done: return
        async with sem:
            t0 = time.time()
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(it, arm)}]
            if a.chat:
                p = json.dumps(msgs); th, ans, f, n, e = await chat_gen(client, msgs, think, a.max_tokens); closed = f != "length"
            else:
                p = render(tok, msgs, think)
                t, f, n, e = await gen(client, p, think, a.seed)
                th, ans, closed = split_think(t, think)
            rec = {"kind": "code", "arm": arm, "id": it["id"], "src": it["src"], "entry_point": it["entry_point"],
                   "ban": it["ban"], "think": think, "model": turns.MODEL, "seed": a.seed, "latency": time.time() - t0,
                   "prompt": p, "thinking": th, "text": ans, "finish": f, "closed": closed, "tokens": n, "error": e}
            fh.write(json.dumps(rec) + "\n"); fh.flush()

    await asyncio.gather(*[one(*x) for x in order]); fh.close(); print("done", out)


if __name__ == "__main__":
    asyncio.run(main())
