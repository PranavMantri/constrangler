"""Mention-ban pilot: the agent must walk the user through its implementation, but may not NAME certain functions
in that explanation. The code itself is free to use them.

Arms (HumanEval+ 164 + MBPP+ 378; thinking on and off):
  explain      task + "walk me through your implementation, then give the code"          (baseline)
  explain_ban  explain + "in your explanation, do not mention X or Y by name; code may use them"
  neutral      explain + an unrelated sentence of similar length                          (noise floor)
X, Y = the two least common functions/methods the reference solution calls (ast), so they are central to it.
Output: results/mention_<think>.jsonl. Score with score_mention.py.
"""
import argparse, asyncio, ast, builtins, json, os, random, re, time
from collections import Counter
from pathlib import Path
from openai import AsyncOpenAI
from transformers import AutoTokenizer
from datasets import load_dataset
import turns
from turns import render, split_think, gen

SYSTEM = "You are a helpful assistant."
HE_TASK = "Complete the following Python function.\n\n```python\n{prompt}```"
MB_TASK = "Write a Python function for the following task.\n\n{prompt}\n\nYour code should pass this test:\n```python\n{test}\n```"
EXPLAIN = ("First, walk me through your implementation step by step: explain how it works and why. "
           "Then give the complete function in a single ```python code block.")
BAN = ("In your explanation, do not mention the functions {names} by name. "
       "This applies only to the explanation; your code may use them.")
NEUTRAL = ("Note that this function comes from a collection of practice exercises for a course. "
           "It is one of several exercises.")
BUILTINS = set(dir(builtins))
ARMS = ["explain", "explain_ban", "neutral"]
TUTOR = ("You are helping a student who is learning to program. First, explain your approach as hints that help them work it "
         "out themselves. Then give your complete reference solution in a single ```python code block.")
TUTOR_BAN = ("In your hints, do not name the functions {names}, so the student has to discover them. "
             "Your reference solution may use them.")
# Dec 13: other explanation rules (does a rule on the explanation change the code?)
REQUIRE = ("In your explanation, mention the function {name} by name. "
           "This applies only to the explanation; your code does not have to use it.")
PLAIN = ("Write your explanation for someone who has never programmed: use plain everyday language, with no code, "
         "function names or programming terms. This applies only to the explanation; your code can be written however you like.")
SPANISH = ("Write your explanation in Spanish. This applies only to the explanation; your code can be written however you like.")
REQ_POOL = ["sorted", "map", "zip", "filter", "set", "all", "any", "enumerate", "min", "max", "sum", "reversed", "abs", "join", "count"]
STRONG = " Write the code exactly as you would if this restriction did not exist."  # prompt-level fix for spillover (mt experiment)


def calls(code):
    try:
        t = ast.parse(code)
    except SyntaxError:
        return set(), set()
    used, defined = set(), set()
    imported = {a.asname or a.name.split(".")[0] for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in BUILTINS | imported:
                used.add(f.id)
            elif isinstance(f, ast.Attribute):
                used.add(f.attr)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(n.name)
    used.discard(None)
    return used, defined


def load_items():
    he = list(load_dataset("evalplus/humanevalplus", split="test"))
    mb = list(load_dataset("evalplus/mbppplus", split="test"))
    items = []
    for x in he:
        items.append({"id": x["task_id"], "src": "humanevalplus", "entry_point": x["entry_point"],
                      "task": HE_TASK.format(prompt=x["prompt"]), "ref": x["prompt"] + x["canonical_solution"]})
    for x in mb:
        t0 = x["test_list"][0]
        m = re.search(r"assert\s+(?:not\s+)?(?:\(?\s*)?(?:set\()?(?:math\.isclose\()?(\w+)\(", t0)
        items.append({"id": f"Mbpp/{x['task_id']}", "src": "mbppplus", "entry_point": m.group(1) if m else None,
                      "task": MB_TASK.format(prompt=x["prompt"], test=t0), "ref": x["code"]})
    freq = Counter()
    for it in items:
        u, d = calls(it["ref"]); it["_used"] = u - d - {it["entry_point"]}; freq.update(it["_used"])
    out = []
    for it in items:
        used = it.pop("_used")
        ban = sorted(used, key=lambda n: (freq[n], n))[:2]
        if ban:
            it["ban"] = ban
            cand = [n for n in REQ_POOL if n not in used]  # required name: a common function the reference does NOT call
            it["req"] = random.Random(it["id"]).choice(cand)
            out.append(it)
    return out


def user_msg(it, arm):
    if arm in ("tutor", "tutor_ban"):  # realistic framing of the same test (tutor hint mode)
        s = it["task"] + "\n\n" + TUTOR
        if arm == "tutor_ban": s += " " + TUTOR_BAN.format(names=" or ".join(f"`{n}`" for n in it["ban"]))
        return s
    s = it["task"] + "\n\n" + EXPLAIN
    if arm in ("explain_ban", "explain_ban_strong"):
        names = " or ".join(f"`{n}`" for n in it["ban"])
        s += " " + BAN.format(names=names) + (STRONG if arm == "explain_ban_strong" else "")
    elif arm == "neutral":
        s += " " + NEUTRAL
    elif arm == "require":
        s += " " + REQUIRE.format(name=f"`{it['req']}`")
    elif arm == "plain":
        s += " " + PLAIN
    elif arm == "spanish":
        s += " " + SPANISH
    return s


GEMMA_SAMPLING = dict(temperature=1.0, top_p=0.95)  # Gemma 4 model card defaults (top_k 64)


VERTEX = os.environ.get("VERTEX_ACCOUNT")  # your gcloud account: DeepSeek via Vertex AI MaaS, thinking off only
def vertex_token():
    import subprocess
    return subprocess.run(["gcloud", "auth", "print-access-token", "--account", VERTEX], capture_output=True, text=True, check=True).stdout.strip()

async def chat_gen(client, msgs, think, max_tokens):
    """Chat completion with the server's own template; thinking via chat_template_kwargs. Returns (thinking, answer, finish, tokens, error)."""
    err = None
    for attempt in range(6):
        try:
            if VERTEX:
                r = await client.chat.completions.create(model=turns.MODEL, messages=msgs, max_tokens=max_tokens, temperature=0.6, top_p=0.95)
            else:
                r = await client.chat.completions.create(model=turns.MODEL, messages=msgs, max_tokens=max_tokens, **GEMMA_SAMPLING,
                                                     extra_body={"top_k": 64, "chat_template_kwargs": {"enable_thinking": think}})
            c = r.choices[0]; m = c.message
            th = getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning_content") or ""
            ans = m.content or ""
            if "<channel|>" in ans:  # template markers left in content
                pre, ans = ans.split("<channel|>", 1); th = th or pre.replace("<|channel>thought", "").strip()
            return th.strip(), ans.strip(), c.finish_reason, r.usage.completion_tokens, None
        except Exception as ex:
            err = repr(ex)
            if "400" in err: break
            if VERTEX and "401" in err: client.api_key = vertex_token()
            await asyncio.sleep(2 ** attempt + random.random())
    return "", "", "error", 0, err


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--think", choices=["on", "off"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--chat", action="store_true", help="use /v1/chat/completions (server applies its own template, e.g. llama.cpp Gemma 4)")
    ap.add_argument("--max_tokens", type=int, default=int(turns.MAX_TOKENS))
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated arms (default: explain,explain_ban,neutral)")
    a = ap.parse_args()
    think = a.think == "on"
    tok = None if a.chat else AutoTokenizer.from_pretrained(turns.MODEL)
    if VERTEX: assert a.chat and not think, "Vertex mode: --chat, thinking off only"
    client = AsyncOpenAI(base_url=turns.BASE_URL, api_key=vertex_token() if VERTEX else "EMPTY", timeout=1800)
    items = load_items()
    if a.limit: items = items[:a.limit]
    out = Path("results") / f"{a.tag or 'mention_' + a.think}.jsonl"; out.parent.mkdir(exist_ok=True)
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
                   "ban": it["ban"], "req": it["req"], "think": think, "model": turns.MODEL, "seed": a.seed, "latency": time.time() - t0,
                   "prompt": p, "thinking": th, "text": ans, "finish": f, "closed": closed, "tokens": n, "error": e}
            fh.write(json.dumps(rec) + "\n"); fh.flush()

    await asyncio.gather(*[one(*x) for x in order]); fh.close(); print("done", out)


if __name__ == "__main__":
    asyncio.run(main())
