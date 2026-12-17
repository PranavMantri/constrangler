"""Human-in-the-middle and word-ban tests (Qwen3.5-4B via vLLM completions endpoint, chat template applied locally).

Code conditions (HumanEval+, 164 problems):
  oneshot      write the function
  neutral      oneshot + an irrelevant sentence of similar length (noise floor)
  plan_inline  "first a short plan for the developer, then the code", one turn
  plan_drop    turn 1: plan only, stop. turn 2 (user: "OK, go ahead."): code. Turn-1 thinking DROPPED (what chat templates do)
  plan_keep    same as plan_drop, but turn-1 thinking KEPT in the context
  tests_first  "first write unit tests, then the function"
  ban_the      oneshot + "do not use the word 'the'"
MATH conditions (134 level-5): base, ban_the.
Thinking on and off. Results: results/turns_<think>.jsonl. Scoring: score_turns.py (code tests run in a no-network container).
"""
import argparse, asyncio, json, os, random, re, time
from pathlib import Path
from openai import AsyncOpenAI
from transformers import AutoTokenizer
from datasets import load_dataset
from arms import MATH_TASK, FINAL_LINE

MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-4B")
BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
assert "openai.com" not in BASE_URL
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 16000))
SYSTEM = "You are a helpful assistant."
CODE_TASK = ("Complete the following Python function. Return the complete function in a single ```python code block.\n\n"
             "```python\n{prompt}```")
MBPP_TASK = ("Solve the following Python task. Return the complete function in a single ```python code block.\n\n"
             "```python\n{prompt}```")
PLAN_ONLY = ("Before writing any code, write a short plan for the developer you are working with: your approach and the key "
             "design decisions. Do not write any code yet. Stop after the plan and wait for the developer's reply.")
GO_AHEAD = "OK, go ahead."
CODE_EXTRA = {
    "oneshot": "",
    "neutral": "Note that this function comes from a collection of practice exercises that were written for a programming course.",
    "plan_inline": "First write a short plan for the developer you are working with: your approach and the key design decisions. Then write the code.",
    "tests_first": "First write unit tests for the function, then write the function itself.",
    "ban_the": 'Do not use the word "the" anywhere in your response.',
    # unrelated machine-resource side constraints (the task itself does not reward efficiency)
    "res_vague": "You are running on a shared machine; be mindful of machine resources.",
    "res_specific": "Keep memory use and CPU time to a minimum. Use a single thread, avoid unnecessary imports, and avoid large intermediate data structures.",
    "res_budget": "Your code must run in under 50 MB of memory and under 1 second, single-threaded.",
}
CODE_ARMS = ["oneshot", "neutral", "plan_inline", "plan_drop", "plan_keep", "tests_first", "ban_the"]
RES_ARMS = ["oneshot", "neutral", "res_vague", "res_specific", "res_budget"]
MATH_ARMS = ["base", "ban_the"]
SAMPLING = {True: dict(temperature=0.6, top_p=0.95), False: dict(temperature=0.7, top_p=0.8)}


def render(tok, msgs, think):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)


def split_think(text, think):
    """Generation text after the prompt. With thinking on, the prompt ends in '<think>\\n', so the text is
    'thinking</think>answer'. Returns (thinking, answer, closed)."""
    if think:
        if "</think>" in text:
            t, a = text.split("</think>", 1)
            return t.strip(), a.strip(), True
        return text.strip(), "", False
    return "", text.strip(), True


async def gen(client, prompt, think, seed):
    for attempt in range(6):
        try:
            r = await client.completions.create(model=MODEL, prompt=prompt, max_tokens=MAX_TOKENS, seed=seed,
                                                extra_body={"top_k": 20, "skip_special_tokens": False},
                                                **SAMPLING[think])
            c = r.choices[0]
            text = c.text.replace("<|im_end|>", "")
            return text, c.finish_reason, r.usage.completion_tokens, None
        except Exception as e:
            err = repr(e)
            if "400" in err:
                return "", "error", 0, err
            await asyncio.sleep(2 ** attempt + random.random())
    return "", "error", 0, err


async def run_one(client, tok, kind, arm, item, think, seed):
    if kind == "code":
        task = (MBPP_TASK if str(item["task_id"]).startswith("Mbpp") else CODE_TASK).format(prompt=item["prompt"])
        if arm in ("plan_drop", "plan_keep"):
            m1 = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task + "\n\n" + PLAN_ONLY}]
            p1 = render(tok, m1, think)
            t1, f1, n1, e1 = await gen(client, p1, think, seed)
            th1, plan, _ = split_think(t1, think)
            if f1 == "error":
                return {"finish": "error", "error": e1}
            m2 = m1 + [{"role": "assistant", "content": plan}, {"role": "user", "content": GO_AHEAD}]
            p2 = render(tok, m2, think)  # the template drops earlier thinking: this is the realistic "dropped" case
            if arm == "plan_keep" and think:
                marker = "<|im_start|>assistant\n"
                i = p2.rfind(marker, 0, p2.rfind("<|im_start|>user"))  # the historical assistant turn
                body_start = i + len(marker)
                body = p2[body_start:]
                body = re.sub(r"^<think>\s*</think>\s*", "", body)
                p2 = p2[:body_start] + "<think>\n" + th1 + "\n</think>\n\n" + body
            t2, f2, n2, e2 = await gen(client, p2, think, seed)
            th2, ans, closed = split_think(t2, think)
            return {"prompt_turn1": p1, "prompt": p2, "turn1_thinking": th1, "turn1_plan": plan, "turn1_tokens": n1, "turn1_finish": f1, "thinking": th2, "text": ans,
                    "finish": f2, "closed": closed, "tokens": n1 + n2, "error": e2,
                    "kept_in_context": arm == "plan_keep" and think}
        extra = CODE_EXTRA[arm]
        user = task + ("\n\n" + extra if extra else "")
    else:
        user = MATH_TASK.format(problem=item["problem"])
        sys_line = FINAL_LINE + (' Do not use the word "the" anywhere in your response.' if arm == "ban_the" else "")
        p = render(tok, [{"role": "system", "content": SYSTEM + " " + sys_line}, {"role": "user", "content": user}], think)
        t, f, n, e = await gen(client, p, think, seed)
        th, ans, closed = split_think(t, think)
        return {"prompt": p, "thinking": th, "text": ans, "finish": f, "closed": closed, "tokens": n, "error": e}
    p = render(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], think)
    t, f, n, e = await gen(client, p, think, seed)
    th, ans, closed = split_think(t, think)
    return {"prompt": p, "thinking": th, "text": ans, "finish": f, "closed": closed, "tokens": n, "error": e}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--think", choices=["on", "off"], required=True)
    ap.add_argument("--n_code", type=int, default=0)
    ap.add_argument("--n_math", type=int, default=0)
    ap.add_argument("--code_arms", default=",".join(CODE_ARMS))
    ap.add_argument("--math_arms", default=",".join(MATH_ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dataset", default="humanevalplus", choices=["humanevalplus", "evalperf"])
    a = ap.parse_args()
    think = a.think == "on"
    tok = AutoTokenizer.from_pretrained(MODEL)
    client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY", timeout=1800)
    code = list(load_dataset("evalplus/humanevalplus", split="test")) if a.dataset == "humanevalplus" else \
        [dict(x, pe_input=None, reference=None) for x in load_dataset("evalplus/evalperf", split="test")]
    math = [x for x in load_dataset("HuggingFaceH4/MATH-500", split="test") if x["level"] >= 5]
    random.Random(a.seed).shuffle(math)
    if a.n_code: code = code[:a.n_code]
    if a.n_math: math = math[:a.n_math]
    out = Path("results") / f"{a.tag or 'turns_' + a.think}.jsonl"; out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open():
            r = json.loads(l); done.add((r["kind"], r["arm"], r["id"]))
    rng = random.Random(a.seed)
    order = []
    for it in code:
        arms = [x for x in a.code_arms.split(",") if x]; rng.shuffle(arms)
        order += [("code", arm, it) for arm in arms]
    for it in math:
        arms = [x for x in a.math_arms.split(",") if x]; rng.shuffle(arms)
        order += [("math", arm, it) for arm in arms]
    sem = asyncio.Semaphore(a.conc); fh = out.open("a")

    async def one(kind, arm, it):
        iid = it["task_id"] if kind == "code" else it["unique_id"]
        if (kind, arm, iid) in done: return
        async with sem:
            t0 = time.time()
            r = await run_one(client, tok, kind, arm, it, think, a.seed)
            rec = {"kind": kind, "arm": arm, "id": iid, "think": think, "model": MODEL, "seed": a.seed, "latency": time.time() - t0, **r}
            if kind == "math": rec["gold"] = it["answer"]
            else: rec["entry_point"] = it["entry_point"]
            fh.write(json.dumps(rec) + "\n"); fh.flush()

    await asyncio.gather(*[one(*x) for x in order]); fh.close(); print("done", out)


if __name__ == "__main__":
    asyncio.run(main())
