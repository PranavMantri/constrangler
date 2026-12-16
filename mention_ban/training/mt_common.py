"""Shared pieces for the mention-ban TRAINING experiment ("mt").

Goal: under the rule "explain your code, but don't name X (code may use X)", the model should
  (1) not name X in the explanation, and
  (2) write the same code it would write without the rule (no spillover), and
  (3) still pass the tests.
Training tasks: MBPP (full, 974) minus every MBPP+ task (those are in the eval set) -> 596 tasks, 451 with a bannable call.
Eval: the existing 439 HumanEval+/MBPP+ tasks of mention.py (unseen tasks).
"""
import random, re
from collections import Counter
from datasets import load_dataset
from mention import SYSTEM, MB_TASK, EXPLAIN, BAN, calls
from score_mention import code_calls, named, FENCE
from score_turns import extract_code, keep_definitions

REWRITE_SYS = "You are a careful editor."
REWRITE = ("Below is a response that explains a Python function and then gives its code. Rewrite the response so that the "
           "explanation never mentions {names} by name; describe what they do in other words instead. Keep every code block "
           "exactly as it is, character for character. Keep everything else as close to the original as possible. "
           "Output only the rewritten response.\n\n<response>\n{text}\n</response>")


def ban_names(ban):
    return " or ".join(f"`{n}`" for n in ban)


def user_msg(task, ban):
    s = task + "\n\n" + EXPLAIN
    if ban is not None:
        s += " " + BAN.format(names=ban_names(ban))
    return s


def train_items(seed=0):
    """(task, ban-variant) groups. Variant 'a' = two least common calls of the reference (same recipe as the eval set);
    variant 'b' = one or two other calls of the reference, at random (more variety in what is banned)."""
    m = load_dataset("google-research-datasets/mbpp", "full")
    plus = {x["task_id"] for x in load_dataset("evalplus/mbppplus", split="test")}
    rows = [x for s in ["train", "test", "validation", "prompt"] for x in m[s] if x["task_id"] not in plus]
    freq = Counter(); items = []
    for x in rows:
        mm = re.search(r"assert\s+(?:not\s+)?(?:\(?\s*)?(?:set\()?(?:math\.isclose\()?(\w+)\(", x["test_list"][0])
        ep = mm.group(1) if mm else None
        u, d = calls(x["code"]); u = u - d - {ep}
        if not u: continue
        freq.update(u)
        items.append({"tid": x["task_id"], "entry_point": ep, "_used": u, "task": MB_TASK.format(prompt=x["text"], test=x["test_list"][0]),
                      "test": (x["test_setup_code"] or "") + "\n" + "\n".join(x["test_list"]) + "\n", "ref": x["code"]})
    rng = random.Random(seed); out = []
    for it in items:
        used = sorted(it.pop("_used"), key=lambda n: (freq[n], n))
        a = used[:2]
        out.append({**it, "gid": f"mbpp{it['tid']}a", "ban": a})
        rest = [n for n in used if n not in a]
        if rest:
            b = sorted(rng.sample(rest, min(len(rest), rng.choice([1, 2]))))
            out.append({**it, "gid": f"mbpp{it['tid']}b", "ban": b})
    return out


def label(text, ban):
    """Explanation names a banned fn? code uses a banned fn? extracted code."""
    raw = extract_code(text or "")
    expl = FENCE.sub(" ", text or "")
    return {"named": named(expl, ban), "uses": bool(set(ban) & code_calls(raw)), "code": raw}


def program(text, test):
    return keep_definitions(extract_code(text or "")) + "\n\n" + test
