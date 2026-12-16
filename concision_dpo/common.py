"""Shared prompts, rules, data loading and grading for the DPO concision experiment.

Rules follow the group benchmark wording ("Be concise.", "Keep every response under N words.").
Thinking is OFF throughout, so the reply is the model's only place to reason (the setting where the
group found the largest cost of a word limit).
"""
import random, re
from datasets import load_dataset
from math_verify import parse, verify

SYSTEM = "You are a helpful assistant."
FINAL_LINE = "End your response with a line of the form 'Final answer: <answer>'."
MATH_TASK = "Solve the following math problem.\n\n{problem}"
CODE_TASK = ("Complete the following Python function. Return the complete function in a single ```python code block.\n\n"
             "```python\n{prompt}```")


def rule_text(rule):
    if rule == "none":
        return ""
    if rule == "concise":
        return "Be concise."
    return f"Keep every response under {int(rule)} words."


def word_limit(rule):
    return int(rule) if rule not in ("none", "concise") else None


def math_messages(problem, rule):
    sys = SYSTEM + " " + FINAL_LINE + ((" " + rule_text(rule)) if rule != "none" else "")
    return [{"role": "system", "content": sys}, {"role": "user", "content": MATH_TASK.format(problem=problem)}]


def code_messages(prompt, rule):
    sys = SYSTEM + ((" " + rule_text(rule)) if rule != "none" else "")
    return [{"role": "system", "content": sys}, {"role": "user", "content": CODE_TASK.format(prompt=prompt)}]


def render(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def n_words(text):
    return len(text.split())


# ---------------- data ----------------
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus"]


def boxed(s):
    m = re.findall(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", s)
    return m[-1] if m else None


def train_problems(n_gsm, n_math, seed=0):
    rng = random.Random(seed)
    g = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(g)
    out = [{"id": f"gsm_train_{i}", "src": "gsm8k", "problem": x["question"], "gold": x["answer"].split("####")[-1].strip().replace(",", "")}
           for i, x in enumerate(g[:n_gsm])]
    m = []
    for s in MATH_SUBJECTS:
        for i, x in enumerate(load_dataset("EleutherAI/hendrycks_math", s, split="train")):
            b = boxed(x["solution"])
            if b is not None:
                m.append({"id": f"math_train_{s}_{i}", "src": "math", "problem": x["problem"], "gold": b, "level": x["level"]})
    rng.shuffle(m)
    return out + m[:n_math]


def eval_problems(n_gsm=500):
    g = list(load_dataset("openai/gsm8k", "main", split="test"))[:n_gsm]
    out = [{"id": f"gsm_test_{i}", "src": "gsm8k", "problem": x["question"], "gold": x["answer"].split("####")[-1].strip().replace(",", "")}
           for i, x in enumerate(g)]
    out += [{"id": x["unique_id"], "src": "math500", "problem": x["problem"], "gold": x["answer"], "level": x["level"]}
            for x in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    return out


# ---------------- grading ----------------
def extract(text):
    m = re.findall(r"[Ff]inal answer:?\s*(.+)", text)
    if m:
        return m[-1].strip().strip("$").strip()
    b = boxed(text)
    if b:
        return b
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", text)
    return m[-1].replace(",", "") if m else None


def correct(pred, gold):
    if pred is None:
        return False
    try:
        g = parse("$" + gold + "$") if not gold.startswith("$") else parse(gold)
        p = parse("$" + pred + "$") if not pred.startswith("$") else parse(pred)
        if verify(g, p):
            return True
    except Exception:
        pass
    norm = lambda s: re.sub(r"[\s$,]|\\text\{[^}]*\}|\\!|\\,", "", s).rstrip(".")
    if norm(pred) == norm(gold):
        return True
    if re.fullmatch(r"-?\d+(?:\.\d+)?", gold.replace(",", "")):  # numeric gold: last number in the answer line, units ignored
        m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", pred)
        if m:
            try:
                return abs(float(m[-1].replace(",", "")) - float(gold.replace(",", ""))) < 1e-6
            except ValueError:
                pass
    return False
