"""Grade results/*.jsonl with a strict and a lenient parser, then report paired drops vs base.

strict  = the response follows the arm's requested format exactly (fences around JSON tolerated).
lenient = best-effort extraction from anything in the response (JSON anywhere, "answer": regex, \\boxed, Final answer).
A strict miss on a correct-but-misformatted answer is a format failure, not a reasoning failure, so we report both.
"""
import json, re, sys, glob
import numpy as np
import pandas as pd
from math_verify import parse, verify

FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def try_json(s):
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        return None


def strict_extract(arm, text):
    t = text.strip()
    if arm in ("base", "neutral", "concise"):
        m = re.findall(r"Final answer:\s*(.+)", t)
        return m[-1].strip() if m else None
    o = try_json(FENCE.sub("", t))
    if o is None or "answer" not in o:
        return None
    if arm in ("json_answer_only", "schema_answer_only", "two_pass") and set(o) != {"answer"}:
        return None
    return str(o["answer"])


def lenient_extract(text):
    t = text.strip()
    o = try_json(FENCE.sub("", t))
    if o and "answer" in o:
        return str(o["answer"])
    for m in re.finditer(r"\{.*\}", t, re.S):
        o = try_json(m.group(0))
        if o and "answer" in o:
            return str(o["answer"])
    m = re.findall(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', t)
    if m:
        try:
            return json.loads('"' + m[-1] + '"')
        except Exception:
            return m[-1]
    m = re.findall(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", t)
    if m:
        return m[-1]
    m = re.findall(r"[Ff]inal answer:?\s*(.+)", t)
    if m:
        return m[-1].strip()
    m = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", t)
    return m[-1] if m else None


def correct(pred, gold):
    if pred is None:
        return False
    pred = pred.strip().rstrip(".")
    g = parse(f"${gold}$")
    for cand in (f"${pred}$", f"\\boxed{{{pred}}}", pred):
        try:
            if verify(g, parse(cand)):
                return True
        except Exception:
            pass
    return pred.replace(" ", "") == gold.replace(" ", "")


def grade_file(path):
    rows = [json.loads(l) for l in open(path)]
    import os
    fix = path.replace(".jsonl", "_twopass_fix.jsonl")
    if os.path.exists(fix):  # corrected two_pass rows override the failed ones
        fx = {(r["arm"], r["id"]): r for r in map(json.loads, open(fix))}
        rows = [fx.get((r["arm"], r["id"]), r) for r in rows]
    for r in rows:
        r["strict_pred"] = strict_extract(r["arm"], r["text"])
        r["lenient_pred"] = lenient_extract(r["text"])
        r["format_ok"] = r["strict_pred"] is not None
        r["acc_strict"] = correct(r["strict_pred"], r["gold"])
        r["acc_lenient"] = correct(r["lenient_pred"], r["gold"]) or r["acc_strict"]
        r["visible_words"] = len(r["text"].split())
        r["truncated"] = r["finish"] == "length"
    return pd.DataFrame(rows)


def paired_ci(df, arm, col, B=5000, seed=0):
    piv = df.pivot_table(index="id", columns="arm", values=col, aggfunc="first")
    piv = piv[["base", arm]].dropna().astype(float)
    d = (piv[arm] - piv["base"]).to_numpy()
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (B, len(d))).mean(1)
    return d.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100, len(d)


def report(df):
    out = []
    for cfg, g in df.groupby("config"):
        for arm, ga in g.groupby("arm"):
            row = {"config": cfg, "arm": arm, "n": len(ga),
                   "acc_lenient": ga.acc_lenient.mean() * 100, "acc_strict": ga.acc_strict.mean() * 100,
                   "format_ok": ga.format_ok.mean() * 100, "trunc": ga.truncated.mean() * 100,
                   "think_words": ga.thinking_words.mean(), "vis_words": ga.visible_words.mean()}
            if arm != "base":
                m, lo, hi, n = paired_ci(g, arm, "acc_lenient")
                row["drop_len_pp"] = f"{m:+.1f} [{lo:+.1f},{hi:+.1f}]"
            out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    files = [f for f in (sys.argv[1:] or sorted(glob.glob("results/*.jsonl"))) if "_fix" not in f]
    df = pd.concat([grade_file(f) for f in files])
    df.to_csv("results/graded.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(report(df).round(1).to_string(index=False))
