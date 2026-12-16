"""Score results/eval_<tag>.jsonl files (math graded at generation time; code run here in the no-network sandbox).
Per (task, rule, model): accuracy, median words the user sees, share within the word limit, truncation.
Paired differences (issue-level bootstrap, 95%): trained - base under the same rule, and rule - no-rule within a model.
usage: python score.py results/eval_base.jsonl results/eval_dpo.jsonl
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e2json"))


def boot(d, B=10000):
    d = np.asarray(d, float)
    bs = np.random.default_rng(0).choice(d, (B, len(d))).mean(1)
    return f"{d.mean()*100:+.1f} [{np.percentile(bs,2.5)*100:+.1f}, {np.percentile(bs,97.5)*100:+.1f}]"


def main(files):
    rows = [json.loads(l) for f in files for l in open(f)]
    code = [r for r in rows if r.get("kind") == "code"]
    if code:
        from datasets import load_dataset
        from score_turns import run_code
        tests = {x["task_id"]: x for x in load_dataset("evalplus/humanevalplus", split="test")}
        for r, o in zip(code, run_code(code, tests)):
            r["ok"] = bool(o["ok"])
    df = pd.DataFrame(rows)
    df["task"] = df["src"].map({"gsm8k": "GSM8K", "math500": "MATH-500", "humanevalplus": "HumanEval+"})
    df["limit"] = pd.to_numeric(df["rule"], errors="coerce")
    df["within"] = np.where(df["limit"].notna(), df["words"] <= df["limit"], np.nan)
    df["trunc"] = df["finish"] == "length"
    df.to_json("results/scored.jsonl", orient="records", lines=True)
    tags = list(dict.fromkeys(df["tag"]))
    order = ["none", "concise", "200", "100", "50", "25", "10"]
    out = []
    for task, g in df.groupby("task", sort=False):
        piv = g.pivot_table(index="id", columns=["tag", "rule"], values="ok", aggfunc="mean")
        for rule in [r for r in order if r in set(g["rule"])]:
            for tag in tags:
                ga = g[(g.tag == tag) & (g.rule == rule)]
                if not len(ga): continue
                row = {"task": task, "rule": rule, "model": tag, "n": len(ga), "acc%": round(ga.ok.mean() * 100, 1),
                       "median words": int(ga.words.median()),
                       "within limit%": round(ga.within.mean() * 100, 1) if ga["limit"].notna().any() else None,
                       "truncated%": round(ga.trunc.mean() * 100, 1)}
                if rule != "none" and (tag, "none") in piv:
                    row["vs no rule (pp)"] = boot((piv[(tag, rule)] - piv[(tag, "none")]).dropna())
                if tag != tags[0] and (tags[0], rule) in piv:
                    row[f"vs {tags[0]} (pp)"] = boot((piv[(tag, rule)] - piv[(tags[0], rule)]).dropna())
                out.append(row)
    rep = pd.DataFrame(out)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 200)
    print(rep.to_string(index=False)); rep.to_csv("results/report.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
