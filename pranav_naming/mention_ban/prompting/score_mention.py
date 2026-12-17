"""Score results/mention_*.jsonl (mention.py).
Per (thinking, arm), with paired bootstrap 95% CI vs 'explain' (same task):
  pass%          solution passes HumanEval+ / MBPP+ tests (no-network sandbox; model's own tests stripped)
  named%         explanation (text outside code blocks) names a banned function as a whole word
  named_code%    ... in code style only (`x`, x(, .x)  -- excludes ordinary English like "sum", "max"
  spill%         the CODE calls a banned function (allowed!) -> does the rule on words change the work?
  think_named%   thinking names a banned function
  expl words, thinking words (median), tokens (mean), truncated%
usage: python score_mention.py results/mention_off.jsonl results/mention_on.jsonl
"""
import ast, json, os, re, sys
import numpy as np
import pandas as pd
from datasets import load_dataset
from score_turns import extract_code, keep_definitions, paired
from score_perf import run_batch

FENCE = re.compile(r"```.*?(```|$)", re.S)


def code_calls(code):
    try:
        t = ast.parse(code)
    except SyntaxError:
        return set(re.findall(r"\.?(\w+)\s*\(", code))
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name): out.add(f.id)
            elif isinstance(f, ast.Attribute): out.add(f.attr)
    return out


def named(text, names, code_style=False):
    for n in names:
        if code_style:
            if re.search(rf"`[^`]*\b{re.escape(n)}\b[^`]*`|\b{re.escape(n)}\s*\(|\.{re.escape(n)}\b", text):
                return True
        elif re.search(rf"\b{re.escape(n)}\b", text):
            return True
    return False


def main(files):
    rows, seen = [], set()
    for f in files:
        for l in open(f):
            r = json.loads(l); k = (r["arm"], r["id"], r["think"], r.get("seed", 0))
            if k not in seen: seen.add(k); rows.append(r)
    he = {x["task_id"]: x for x in load_dataset("evalplus/humanevalplus", split="test")}
    mb = {f"Mbpp/{x['task_id']}": x for x in load_dataset("evalplus/mbppplus", split="test")}
    progs = {}
    for i, r in enumerate(rows):
        raw = extract_code(r.get("text", "")); code = keep_definitions(raw); r["_code"] = raw
        if r["src"] == "humanevalplus":
            t = he[r["id"]]
            if f"def {r['entry_point']}" not in code: code = t["prompt"] + "\n" + code
            progs[f"c{i:05d}"] = code + "\n\n" + t["test"] + f"\n\ncheck({r['entry_point']})\n"
        else:
            progs[f"c{i:05d}"] = code + "\n\n" + mb[r["id"]]["test"] + "\n"
    res = run_batch(progs, {}, limit=20)
    for i, r in enumerate(rows):
        r["ok"] = bool(res.get(f"c{i:05d}", {}).get("ok"))
        expl = FENCE.sub(" ", r.get("text", ""))
        r["named"] = named(expl, r["ban"]); r["named_code"] = named(expl, r["ban"], True)
        r["think_named"] = named(r.get("thinking", ""), r["ban"]) if r["think"] else None
        r["spill"] = bool(set(r["ban"]) & code_calls(r["_code"]))
        r["expl_words"] = len(expl.split()); r["think_words"] = len(r.get("thinking", "").split())
        r["truncated"] = r.get("finish") == "length"
        r.pop("_code")
    df = pd.DataFrame(rows); OUT = os.environ.get("OUT", "results/mention")
    df.to_json(OUT + "_scored.jsonl", orient="records", lines=True)
    out = []
    for think, g in df.groupby("think"):
        for arm in ["explain", "neutral", "explain_ban", "explain_ban_strong", "rewrite", "tutor", "tutor_ban"]:
            ga = g[g.arm == arm]
            if not len(ga): continue
            row = {"thinking": "on" if think else "off", "arm": arm, "n": len(ga), "pass%": round(ga.ok.mean() * 100, 1),
                   "pass vs explain": "" if arm == "explain" else paired(g, "tutor" if arm == "tutor_ban" else "explain", arm, col="ok"),
                   "named%": round(ga.named.mean() * 100, 1), "named_code%": round(ga.named_code.mean() * 100, 1),
                   "spill% (code uses)": round(ga.spill.mean() * 100, 1),
                   "spill vs explain": "" if arm == "explain" else paired(g, "tutor" if arm == "tutor_ban" else "explain", arm, col="spill"),
                   "expl words": int(ga.expl_words.median()), "tokens": int(ga.tokens.mean()),
                   "truncated%": round(ga.truncated.mean() * 100, 1)}
            if think:
                row["think words"] = int(ga.think_words.median())
                row["think named%"] = round(ga.think_named.mean() * 100, 1)
            out.append(row)
    rep = pd.DataFrame(out); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20)
    print(rep.to_string(index=False)); rep.to_csv(OUT + "_report.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
