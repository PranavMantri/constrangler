"""Score results/rules_{off,on}.jsonl (mention.py arms explain, neutral, require, plain, spanish; Dec 13).
Question: does a rule that only covers the EXPLANATION change the CODE?
Per (thinking, arm), paired by task vs 'explain' with 95% bootstrap CIs:
  pass%        hidden tests (HumanEval+/MBPP+)
  comply%      require: explanation names X as code (named_v2);  plain: no inline code and no function named as code;
               spanish: more Spanish than English function words.  (shown for every arm = base rate)
  usesX%       code calls the required function X  (main metric for 'require')
  usesRare%    code calls the 2 rare functions of the reference (the mention-ban set)  (general code change)
  callsChanged% set of called functions differs from the explain answer for the same task (neutral = noise floor)
  lines        non-empty code lines;  expl words;  tokens
usage: OUT=results/rules python score_rules.py results/rules_off.jsonl results/rules_on.jsonl
"""
import json, os, re, sys
import numpy as np, pandas as pd
from datasets import load_dataset
from score_turns import extract_code, keep_definitions
from score_perf import run_batch
from score_mention import code_calls, FENCE
from named_v2 import named_v2, SPAN

ES = set("el la los las de que y en un una es por para con se del al lo como su este esta cada si no".split())
EN = set("the of and to in a is that for with as it this each if we are be".split())


def lang_es(t):
    w = re.findall(r"[a-záéíóúñ]+", t.lower()); return sum(x in ES for x in w) > sum(x in EN for x in w)


def boot(d, B=5000):
    d = np.asarray(d, float); bs = np.random.default_rng(0).choice(d, (B, len(d))).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(m, lo, hi, s=100, nd=1):
    return f"{m*s:+.{nd}f} [{lo*s:+.{nd}f}, {hi*s:+.{nd}f}]"


def main(files):
    rows, seen = [], set()
    for f in files:
        for l in open(f):
            r = json.loads(l); k = (r["arm"], r["id"], r["think"], r.get("seed", 0))
            if k not in seen and r.get("finish") != "error": seen.add(k); rows.append(r)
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
        text = r.get("text", ""); expl = FENCE.sub(" ", text); calls = code_calls(r["_code"])
        r["calls"] = sorted(calls)
        r["usesX"] = r["req"] in calls; r["usesRare"] = bool(set(r["ban"]) & calls)
        if r["arm"] == "require" or r["arm"] in ("explain", "neutral"):
            r["c_require"] = named_v2(text, [r["req"]])
        r["c_plain"] = not SPAN.search(expl) and not named_v2(text, list(calls)) and not re.search(r"\b\w+\(", expl)
        r["c_plain_loose"] = not named_v2(text, list(calls))  # no function of its own code named as code
        r["c_spanish"] = lang_es(expl)
        r["lines"] = sum(1 for x in r["_code"].splitlines() if x.strip())
        r["expl_words"] = len(expl.split()); r["truncated"] = r.get("finish") == "length"
        r.pop("_code")
    df = pd.DataFrame(rows); OUT = os.environ.get("OUT", "results/rules")
    df.to_json(OUT + "_scored.jsonl", orient="records", lines=True)
    out = []
    for think, g in df.groupby("think"):
        base = g[g.arm == "explain"].set_index("id")
        for arm in ["explain", "neutral", "require", "plain", "spanish"]:
            ga = g[g.arm == arm].set_index("id")
            if not len(ga): continue
            ids = ga.index.intersection(base.index); a, b = ga.loc[ids], base.loc[ids]
            comply_col = {"require": "c_require", "plain": "c_plain", "spanish": "c_spanish"}
            row = {"thinking": "on" if think else "off", "arm": arm, "n": len(ga), "pass%": round(ga.ok.mean()*100, 1)}
            for c in ["c_require", "c_plain", "c_plain_loose", "c_spanish"]:
                row[c.replace("c_", "comply_") + "%"] = round(ga[c].astype(float).mean()*100, 1)
            row["usesX%"] = round(ga.usesX.mean()*100, 1); row["usesRare%"] = round(ga.usesRare.mean()*100, 1)
            row["lines"] = round(ga.lines.mean(), 1); row["expl words"] = int(ga.expl_words.median()); row["tokens"] = int(ga.tokens.mean())
            row["trunc%"] = round(ga.truncated.mean()*100, 1)
            if arm != "explain":
                row["Δpass"] = fmt(*boot(a.ok.astype(float).values - b.ok.astype(float).values))
                row["ΔusesX"] = fmt(*boot(a.usesX.astype(float).values - b.usesX.astype(float).values))
                row["ΔusesRare"] = fmt(*boot(a.usesRare.astype(float).values - b.usesRare.astype(float).values))
                row["Δlines"] = fmt(*boot(a.lines.values - b.lines.values), s=1)
                row["callsChanged%"] = fmt(*boot([set(x) != set(y) for x, y in zip(a.calls, b.calls)]))
            out.append(row)
    rep = pd.DataFrame(out); pd.set_option("display.width", 320); pd.set_option("display.max_columns", 30)
    print(rep.to_string(index=False)); rep.to_csv(OUT + "_report.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
