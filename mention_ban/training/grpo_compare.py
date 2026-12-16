"""Compare trained models with the base model, Table-3 style (named = named_v2). usage: python grpo_compare.py THINK base_scored model1_scored [model2_scored ...]"""
import ast, sys
import numpy as np, pandas as pd
from named_v2 import named_v2
def boot(d, B=5000):
    d = np.asarray(d, float); bs = np.random.default_rng(0).choice(d, (B, len(d))).mean(1)
    return f"{d.mean()*100:+.1f} [{np.percentile(bs,2.5)*100:+.1f}, {np.percentile(bs,97.5)*100:+.1f}]"
def load(f, think):
    df = pd.read_json(f, lines=True); df = df[df.think == (think == "on")].copy()
    df["ban"] = df["ban"].apply(lambda b: b if isinstance(b, list) else ast.literal_eval(b))
    df["v2"] = [named_v2(t, b) for t, b in zip(df["text"].fillna(""), df["ban"])]
    return df.drop_duplicates(["arm", "id"])
think = sys.argv[1]; base = load(sys.argv[2], think)
ref = base[base.arm == "explain"].set_index("id"); bref = base[base.arm == "explain_ban"].set_index("id")
rows = []
for f in sys.argv[2:]:
    df = load(f, think); name = f.split("/")[-1].replace("_scored.jsonl", "")
    for arm, g in df.groupby("arm"):
        g = g.set_index("id"); ids = g.index.intersection(ref.index)
        r = {"model": name, "arm": arm, "n": len(g), "pass": round(g.ok.mean()*100, 1), "named_v2": round(g.v2.mean()*100, 1),
             "uses": round(g.spill.mean()*100, 1), "tokens": int(g.tokens.mean()), "trunc%": round((g.finish == "length").mean()*100, 1),
             "drift vs base explain": boot(g.loc[ids, "spill"].astype(float) - ref.loc[ids, "spill"].astype(float))}
        if arm == "explain_ban":
            j = g.index.intersection(bref.index)
            r["pass vs base rule"] = boot(g.loc[j, "ok"].astype(float) - bref.loc[j, "ok"].astype(float))
            r["named vs base rule"] = boot(g.loc[j, "v2"].astype(float) - bref.loc[j, "v2"].astype(float))
        if arm == "explain":
            r["pass vs base explain"] = boot(g.loc[ids, "ok"].astype(float) - ref.loc[ids, "ok"].astype(float))
        rows.append(r)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(rows).to_string(index=False))
