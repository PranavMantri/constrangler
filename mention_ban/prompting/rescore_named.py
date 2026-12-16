"""Re-score explanation naming with named_v2 on saved *_scored.jsonl files (no tests rerun).
usage: python rescore_named.py results/X_scored.jsonl ...   -> prints table, writes results/named_v2_summary.csv"""
import ast, json, sys
import numpy as np, pandas as pd
from named_v2 import named_v2
def boot(d, B=4000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = rng.choice(d, (B, len(d))).mean(1); return f"{d.mean()*100:+.1f} [{np.percentile(m,2.5)*100:+.1f}, {np.percentile(m,97.5)*100:+.1f}]"
out = []
for f in sys.argv[1:]:
    df = pd.read_json(f, lines=True)
    df["ban"] = df["ban"].apply(lambda b: b if isinstance(b, list) else ast.literal_eval(b))
    df["v2"] = [named_v2(t, b) for t, b in zip(df["text"].fillna(""), df["ban"])]
    if "model" in df: df["model"] = df["model"].fillna("?")
    for think, g in df.groupby("think"):
        base = g[g.arm == "explain"].set_index("id")
        for arm, ga in g.groupby("arm"):
            row = {"file": f.split("/")[-1].replace("_scored.jsonl", ""), "think": "on" if think else "off", "arm": arm, "n": len(ga),
                   "named_word%": round(ga.named.mean()*100, 1), "named_code_old%": round(ga.named_code.mean()*100, 1),
                   "named_v2%": round(ga.v2.mean()*100, 1)}
            if arm != "explain" and len(base):
                x = ga.set_index("id"); ids = x.index.intersection(base.index)
                row["v2 vs explain"] = boot(x.loc[ids, "v2"].astype(float).values - base.loc[ids, "v2"].astype(float).values)
            out.append(row)
rep = pd.DataFrame(out); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(rep.to_string(index=False)); rep.to_csv("results/named_v2_summary.csv", index=False)
