"""Compare the DPO model with the base model (and the base-model fixes) on the 439 eval tasks.

usage: python mt_report.py results/mt_base_off_scored.jsonl results/mt_dpo_scored.jsonl [results/qwen4b_mention_scored.jsonl]
Rows are (model, think, arm). For every condition, against the BASE model's unconstrained 'explain' answers on the same task:
  pass, named, uses (code uses a banned fn), spill = uses - uses(base explain)   [paired bootstrap 95% CI]
Also: trained vs base under the same rule, and a split by whether the banned names appeared in any training ban.
"""
import json, sys
import numpy as np
import pandas as pd
from mt_common import train_items


def boot(d, B=5000):
    d = np.asarray(d, float); bs = np.random.default_rng(0).choice(d, (B, len(d))).mean(1)
    return f"{d.mean()*100:+.1f} [{np.percentile(bs,2.5)*100:+.1f}, {np.percentile(bs,97.5)*100:+.1f}]"


def main(base_f, dpo_f, base_on_f=None):
    b = pd.read_json(base_f, lines=True).assign(model="base")
    d = pd.read_json(dpo_f, lines=True).assign(model="dpo")
    parts = [b, d]
    if base_on_f:
        bo = pd.read_json(base_on_f, lines=True); parts.append(bo[bo.think].assign(model="base"))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["model", "think", "arm", "id"])
    seen = {n for it in train_items() for n in it["ban"]}
    df["ban_seen"] = df.ban.apply(lambda bn: all(n in seen for n in bn))
    out = []
    for think, g in df.groupby("think"):
        ref = g[(g.model == "base") & (g.arm == "explain")].set_index("id")
        for (model, arm), ga in g.groupby(["model", "arm"]):
            ga = ga.set_index("id"); ids = ga.index.intersection(ref.index)
            row = {"think": "on" if think else "off", "model": model, "arm": arm, "n": len(ga),
                   "pass%": round(ga.ok.mean() * 100, 1), "named%": round(ga.named.mean() * 100, 1),
                   "uses%": round(ga.spill.mean() * 100, 1), "tokens": int(ga.tokens.mean())}
            if not (model == "base" and arm == "explain"):
                row["pass vs base-explain"] = boot(ga.loc[ids, "ok"].astype(float) - ref.loc[ids, "ok"].astype(float))
                row["spill vs base-explain"] = boot(ga.loc[ids, "spill"].astype(float) - ref.loc[ids, "spill"].astype(float))
                row["|code-use changed|%"] = round((ga.loc[ids, "spill"] != ref.loc[ids, "spill"]).mean() * 100, 1)
            out.append(row)
        # trained vs base under the rule
        for arm in ("explain_ban", "explain", "neutral"):
            x = g[(g.model == "dpo") & (g.arm == arm)].set_index("id"); y = g[(g.model == "base") & (g.arm == arm)].set_index("id")
            ids = x.index.intersection(y.index)
            if len(ids):
                print(f"[think {'on' if think else 'off'}] dpo vs base, arm {arm} (n={len(ids)}): pass {boot(x.loc[ids,'ok'].astype(float)-y.loc[ids,'ok'].astype(float))}"
                      f"  named {boot(x.loc[ids,'named'].astype(float)-y.loc[ids,'named'].astype(float))}  tokens {x.loc[ids,'tokens'].mean():.0f} vs {y.loc[ids,'tokens'].mean():.0f}")
        # seen vs unseen banned names (rule arm)
        for model in ("base", "dpo"):
            ga = g[(g.model == model) & (g.arm == "explain_ban")].set_index("id")
            for sv, gs in ga.groupby("ban_seen"):
                ids = gs.index.intersection(ref.index)
                print(f"[think {'on' if think else 'off'}] {model} rule, banned names {'seen' if sv else 'UNSEEN'} in training (n={len(gs)}): named {gs.named.mean()*100:.1f}%  "
                      f"spill {boot(gs.loc[ids,'spill'].astype(float)-ref.loc[ids,'spill'].astype(float))}  pass {gs.ok.mean()*100:.1f}")
    rep = pd.DataFrame(out); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20)
    print(rep.to_string(index=False)); rep.to_csv("results/mt_report.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
