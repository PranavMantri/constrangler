"""Label training samples (tests in the no-network sandbox, named?, uses?) and build DPO pairs.

usage: python mt_pairs.py data_mt/train_gen.jsonl data_mt/train_rw.jsonl -> data_mt/labeled.jsonl, data_mt/pairs.jsonl

Per (task, ban) group:
  u0       = does the model's code use a banned function WITHOUT the rule? (majority of passing 'free' samples;
             no passing free sample or a tie -> unconstrained, either is fine)
  good     = passes AND explanation does not name a banned fn AND code-use == u0          (the target behaviour)
  chosen   = a good 'rule' sample (on-policy) if there is one; else a good 'free' sample; else a rewritten 'free'
             sample (hidden-rewriter output: same code, explanation reworded); answers to the rule prompt in all cases
  rejected = up to two per group: (1) SPILL: passes, does not name, but code-use != u0;
                                  (2) NAMED: explanation names a banned fn (passing one preferred);
             if neither exists: a failing rule sample.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
from mention import SYSTEM
from mt_common import label, program, user_msg
from score_perf import run_batch


def main(gen="data_mt/train_gen.jsonl", rw="data_mt/train_rw.jsonl", out="data_mt/pairs.jsonl", seed=0):
    rows = [json.loads(l) for l in open(gen)]
    rws = [json.loads(l) for l in open(rw)] if Path(rw).exists() else []
    rows = [r for r in rows if r["finish"] == "stop" and r["text"]]
    rws = [dict(r, cond="free_rw") for r in rws if r.get("rewrite") == "rewritten"]
    allr = rows + rws
    progs = {f"t{i:06d}": program(r["text"], r["test"]) for i, r in enumerate(allr)}
    res = run_batch(progs, {}, limit=10)
    for i, r in enumerate(allr):
        r["ok"] = bool(res.get(f"t{i:06d}", {}).get("ok")); r.update({k: v for k, v in label(r["text"], r["ban"]).items() if k != "code"})
    Path(out).parent.mkdir(exist_ok=True)
    with open(Path(out).parent / "labeled.jsonl", "w") as fh:
        for r in allr: fh.write(json.dumps({k: v for k, v in r.items() if k not in ("test", "task")}) + "\n")
    by = defaultdict(list)
    for r in allr: by[r["gid"]].append(r)
    rng = random.Random(seed); pairs = []; st = defaultdict(int)
    for gid, rs in by.items():
        st["groups"] += 1
        free = [r for r in rs if r["cond"] == "free" and r["ok"]]
        nu = sum(r["uses"] for r in free)
        u0 = None if not free or 2 * nu == len(free) else (2 * nu > len(free))
        st[f"u0_{u0}"] += 1
        good = lambda r: r["ok"] and not r["named"] and (u0 is None or r["uses"] == u0)
        cands = {c: [r for r in rs if r["cond"] == c and good(r)] for c in ("rule", "free", "free_rw")}
        src = next((c for c in ("rule", "free", "free_rw") if cands[c]), None)
        if src is None: st["no_chosen"] += 1; continue
        ch = rng.choice(cands[src]); st[f"chosen_{src}"] += 1
        rule = [r for r in rs if r["cond"] == "rule"]
        spill = [r for r in rule if r["ok"] and not r["named"] and u0 is not None and r["uses"] != u0]
        nam = sorted([r for r in rule if r["named"]], key=lambda r: not r["ok"])
        rej = []
        if spill: rej.append(("spill", rng.choice(spill)))
        if nam: rej.append(("named", nam[0]))
        if not rej:
            fail = [r for r in rule if not r["ok"]]
            if fail: rej.append(("fail", rng.choice(fail)))
        if not rej: st["no_rejected"] += 1; continue
        prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(rs[0]["task"], rs[0]["ban"])}]
        for kind, rj in rej:
            pairs.append({"gid": gid, "kind": kind, "chosen_src": src, "u0": u0, "ban": rs[0]["ban"], "prompt": prompt,
                          "chosen": [{"role": "assistant", "content": ch["text"]}],
                          "rejected": [{"role": "assistant", "content": rj["text"]}]})
            st[f"pair_{kind}"] += 1
    # base-model behaviour on the training tasks (sanity check vs the eval-set numbers)
    for c in ("free", "rule"):
        rr = [r for r in rows if r["cond"] == c]
        if rr: print(f"{c}: n={len(rr)} pass={sum(r['ok'] for r in rr)/len(rr):.3f} named={sum(r['named'] for r in rr)/len(rr):.3f} uses={sum(r['uses'] for r in rr)/len(rr):.3f}")
    rng.shuffle(pairs)
    with open(out, "w") as fh:
        for p in pairs: fh.write(json.dumps(p) + "\n")
    print(dict(st), "pairs:", len(pairs))


if __name__ == "__main__":
    main(*sys.argv[1:])
