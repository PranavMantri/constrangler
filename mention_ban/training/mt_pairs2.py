"""Round-2 DPO pairs: round-1 pairs logic + repaired samples + same-code pairs.

Inputs: data_mt/labeled.jsonl (round-1 test results for every original sample), data_mt/train_gen.jsonl (texts, prompts),
        data_mt/train_rw.jsonl (round-1 rewrites of free samples), data_mt/train_rw2.jsonl (round-2 rewrites, rule + free).
A rewrite keeps the original code blocks verbatim, so it inherits the original's test result and code-use.
Per (task, ban) group:
  good    = passes AND explanation does not name a banned fn AND code-use == u0 (no-rule majority; None = either)
  chosen  priority: good rule sample > good rewritten rule sample > good free sample > good rewritten free sample
  pairs   (1) SPILL : chosen vs a passing, non-naming rule sample whose code-use != u0
          (2) NAMED : chosen vs a rule sample that names a banned fn
          (3) SAME-CODE: rewrite(s) vs s, for samples s (rule first, then free) with a good rewrite - the two answers have
              identical code and differ only in whether the explanation names the function (up to 2 per group)
          (4) FAIL  : only if no other pair, chosen vs a failing rule sample
  at most 4 pairs per group.
usage: python mt_pairs2.py -> data_mt/pairs2.jsonl
"""
import json, random
from collections import defaultdict
from mention import SYSTEM
from mt_common import user_msg, label

rng = random.Random(0)
gen = {(r["gid"], r["cond"], r["sample"]): r for r in map(json.loads, open("data_mt/train_gen.jsonl"))}
lab = {(r["gid"], r["cond"], r["sample"]): r for r in map(json.loads, open("data_mt/labeled.jsonl")) if r["cond"] in ("free", "rule")}
rows = []
for k, l in lab.items():
    g = gen[k]; rows.append({**l, "text": g["text"], "task": g["task"], "src": l["cond"], "orig": None})
for f in ("data_mt/train_rw.jsonl", "data_mt/train_rw2.jsonl"):
    try:
        for r in map(json.loads, open(f)):
            k = (r["gid"], r["cond"], r["sample"])
            if r.get("rewrite") != "rewritten" or k not in lab: continue
            l = lab[k]; lb = label(r["text"], r["ban"])
            if lb["named"] or lb["uses"] != l["uses"]: continue  # must not name; code must be unchanged
            rows.append({**l, "text": r["text"], "task": gen[k]["task"], "named": False, "src": l["cond"] + "_rw", "orig": k})
    except FileNotFoundError:
        print("missing", f)
by = defaultdict(list)
for r in rows: by[r["gid"]].append(r)
pairs, st = [], defaultdict(int)
for gid, rs in by.items():
    st["groups"] += 1
    free = [r for r in rs if r["src"] == "free" and r["ok"]]; nu = sum(r["uses"] for r in free)
    u0 = None if not free or 2 * nu == len(free) else (2 * nu > len(free))
    good = lambda r: r["ok"] and not r["named"] and (u0 is None or r["uses"] == u0)
    cands = {c: [r for r in rs if r["src"] == c and good(r)] for c in ("rule", "rule_rw", "free", "free_rw")}
    src = next((c for c in cands if cands[c]), None)
    if src is None: st["no_chosen"] += 1; continue
    ch = rng.choice(cands[src]); st[f"chosen_{src}"] += 1
    rule = [r for r in rs if r["src"] == "rule"]
    spill = [r for r in rule if r["ok"] and not r["named"] and u0 is not None and r["uses"] != u0]
    nam = sorted([r for r in rule if r["named"]], key=lambda r: not r["ok"])
    out = []
    if spill: out.append(("spill", ch, rng.choice(spill)))
    if nam: out.append(("named", ch, nam[0]))
    orig = {(r["gid"], r["cond"], r["sample"]): r for r in rs if r["orig"] is None}
    same = [r for r in rs if r["src"] in ("rule_rw", "free_rw") and good(r)]
    same.sort(key=lambda r: r["src"] != "rule_rw")
    used = {id(ch)}
    for r in same[:2]:
        o = orig[r["orig"]]
        if out and out[-1][0] == "named" and o is out[-1][2] and r is ch: continue  # identical to the NAMED pair
        out.append(("same_code", r, o))
    if not out:
        fail = [r for r in rule if not r["ok"]]
        if fail: out.append(("fail", ch, rng.choice(fail)))
    if not out: st["no_rejected"] += 1; continue
    prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(rs[0]["task"], rs[0]["ban"])}]
    for kind, c, rj in out[:4]:
        if c["text"] == rj["text"]: continue
        pairs.append({"gid": gid, "kind": kind, "chosen_src": c["src"], "u0": u0, "ban": rs[0]["ban"], "prompt": prompt,
                      "chosen": [{"role": "assistant", "content": c["text"]}], "rejected": [{"role": "assistant", "content": rj["text"]}]})
        st[f"pair_{kind}"] += 1
rng.shuffle(pairs)
with open("data_mt/pairs2.jsonl", "w") as fh:
    for p in pairs: fh.write(json.dumps(p) + "\n")
print(dict(st), "pairs:", len(pairs))
