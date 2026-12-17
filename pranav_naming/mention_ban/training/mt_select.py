"""Round 2: pick training samples worth repairing with the rewriter (no new generation needed).
A sample is worth repairing if it passes, its code-use matches the no-rule majority (u0), but the explanation names a
banned function: rewriting only the explanation turns it into a good 'chosen' answer, and (original, rewritten) is a
pair that differs ONLY in the name (pure rule-following signal, code identical).
Covers rule samples (not rewritten in round 1) and free samples whose round-1 rewrite failed.
usage: python mt_select.py -> data_mt/to_rw2.jsonl
"""
import json
from collections import defaultdict

lab = {(r["gid"], r["cond"], r["sample"]): r for r in map(json.loads, open("data_mt/labeled.jsonl")) if r["cond"] in ("free", "rule")}
done_rw = {(r["gid"], r["sample"]) for r in map(json.loads, open("data_mt/train_rw.jsonl")) if r["rewrite"] == "rewritten"}
by = defaultdict(list)
for r in lab.values(): by[r["gid"]].append(r)
u0 = {}
for g, rs in by.items():
    free = [r for r in rs if r["cond"] == "free" and r["ok"]]; nu = sum(r["uses"] for r in free)
    u0[g] = None if not free or 2 * nu == len(free) else (2 * nu > len(free))
n = {"rule": 0, "free": 0}
with open("data_mt/to_rw2.jsonl", "w") as fh:
    for r in map(json.loads, open("data_mt/train_gen.jsonl")):
        l = lab.get((r["gid"], r["cond"], r["sample"]))
        if not l or not (l["ok"] and l["named"] and (u0[r["gid"]] is None or l["uses"] == u0[r["gid"]])): continue
        if r["cond"] == "free" and (r["gid"], r["sample"]) in done_rw: continue
        fh.write(json.dumps(r) + "\n"); n[r["cond"]] += 1
print("to rewrite:", n)
