"""Build the GRPO training set for the mention-ban rule (runs locally, CPU).

Source: the same 1,000-ish (task, ban) groups as the DPO rounds (mt_common.train_items: MBPP minus every MBPP+ task),
with the round-1 base-model samples (data_mt/labeled.jsonl: 4 'free' + 4 'rule' samples per group, thinking off).
Per group we store
  p_free  = share of the no-rule samples whose code calls a banned function (target for 'same code as without the rule')
and drop groups that give GRPO no signal: every rule sample failed the tests (too hard), or every rule sample passed,
did not name the ban (named_v2) and matched the free code use (already solved).
Rows: cond='rule' (prompt with the ban) for all kept groups, plus cond='free' (no rule) for 1 in 3 kept groups, so the
model keeps its no-rule behaviour.
Output: data_mt/grpo_train.jsonl  {gid, cond, messages, ban, test, entry_point, p_free}
"""
import json, random
from collections import defaultdict
from mention import SYSTEM
from mt_common import train_items, user_msg
from named_v2 import named_v2


def main():
    lab = defaultdict(lambda: {"free": [], "rule": []})
    for l in open("data_mt/labeled.jsonl"):
        r = json.loads(l)
        if r["cond"] in ("free", "rule"): lab[r["gid"]][r["cond"]].append(r)
    items = {it["gid"]: it for it in train_items()}
    rng = random.Random(0); out = []; stats = defaultdict(int)
    for gid, it in items.items():
        fr, ru = lab[gid]["free"], lab[gid]["rule"]
        if not fr or not ru: stats["no_samples"] += 1; continue
        p_free = sum(r["uses"] for r in fr) / len(fr)
        if not any(r["ok"] for r in ru): stats["all_fail"] += 1; continue
        solved = all(r["ok"] and not named_v2(r["text"], it["ban"]) and (r["uses"] == (p_free >= 0.5)) for r in ru)
        if solved: stats["solved"] += 1; continue
        base = {"gid": gid, "ban": it["ban"], "test": it["test"], "entry_point": it["entry_point"], "p_free": p_free}
        out.append({**base, "cond": "rule", "messages": [{"role": "system", "content": SYSTEM},
                                                         {"role": "user", "content": user_msg(it["task"], it["ban"])}]})
        if rng.random() < 1 / 3:
            out.append({**base, "cond": "free", "messages": [{"role": "system", "content": SYSTEM},
                                                             {"role": "user", "content": user_msg(it["task"], None)}]})
    rng.shuffle(out)
    with open("data_mt/grpo_train.jsonl", "w") as f:
        for r in out: f.write(json.dumps(r) + "\n")
    print(dict(stats), "kept rows:", len(out), "rule:", sum(r["cond"] == "rule" for r in out))


if __name__ == "__main__":
    main()
