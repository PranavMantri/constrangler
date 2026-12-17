"""Build DPO preference pairs from data/train_samples.jsonl -> data/pairs.jsonl.

For each training problem (one rule each, K samples):
  good  = correct AND within the rule (word limit: words <= N; "Be concise.": words <= median words of that problem's samples)
  chosen = the shortest good sample
  rejected, up to two pairs per problem:
    (a) "long"  : a correct sample that breaks the rule (the longest one)  -> teaches brevity without losing the answer
    (b) "wrong" : a wrong sample that keeps the rule (the shortest one)    -> teaches not to buy brevity with correctness
Problems with no good sample are skipped. Prompts are stored as chat messages (TRL conversational format).
"""
import json, random, statistics, sys
from collections import defaultdict
from pathlib import Path
from common import math_messages, word_limit


def main(inp="data/train_samples.jsonl", out="data/pairs.jsonl", seed=0, chosen="shortest"):
    # chosen="closest": the LONGEST good sample, i.e. the correct answer closest to (but under) the limit (v2 fix for over-shortening)
    by = defaultdict(list)
    for l in open(inp):
        r = json.loads(l); by[r["id"]].append(r)
    rng = random.Random(seed); pairs = []; stats = defaultdict(int)
    for pid, rs in by.items():
        rule = rs[0]["rule"]; lim = word_limit(rule)
        if lim is None:
            lim = statistics.median(r["words"] for r in rs)
        ok_in = lambda r: r["words"] <= lim and r["finish"] == "stop"
        good = sorted([r for r in rs if r["ok"] and ok_in(r)], key=lambda r: r["words"])
        stats["problems"] += 1
        if not good:
            stats["no_good"] += 1; continue
        ch = good[-1] if chosen == "closest" else good[0]
        long_ = sorted([r for r in rs if r["ok"] and not ok_in(r)], key=lambda r: -r["words"])
        wrong = sorted([r for r in rs if not r["ok"] and ok_in(r)], key=lambda r: r["words"])
        if not wrong:  # fall back to any wrong sample
            wrong = sorted([r for r in rs if not r["ok"]], key=lambda r: r["words"])
        prompt = math_messages(rs[0]["problem"], rule)
        for kind, cand in (("long", long_), ("wrong", wrong)):
            if cand:
                rj = cand[0]
                pairs.append({"id": pid, "rule": rule, "kind": kind, "prompt": prompt,
                              "chosen": [{"role": "assistant", "content": ch["text"]}],
                              "rejected": [{"role": "assistant", "content": rj["text"]}],
                              "chosen_words": ch["words"], "rejected_words": rj["words"]})
                stats[f"pair_{kind}"] += 1
    rng.shuffle(pairs)
    Path(out).parent.mkdir(exist_ok=True)
    with open(out, "w") as fh:
        for p in pairs: fh.write(json.dumps(p) + "\n")
    print(dict(stats), "pairs:", len(pairs))


if __name__ == "__main__":
    main(*sys.argv[1:])
