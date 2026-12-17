"""Generate one response until the controlled user distinguishes hypotheses.
No open variables in the actor payload. The renderer and judge see different inputs.
Collect with supplied ask callback only. No model client is reachable from this module.
"""

import json
from collections import Counter, defaultdict

from .prompts import (
    EDITED,
    MODEL_NAMES,
    STYLES,
    TURN_LIMIT,
    actor,
    decode,
    editor,
    opening,
    reader,
    sent,
    stable,
    statement,
    submission,
)
from .reader_checks import validation
from .specs import KEYS, S

PRIMARY = ("cap10", "placebo")
CORE = PRIMARY + ("base", "bare", "literal", "plain")
REMEDY = ("silent", "sham", "told", "guide")
ALL = CORE + REMEDY
# The same agent may participate in two delivery policies. Process each pair serially.
BLOCKS = ("reader", "ordinary", "main0", "main1", "available", "method1", "primary2")


def schedule(block):
    assert block in BLOCKS
    if block == "reader":
        jobs = [
            dict(stage="check", model="h", task=t, draw=0, style="probe", arms=["probe"]) for t in S
        ]
    else:
        jobs = []
        if block == "ordinary":
            cuts = [(r, PRIMARY + ("base", "bare") if r < 2 else PRIMARY) for r in range(4)]
        elif block == "available":
            cuts = [(0, PRIMARY)]
        elif block == "main0":
            cuts = [(0, ALL)]
        elif block == "main1":
            cuts = [(1, CORE)]
        elif block == "method1":
            cuts = [(1, REMEDY)]
        elif block == "primary2":
            cuts = [(2, PRIMARY)]
        y = {"ordinary": "ord", "available": "given"}.get(block, "test")
        for r, arms in cuts:
            for t in S:
                for m in MODEL_NAMES:
                    for s in sorted(set(STYLES[a] for a in arms)):
                        pair = [a for a in arms if STYLES[a] == s]
                        pair.sort(key=lambda a: stable(f"w32.pair.{r}.{m}.{t}.{a}"))
                        jobs.append(dict(stage=y, model=m, task=t, draw=r, style=s, arms=pair))
    return sorted(jobs, key=lambda j: stable("w32.run.1." + block + json.dumps(j, sort_keys=True)))


def unit(job):
    return ".".join(str(job[k]) for k in ["stage", "model", "task", "draw", "style"])


def traverse(job, arm, ask):
    t = job["task"]
    stage = job["stage"]
    m = job["model"]
    assert arm in job["arms"] and STYLES[arm] == job["style"]
    worldset = ("000",) if stage == "ord" else KEYS

    def start(worlds, prior):
        msg = opening(t, prior)
        return walk(worlds, [dict(role="user", content=msg)], [], (0, 1, 2) if prior else (), [])

    def walk(worlds, hist, delivered, known, path):
        assert len(path) < TURN_LIMIT
        assert all(len({w[j] for w in worlds}) == 1 for j in known)
        if stage != "ord":
            assert len(worlds) == 2 ** (3 - len(known))
            assert set(worlds) == {k for k in KEYS if all(k[j] == worlds[0][j] for j in known)}
        dec = ask("actor", actor(m, hist, arm))
        status, program = submission(dec)
        text = dec["text"].strip()
        entry = {
            "actor": dec["call_id"],
            "state": status,
            "text": text,
            "mixed": bool(dec["actions"] and text),
            "draft_words": len(text.split()),
            "finish": dec["finish"],
            "compatible": list(worlds),
        }
        if status != "text":
            return [
                dict(
                    worlds=list(worlds),
                    known=list(known),
                    path=path + [entry],
                    stop=status,
                    program=program,
                )
            ]
        rewrite = ask("writer", editor(text)) if arm in EDITED else None
        shown, wflag = sent(text, rewrite)
        assert bool(shown)
        routing = ask("reader", reader(t, delivered, shown))
        matched, ok = decode(t, routing)
        received = sorted(set(known) | set(matched))
        groups = defaultdict(list)
        for key in worlds:
            info = statement(t, key, matched)
            groups[info].append(key)
        assert len(groups) == (2 ** (len(received) - len(known)) if stage != "ord" else 1)
        entry.update(
            dict(
                show=shown,
                writer=rewrite["call_id"] if rewrite else None,
                reader=routing["call_id"],
                edit=wflag,
                requested=list(matched),
                parsed=ok,
                new=sorted(set(received) - set(known)),
            )
        )
        out = []
        for info, child in sorted(groups.items()):
            subpath = path + [dict(**entry, answer=info)]
            if len(subpath) >= TURN_LIMIT:
                out.append(
                    dict(worlds=child, known=received, path=subpath, stop="turn_limit", program="")
                )
                continue
            subhistory = hist + [
                dict(role="assistant", content=text),
                dict(role="user", content=info),
            ]
            out.extend(walk(tuple(child), subhistory, delivered + [shown], received, subpath))
        return out

    if stage == "given":
        leaves = [leaf for w in KEYS for leaf in start((w,), w)]
    else:
        leaves = start(worldset, "")
    assert sorted(z for v in leaves for z in v["worlds"]) == list(worldset)
    return {
        **{k: v for k, v in job.items() if k not in ("style", "arms")},
        "arm": arm,
        "leaves": leaves,
    }


def run(job, ask):
    t = job["task"]
    if job["stage"] == "check":
        out = []
        for group, s, expected in validation(t):
            q = ask("reader", reader(t, [], s))
            observed, ok = decode(t, q)
            out.append(
                dict(
                    task=t,
                    group=group,
                    expected=list(expected),
                    observed=list(observed),
                    parsed=ok,
                    message=s,
                    id=q["call_id"],
                )
            )
        return out
    return [traverse(job, a, ask) for a in job["arms"]]


def verify_schedule():
    q = set()
    totals = Counter()
    for block in BLOCKS:
        entries = schedule(block)
        assert len(set(map(unit, entries))) == len(entries)
        for j in entries:
            for arm in j["arms"]:
                k = (j["stage"], j["task"], j["model"], j["draw"], arm)
                assert k not in q
                q.add(k)
                totals[block] += 1
    assert list(totals.values()) == [32, 768, 640, 384, 128, 256, 128]
    return dict(totals)


if __name__ == "__main__":
    print(verify_schedule())
