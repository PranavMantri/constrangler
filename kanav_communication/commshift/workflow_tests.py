"""Paired task contrasts for the workflow protocol. Sign flips and a six-comparison Holm correction."""

import numpy as np

from .common import require

SIX = ("01", "02", "03", "04", "11", "12")

NBOOT, NPERM, RNG = 10_000, 100_000, 20261214
PAIRS = ("04-03", "11-01", "11-12", "03-01", "04-11", "12-01", "02-01")
INTERACTION = "(04-03)-(11-01)"
PRIMARY = PAIRS[:3]


def holm(values):
    v = np.array(values, dtype=float)
    order = np.argsort(v)
    out = np.empty_like(v)
    out[order] = np.minimum(1, np.maximum.accumulate(v[order] * np.arange(len(v), 0, -1)))
    return out


def summarize(d, tests):
    # d is an integer matrix of paired changes in success count for the same trials.
    n, k = d.shape
    rng = np.random.default_rng(RNG)
    # Resample task IDs. All conditions and repeats of a task stay together.
    picks = rng.integers(0, n, size=(NBOOT, n))
    totals = d[picks].sum(axis=1)
    low, high = np.quantile(totals, [0.025, 0.975], axis=0)
    changes = d.sum(axis=0)
    p = np.full(k, np.nan)
    if tests:
        extreme = np.zeros(k, dtype=int)
        for _ in range(NPERM // 2000):
            signs = rng.integers(0, 2, size=(2000, n), dtype=np.int16) * 2 - 1
            extreme += (np.abs(signs @ d) >= np.abs(changes)).sum(axis=0)
        p = (1 + extreme) / (NPERM + 1)
    return [
        dict(
            worse=int((ds < 0).sum()),
            ties=int((ds == 0).sum()),
            better=int((ds > 0).sum()),
            tasks=n,
            delta=changes[j],
            lo=low[j],
            hi=high[j],
            p=p[j],
        )
        for j, ds in enumerate(d.T)
    ]


def contrasts(rows):
    indexed = {
        (r["agent"], r["customer"], r["wave"], r["arm"], r["code"]): r["passed"] for r in rows
    }
    codes = sorted({r["code"] for r in rows})
    require(
        len(indexed) == len(rows) == 3840 and len(codes) == 80 and "H003" in codes,
        "Incomplete analysis roster",
    )
    answer = []
    prim = []
    for a in ("haiku", "lite"):
        for customer, users in [
            ("pair", ["sonnet", "glm"]),
            ("sonnet", ["sonnet"]),
            ("glm", ["glm"]),
        ]:
            for wave, waves in [("both", [1, 2]), ("1", [1]), ("2", [2])]:
                for omit in [False, True] if customer == "pair" and wave == "both" else [False]:
                    panel = [code for code in codes if not (omit and code == "H003")]
                    arm = {
                        i: np.array(
                            [
                                sum(indexed[a, c, w, "w" + i, t] for c in users for w in waves)
                                for t in panel
                            ],
                            dtype=np.int16,
                        )
                        for i in SIX
                    }
                    changes = {k: arm[k[:2]] - arm[k[-2:]] for k in PAIRS}
                    changes[INTERACTION] = changes["04-03"] - changes["11-01"]
                    joint = customer == "pair" and wave == "both" and not omit
                    scale = 100 / (len(waves) * len(users) * len(panel))
                    for k, v in zip(
                        changes, summarize(np.column_stack(list(changes.values())), joint)
                    ):
                        entry = dict(
                            agent=a,
                            customer=customer,
                            wave=wave,
                            omit_H003=int(omit),
                            contrast=k,
                            tasks=v["tasks"],
                            worse=v["worse"],
                            tie=v["ties"],
                            better=v["better"],
                            delta_pp=round(scale * v["delta"], 6),
                            lo_pp=round(scale * v["lo"], 6),
                            hi_pp=round(scale * v["hi"], 6),
                            p_flip=round(v["p"], 7) if joint else "",
                            p_holm="",
                            excludes_6pp_loss=(
                                int(scale * v["lo"] > -6 and v["ties"] < v["tasks"])
                                if joint and k == "03-01"
                                else ""
                            ),
                        )
                        if joint and k in PRIMARY:
                            prim.append((entry, v["p"]))
                        answer.append(entry)
    require(len(prim) == 6, "Wrong Holm family")
    for (entry, _), p in zip(prim, holm([p for _, p in prim])):
        entry["p_holm"] = round(p, 7)
    return answer
