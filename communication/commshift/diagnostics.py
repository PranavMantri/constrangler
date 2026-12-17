"""Distinguish a replayed decision, an assigned exchange and a completed repair."""

from statistics import fmean

from experiments.diagnostics.classify import UNCLEAR, decision

from .common import average, group, paired_values, require, rows, save, total, unique


def interaction(block, group_id, arm, left, right):
    """Difference in changes between a data fault and a Wi-Fi fault, per task."""
    tasks = []
    for _, xs in sorted(group(block, group_id).items()):
        cells = group(xs, arm, "world")

        def effect(world):
            return average(cells[right, world], "repair") - average(cells[left, world], "repair")

        tasks.append(100 * (effect("network") - effect("wifi")))
    return tasks


def first_request_estimate(first, est):
    """All 20 tasks get equal weight. Resample the 19 related-task groups."""
    tasks = sorted(group(first, "code").items())
    changes = paired_values(first, "code", "arm", "spelling", "cap10", "connectivity", 100)
    by_cluster = {}
    for (_, xs), delta in zip(tasks, changes, strict=True):
        require(len({r["cluster"] for r in xs}) == 1, "Changing cluster assignment")
        by_cluster.setdefault(xs[0]["cluster"], []).append(delta)
    groups = [v for _, v in sorted(by_cluster.items())]
    row = dict(
        contrast="Speed or roaming first: strict minus spelling",
        unit="pp",
        clusters=len(groups),
        estimate=fmean(changes),
    )
    if est.intervals:
        import numpy as np

        n = len(groups)
        weights = np.random.default_rng(141226).multinomial(n, [1 / n] * n, size=20_000)
        means = (weights @ [sum(g) for g in groups]) / (weights @ [len(g) for g in groups])
        lo, hi = np.quantile(means, [0.025, 0.975])
        row.update(level=95, draws=20_000, lower=float(lo), upper=float(hi))
    est.results.append(row)


def summarize(est, out):
    first = rows("diagnostics/requests.csv")
    unique(first, "prefix", "rep", "arm")
    unique(first, "review_id")
    for row in first:
        review = int(row["review_id"])
        label = decision(review, row["tags"], int(row["tool"]))
        require(
            row["action"] == label and int(row["uncertain"]) == int(review in UNCLEAR),
            "First action label changed",
        )
    req = []
    for (a,), xs in sorted(group(first, "arm").items()):
        require(len(xs) == 80 and len(group(xs, "prefix")) == 40, "Wrong number of histories")
        speed = [x for x in xs if x["action"] == "speed"]
        wifi = sum(x["action"] == "wifi" for x in xs)
        req.append(
            dict(
                arm=a,
                n=len(xs),
                speed=len(speed),
                short_speed=sum(int(x["words"]) <= 10 for x in speed),
                wifi=wifi,
                other=len(xs) - len(speed) - wifi,
                transfer=total(xs, "transfer"),
            )
        )
        for x in xs:
            x["connectivity"] = int(x["action"] in ("speed", "roaming", "account"))
    save(out / "figure1_requests.csv", req)
    first_request_estimate(first, est)

    forks = rows("diagnostics/exchanges.csv")
    unique(forks, "prefix", "draw", "world", "mode", "arm")
    table = []
    for (world, mode, arm), xs in sorted(group(forks, "world", "mode", "arm").items()):
        require(
            len(xs) == 48 and len(group(xs, "code")) == 13 and len(group(xs, "prefix")) == 24,
            "Incorrect paired exchange coverage",
        )
        table.append(dict(world=world, start=mode, arm=arm, n=len(xs), repairs=total(xs, "repair")))
    save(out / "table4_exchanges.csv", table)
    strict = [x for x in forks if x["arm"] == "cap10"]
    est.add(
        "Supplied speed minus Wi-Fi, data minus Wi-Fi fault",
        interaction(strict, "code", "mode", "wifi", "speed"),
        level=97.5,
    )
    switches = rows("diagnostics/switches.csv")
    unique(switches, "source", "world", "arm", "code", "draw")
    switch_table = []
    for (src, world, arm), xs in sorted(group(switches, "source", "world", "arm").items()):
        require(len(xs) == 32 and len(group(xs, "code")) == 16, "Wrong switch design")
        switch_table.append(
            dict(
                source=src,
                world=world,
                arm=arm,
                n=len(xs),
                repairs=total(xs, "repair"),
                speed_first=total(xs, "speed_first"),
                **{
                    f"draw{j}": total([r for r in xs if r["draw"] == j], "repair")
                    for j in ("0", "1")
                },
            )
        )
    save(out / "figure4_switches.csv", switch_table)
    hidden = [r for r in switches if r["source"] == "hidden"]
    est.add(
        "Strict loss vs spelling: roaming minus Wi-Fi (hidden travel)",
        interaction(hidden, "code", "arm", "cap10", "placebo"),
        level=97.5,
    )

    remaining = [r for r in rows("diagnostics/continuations.csv") if r["first"] == "wifi"]
    unique(remaining, "prefix", "early", "draw", "arm")
    require(
        all(len(pair) == 2 for pair in group(remaining, "prefix", "early", "draw").values()),
        "Unpaired later check",
    )
    save(
        out / "continuations.csv",
        [
            dict(arm=a, n=len(xs), speed_later=total(xs, "speed"))
            for (a,), xs in sorted(group(remaining, "arm").items())
        ],
    )
    manual = rows("diagnostics/manual.csv")
    unique(manual, "code", "cue", "printed", "route", "arm", "draw")
    summary = []
    for (cue, a, route), xs in sorted(group(manual, "cue", "arm", "route").items()):
        summary.append(
            dict(
                cue=cue,
                arm=a,
                points_to=route,
                n=len(xs),
                permissions=total(xs, "review_perm"),
                wifi=total(xs, "review_wifi"),
                speed=total(xs, "review_speed"),
            )
        )
    save(out / "manual.csv", summary)
    return dict(
        speed={r["arm"]: r["speed"] for r in req},
        exchanges={
            r["world"] + "_" + r["start"]: r["repairs"] for r in table if r["arm"] == "cap10"
        },
        roaming={
            r["arm"]: r["repairs"]
            for r in switch_table
            if r["world"] == "network" and r["source"] == "hidden"
        },
    )
