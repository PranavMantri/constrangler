"""Score immediate tool-call timing under different reads of an identical prefix."""

import argparse
from math import exp, isfinite, sqrt
from statistics import fmean, median, stdev

from .common import close, group, require, rows, save, unique

PATHS = {
    "b0_00": "spelling",
    "q_08": "final_swap",
    "b1_15": "ten_words",
    "before": "control",
    "q_07": "earlier_swap",
    "q_15": "both_swaps",
}


EQUALITY_CHECKS = (
    ("q_15", "b0_15"),
    ("every_15", "b1_15"),
    ("q_00", "b0_00"),
    ("every_00", "b0_00"),
    ("before", "b0_00"),
)


def verify_paths(records):
    """Check controls and full-vocabulary probabilities in one intervention grid."""
    index = unique(records, "path")
    require(len(index) == 120, "Incomplete intervention grid")
    for row in records:
        logits = [float(row[k]) for k in ("open_logit", "wait_logit", "log_normalizer")]
        require(all(map(isfinite, logits)), "Non-finite token score")
        expected = exp(logits[0] / 0.6 - logits[2])
        p = float(row["probability"])
        require(0 <= p <= 1, "Invalid probability")
        close(p, expected, "Opening-token probability", 1e-5)
    for a, b in EQUALITY_CHECKS:
        require((a,) in index and (b,) in index, "Missing control path")
        for field in ("open_logit", "wait_logit", "log_normalizer", "probability"):
            require(
                float(index[a,][field]) == float(index[b,][field]),
                f"Replay control {a} differs from {b} in {field}",
            )
    return index


def explain(case):
    """Read a single example from the public token scores."""
    tasks = unique(rows("telecom/cases.csv"), "case")
    require((str(case),) in tasks, "Unknown case number")
    records = [r for r in rows("telecom/activation.csv") if r["case"] == str(case)]
    index = verify_paths(records)
    print(f"Replay case {case}  |  task {tasks[str(case),]['task']}")
    print("The first phone lookup has been requested. No result has arrived.")
    print("One token can start a second call. The other option shown is to wait.")
    print()
    print(
        f"{'Condition':<28} {'Open score':>11} {'Wait score':>11} {'P(open)':>10} {'P(wait)':>10}"
    )
    for key, label in (
        ("b0_00", "Spelling notice"),
        ("q_08", "Spelling + context swap"),
        ("b1_15", "Ten-word notice"),
        ("before", "Pre-notice control"),
    ):
        r = index[key,]
        opening, waiting = (float(r[k]) for k in ("open_logit", "wait_logit"))
        log_z = float(r["log_normalizer"])
        po, pw = exp(opening / 0.6 - log_z), exp(waiting / 0.6 - log_z)
        print(f"{label:<28} {opening:>11.3f} {waiting:>11.3f} {po:>10.2%} {pw:>10.2%}")
    print()
    print("The scores are logits. P(token) = exp(score / 0.6 - log_normalizer).")
    print("Other tokens also have probability, so these columns need not sum to 100%.")
    print("These are predictions at a single decision. Waiting is allowed.")


def summarize(out):
    data = rows("telecom/activation.csv")
    lookup = unique(rows("telecom/cases.csv"), "case")
    require(len({r["task"] for r in lookup.values()}) == 154, "Duplicate replay task")
    require(
        sorted(int(x["replay_order"]) for x in lookup.values()) == list(range(1, 155)),
        "Bad replay batch order",
    )
    unique(data, "case", "path")
    cases = group(data, "case")
    require(len(cases) == 154 and cases.keys() == lookup.keys(), "Bad case mapping")
    require(
        {int(k) for (k,) in cases} == set(range(1, 155)), "Case numbers must run from 1 through 154"
    )
    paths = {r["path"] for r in data}
    require(len(paths) == 120 and set(PATHS) <= paths, "Unknown intervention grid")
    scores = []
    for (n,), xs in sorted(cases.items(), key=lambda x: int(x[0][0])):
        verify_paths(xs)
        item = dict(case=int(n), task=lookup[n,]["task"])
        for x in xs:
            p = float(x["probability"])
            if x["path"] in PATHS:
                key = PATHS[x["path"]]
                item[key] = 100 * p
                item[key + "_margin"] = float(x["open_logit"]) - float(x["wait_logit"])
        scores.append(item)
    save(out / "figure3_cases.csv", scores)
    table = []
    for name in PATHS.values():
        differences = [x["spelling"] - x[name] for x in scores]
        gap = fmean(differences)
        half = 1.97559099 * stdev(differences) / sqrt(len(differences))  # t(153), two-sided 95%
        table.append(
            dict(
                path=name,
                case33=scores[32][name],
                mean=fmean(x[name] for x in scores),
                reduction=gap,
                low=gap - half,
                high=gap + half,
                median=median(differences),
                favored_call=sum(x[name + "_margin"] > 0 for x in scores),
                tied=sum(x[name + "_margin"] == 0 for x in scores),
                to_wait=sum(x["spelling_margin"] > 0 > x[name + "_margin"] for x in scores),
                to_call=sum(x["spelling_margin"] < 0 < x[name + "_margin"] for x in scores),
            )
        )
    save(out / "figure3_lookup.csv", table)
    return {r["path"]: r for r in table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect one archived Gemma decision.")
    parser.add_argument("--case", type=int, default=33, help="Case number from 1 through 154.")
    try:
        explain(parser.parse_args().case)
    except ValueError as exc:
        parser.error(str(exc))
