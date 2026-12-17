"""The 24-function planning comparison and the separate 32-function ceiling."""

import json
from collections import Counter
from copy import deepcopy
from itertools import combinations, product

from experiments.coding24.chat import TASK_BANK
from experiments.coding32 import mirror, oracle, specs

from .common import (
    DATA,
    EXPERIMENTS,
    average,
    group,
    load_json,
    paired_values,
    program_interval,
    require,
    rows,
    save,
    total,
    unique,
)

PROFILES = tuple("".join(p) for p in product("01", repeat=3))
ARMS = ("base", "placebo", "literal", "plain", "bare", "cap10")


def planning(est, out):
    data = rows("coding/planning.csv")
    unique(data, "model", "task", "trial", "arm")
    require({r["task"] for r in data} == set(TASK_BANK), "Wrong task bank")
    for r in data:
        tests = r["tests"]
        require(
            len(tests) == len(TASK_BANK[r["task"]]["inputs"]) and set(tests) <= {"0", "1"},
            "Incomplete coding tests",
        )
        require(int(r["passed"]) == int("0" not in tests), "Inconsistent test grade")
        require(sum(map(int, r["word_counts"].split())) == int(r["words"]), "Word count changed")
    expected = (
        "none",
        "placebo",
        "concise0",
        "anth25100",
        "plain",
        "cap10",
        "always_placebo",
        "always_plain",
        "only_after_plain",
    )
    by_arm = group(data, "arm")
    for _, runs in group(data, "model", "task", "trial").items():
        require({r["arm"] for r in runs} == set(expected), "Missing planning comparison")
    table = []
    for arm in expected:
        xs = by_arm[arm,]
        require(len(xs) == 288 and len(group(xs, "task")) == 24, "Incomplete coding trials")
        table.append(
            dict(
                arm=arm,
                trials=len(xs),
                words=average(xs, "words"),
                passes=total(xs, "passed"),
                score=100 * average(xs, "passed"),
                planned_questions=average(xs, "questions"),
            )
        )
    save(out / "table2_instructions.csv", table[:6])
    save(out / "planning.csv", table[6:])
    for left, right in [
        ("none", "anth25100"),
        ("placebo", "anth25100"),
        ("none", "cap10"),
        ("always_plain", "only_after_plain"),
    ]:
        est.add(
            f"24 functions: {right} minus {left}",
            paired_values(data, "task", "arm", left, right, "passed", 100),
        )
    return {r["arm"]: r for r in table}


def equivalent(x, y, tol=1e-6):
    """Compare recorded test answers recursively, keeping booleans distinct from integers."""
    if type(x) in (int, float) and type(y) in (int, float):
        return abs(x - y) <= tol
    if type(x) is not type(y):
        return False
    if isinstance(x, list):
        return len(x) == len(y) and all(equivalent(a, b, tol) for a, b in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equivalent(x[k], y[k], tol) for k in x)
    return x == y


def verify_targets(targets):
    """Each pair must disagree on a shared input, even allowing grading tolerance."""
    pairs = 0
    for task, outputs in targets.items():
        require(set(outputs) == set(PROFILES) and all(len(v) == 8 for v in outputs.values()), task)
        for a, b in combinations(PROFILES, 2):
            require(
                not equivalent(outputs[a], outputs[b], 2e-6),
                f"Indistinguishable targets: {task}, {a}, {b}",
            )
            pairs += 1
    return pairs


def audited_match(record, targets):
    """Regrade saved outputs only. This path never executes a model's code."""
    require(len(record["returned"]) == len(record["outputs"]) == 8, "Wrong test count")
    if record["returned"] != "11111111":
        return ""
    winners = [p for p, v in targets.items() if equivalent(record["outputs"], v)]
    require(len(winners) <= 1, "Ambiguous test suite")
    return winners[0] if winners else ""


def compatible(profile, answers):
    """All equally likely profiles that would have sent the same answers."""
    observed = set()
    for mask in answers:
        require(len(mask) == 3 and set(mask) <= {"0", "1"}, "Bad disclosure mask")
        observed.update(i for i, bit in enumerate(mask) if bit == "1")
    return {p for p in PROFILES if all(p[i] == profile[i] for i in observed)}


def count_tree(paths, programs):
    """One action history per leaf. Each submitted function can serve at most one profile."""
    covered = set()
    totals = Counter()
    for leaf in paths:
        people = leaf["profiles"].split()
        require(
            people and len(set(people)) == len(people) and not covered.intersection(people),
            "A profile occurs twice in the same tree",
        )
        require(
            set(people) == compatible(people[0], leaf["answers"].split()),
            "Invalid answer partition",
        )
        covered.update(people)
        totals["maximum"] += 1
        if leaf["program"]:
            winner, old = programs[leaf["task"], leaf["program"]]
            totals["original"] += int(old in people)
            totals["audited"] += int(winner in people)
            # These are failure assignments, not unique program strings.
            totals["other_profile"] += (len(people) - 1) * int(winner in people)
    require(covered == set(PROFILES), "Incomplete profile partition")
    return {k: totals[k] for k in ("original", "audited", "maximum", "other_profile")}


def audited_targets():
    """Evaluate both authored implementations on the actual serialized inputs.

    Key sorting changed the insertion order seen by qualifiers. Preserve the
    original file and compute an audited copy instead of changing the fixture.
    """
    suite = load_json(EXPERIMENTS / "coding32/scenarios.json")
    require(suite["tasks"] == specs.S, "Task bank drift")
    targets = deepcopy(suite["outputs"])
    corrections = []
    for task, inputs in suite["inputs"].items():
        for profile in PROFILES:
            for i, args in enumerate(inputs):
                expected = oracle.result(task, profile, deepcopy(args))
                check = mirror.evaluate(task, profile, deepcopy(args))
                require(
                    equivalent(expected, check), f"Reference disagreement: {task}, {profile}, {i}"
                )
                old = targets[task][profile][i]
                if not equivalent(expected, old):
                    require(
                        task == "qualifiers" and sorted(expected) == sorted(old),
                        "Unexpected grading change",
                    )
                    corrections.append(
                        dict(
                            task=task,
                            profile=profile,
                            input_index=i,
                            original=json.dumps(old),
                            audited=json.dumps(expected),
                        )
                    )
                    targets[task][profile][i] = expected
    return targets, corrections


def ceiling(est, out):
    targets, corrections = audited_targets()
    save(out / "grading_corrections.csv", corrections)
    pairs = verify_targets(targets)
    programs = {}
    with (DATA / "coding/outputs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            task = item["task"]
            key = task, item["program"]
            require(
                key not in programs and item["original"] in (*PROFILES, ""),
                "Invalid submission record",
            )
            programs[key] = audited_match(item, targets[task]), item["original"]
    leaves = rows("coding/branches.csv")
    unique(leaves, "task", "model", "arm", "draw", "leaf")
    trees = group(leaves, "task", "model", "arm", "draw")
    require(set(trees) == set(product(targets, ("h", "s"), ARMS, ("0", "1"))), "Missing tree")
    require(
        set(programs) == {(x["task"], x["program"]) for x in leaves if x["program"]},
        "Program mismatch",
    )
    counts = []
    for (task, m, arm, draw), xs in sorted(trees.items()):
        counts.append(dict(task=task, model=m, arm=arm, draw=draw, **count_tree(xs, programs)))
    save(out / "coding_trees.csv", counts)

    def totals(xs):
        return dict(
            profiles=8 * len(xs),
            **{k: total(xs, k) for k in ("original", "audited", "maximum", "other_profile")},
        )

    table = [dict(arm=a, **totals([r for r in counts if r["arm"] == a])) for a in ARMS]
    save(out / "table5_programs.csv", table)
    functions = []
    for (t,), xs in sorted(group(counts, "task").items()):
        row = {"task": t}
        for arm in ARMS:
            ran = [x for x in xs if x["arm"] == arm]
            row[arm + "_Q"] = total(ran, "maximum")
            row[arm + "_A"] = total(ran, "audited")
        functions.append(row)
    save(out / "table9_functions.csv", functions)
    save(
        out / "coding_by_solver.csv",
        [
            dict(model=m, arm=a, **totals(xs))
            for (m, a), xs in sorted(group(counts, "model", "arm").items())
        ],
    )
    for metric in ("maximum", "original", "audited"):
        effect = paired_values(counts, "task", "arm", "placebo", "cap10", metric, 100 / 8)
        est.add(
            "32 functions: strict minus spelling / " + metric,
            effect,
            level=99,
            interval=program_interval,
        )
    for grade in ("original", "audited"):
        gaps = []
        for _, xs in sorted(group(counts, "task").items()):
            baseline = average([r for r in xs if r["arm"] == "base"], grade)
            bound = average([r for r in xs if r["arm"] == "cap10"], "maximum")
            gaps.append(100 * (baseline - bound) / 8)
        est.add(f"32 functions: {grade} no-rule passes minus strict maximum", gaps)
    return dict(
        pairs=pairs, trees=len(trees), programs=len(programs), by_arm={r["arm"]: r for r in table}
    )
