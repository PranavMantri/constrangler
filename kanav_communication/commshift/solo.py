"""Appendix comparison without a responding user, separate from the matched screen."""

from statistics import fmean

from experiments.screen.solo import distinct

from .common import group, require, rows, save, unique


def summarize(out):
    trials = rows("benchmarks/solo.csv")
    unique(trials, "study", "task", "arm", "draw")
    sql = [trial for trial in trials if trial["study"] == "sql"]
    sql_ids = set(unique(sql, "task", "arm", "draw"))
    screen = [r for r in rows("benchmarks/attempts.csv") if r["setting"] == "sql"]
    require(sql_ids == set(unique(screen, "task", "arm", "draw")), "Missing SQL trials")
    mini = [trial for trial in trials if trial["study"] == "mini"]
    require(len(trials) == len(sql) + len(mini), "Unrecognized study")
    require({r["panel"] for r in sql} == {"shared", "other"}, "Unknown SQL wave")
    for block in group(mini, "task").values():
        both = {row["arm"] for row in block} == {"base", "plain"}
        expected = "paired" if both else "unpaired"
        require(all(row["panel"] == expected for row in block), "Incorrect programming panel")

    results = []
    for study, panel, sample, expected in [
        ("sql", "shared", [r for r in sql if r["panel"] == "shared"], 30),
        ("sql", "all", sql, 30),
        ("mini", "paired", [r for r in mini if r["panel"] == "paired"], 36),
    ]:
        groups = group(sample, "arm")
        task_ids = {r["task"] for r in sample}
        require(len(task_ids) == expected, "Unexpected number of tasks")
        for (arm,), block in sorted(groups.items()):
            require({r["task"] for r in block} == task_ids, "Incomplete task coverage")
            if panel == "shared":
                require(len(block) == len(task_ids), "Expected one trial per task")
            counts = {
                task: [distinct(row["events"].split()) for row in by_task]
                for (task,), by_task in group(block, "task").items()
            }
            results.append(
                dict(
                    study=study,
                    panel=panel,
                    arm=arm,
                    tasks=len(counts),
                    trials=len(block),
                    alternatives=sum(map(sum, counts.values())),
                    mean_per_task=fmean(fmean(v) for v in counts.values()),
                )
            )
    save(out / "solo_checks.csv", results)
    return {(r["study"], r["panel"], r["arm"]): r for r in results}
