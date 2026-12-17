"""CommShift cell selection, balanced estimates and the CAR-bench disclosure check."""

from collections import Counter

from .common import average, close, group, require, rows, save, total, unique

ORDER = [
    "car",
    "tel",
    "bank",
    "air",
    "ret",
    "gaia",
    "userbench",
    "hil",
    "sql",
    "mediq",
    "agentclinic",
]
ARMS = ("base", "placebo")
METRICS = (
    "none_score",
    "spelling_score",
    "rule_score",
    "none_action",
    "spelling_action",
    "rule_action",
)
ID = ("setting", "panel", "model", "customer", "task")


def match(attempts, panel, coverage=0.80, audit=None):
    """Keep complete triples and intersect tasks after the coverage screen.

    When an outcome field is absent, its mean uses the observations available
    for that field. An entirely absent action measure removes the triple.
    """
    require(0 < coverage <= 1, "Coverage must be in (0,1]")
    by_cell = group(attempts, "model", "customer", "task", "arm")
    if len({r["setting"] for r in attempts}) != 1 or panel not in ("cap10", "plain"):
        raise ValueError("Use one benchmark setting and one comparison")
    measured = {}
    for (model, customer, task, arm), block in by_cell.items():
        observed = [r for r in block if r["value"] != ""]
        if not observed or arm not in (*ARMS, panel):
            continue
        measured.setdefault((model, customer, task), {})[arm] = (
            len(block),
            average(block, "score"),
            average(observed, "value"),
        )
    full = {k: v for k, v in measured.items() if len(v) == 3}
    require(full, f"No complete triples for {panel}")
    count = Counter(k[:2] for k in full)
    keep = {p for p, n in count.items() if n >= coverage * max(count.values())}
    support = Counter(task for m, c, task in full if (m, c) in keep)
    labels = {r["metric"] for r in attempts}
    require(len(labels) == 1, "Mixed action measures")
    result = []
    for (m, c, t), triple in sorted(full.items()):
        if (m, c) not in keep or support[t] != len(keep):
            continue
        record = dict(
            setting=attempts[0]["setting"],
            panel=panel,
            model=m,
            customer=c,
            task=t,
            action=next(iter(labels)),
        )
        for arm, series in zip((*ARMS, panel), ("none", "spelling", "rule")):
            n, s, a = triple[arm]
            record.update({series + "_trials": n, series + "_score": s, series + "_action": a})
        result.append(record)
    require(result, f"No common tasks for {panel}")
    if audit is not None:
        for (m, c), subset in sorted(group(attempts, "model", "customer").items()):
            relevant = [x for x in subset if x["arm"] in (*ARMS, panel)]
            audit.append(
                dict(
                    setting=attempts[0]["setting"],
                    panel=panel,
                    model=m,
                    customer=c,
                    available_trials=len(relevant),
                    tasks=len(group(relevant, "task")),
                    missing_action=sum(x["value"] == "" for x in relevant),
                    complete=count[m, c],
                    best=max(count.values()),
                    retained=int((m, c) in keep),
                    matched=sum(x["model"] == m and x["customer"] == c for x in result),
                )
            )
    return result


def validate_matched(rebuilt):
    ref = unique(rows("benchmarks/CommShift.csv"), *ID)
    observed = unique(rebuilt, *ID)
    require(ref.keys() == observed.keys(), "Matched row IDs disagree with archive")
    for k, r in ref.items():
        require(r["action"] == observed[k]["action"], f"Metric mismatch {k}")
        for field in (*METRICS, "none_trials", "spelling_trials", "rule_trials"):
            close(float(r[field]), observed[k][field], f"{k} {field}", 6e-9)


def mean_row(records):
    return {k: average(records, k) for k in METRICS}


def summarize(attempts, est, out):
    sets = group(attempts, "setting")
    order = group(rows("benchmarks/order.csv"), "setting", "panel")
    require({key for (key,) in sets} == set(ORDER), "Unexpected settings")
    unique(attempts, "setting", "model", "customer", "task", "arm", "draw")
    all_records, models, settings, audit = [], [], [], []
    for panel in ("cap10", "plain"):
        for setting in ORDER:
            selected = match(sets[setting,], panel, audit=audit)
            all_records.extend(selected)
            label = dict(setting=setting, panel=panel, action=selected[0]["action"])
            # Give each customer the same weight within a solver and task.
            cells = [
                dict(model=m, task=t, **mean_row(block))
                for (m, t), block in group(selected, "model", "task").items()
            ]
            for (model,), data in sorted(group(cells, "model").items()):
                models.append(dict(**label, model=model, tasks=len(data), **mean_row(data)))
            # Restore the archived pre-bootstrap ordering. It affects a finite
            # seeded simulation, never inclusion or the weight of a task.
            by_id = group(cells, "task")
            tasks = [
                r["task"] for r in sorted(order[setting, panel], key=lambda r: int(r["position"]))
            ]
            require(
                len(tasks) == len(by_id) and set(tasks) == {t for (t,) in by_id}, "Changed support"
            )
            per_task = [mean_row(by_id[t,]) for t in tasks]
            row = dict(
                **label,
                models=len(group(cells, "model")),
                tasks=len(per_task),
                **mean_row(per_task),
            )
            for arm in ("none", "spelling"):
                changes = [t["rule_score"] - t[arm + "_score"] for t in per_task]
                desc = f"{setting} / {panel} minus {arm}"
                interval = est.add(desc, changes)
                row["delta_" + arm] = interval["estimate"]
                if est.intervals:
                    row["low_" + arm] = interval["lower"]
                    row["high_" + arm] = interval["upper"]
                    est.add(desc + " (Appendix A sensitivity)", changes, repeats=10_000)
            settings.append(row)
    validate_matched(all_records)
    save(out / "CommShift.csv", all_records)
    save(out / "coverage.csv", audit)
    save(out / "table1_settings.csv", settings)
    save(out / "table6_models.csv", [r for r in models if r["panel"] == "cap10"])
    save(out / "models_both_rules.csv", models)
    strict = [r for r in models if r["panel"] == "cap10"]
    data = [r for r in settings if r["panel"] == "cap10"]

    def lower(r):
        return r["rule_score"] < min(r["spelling_score"], r["none_score"]) - 1e-8

    car = unique(rows("benchmarks/car_components.csv"), "task", "model", "arm")
    chosen = [
        (r["task"], r["model"])
        for r in all_records
        if r["setting"] == "car" and r["panel"] == "cap10"
    ]
    components = [
        dict(
            arm=a, **{k: average([car[t, m, a] for t, m in chosen], k) for k in ("state", "policy")}
        )
        for a in ("base", "placebo", "cap10")
    ]
    save(out / "car_components.csv", components)
    return dict(
        rows=len(all_records),
        settings=len(data),
        models=len({r["model"] for r in strict}),
        pairs=len(strict),
        lower_settings=sum(map(lower, data)),
        lower_pairs=sum(map(lower, strict)),
        lower_vs_none=sum(r["rule_score"] < r["none_score"] - 1e-8 for r in strict),
    )


def editors(out):
    trials = rows("benchmarks/routes.csv")
    unique(trials, "task", "arm", "draw")
    summary = []
    for (arm,), block in sorted(group(trials, "arm").items()):
        route = [r for r in block if r["reference_route"] == "True"]
        each = group(block, "task")
        require(
            len(each) == 100 and len({len(t) for t in each.values()}) == 1,
            "Incomplete route experiment",
        )
        summary.append(
            dict(
                arm=arm,
                tasks=len(each),
                trials=len(block),
                passed=total(block, "passed"),
                success=100 * average(block, "passed"),
                route_trials=len(route),
                words_on_route_tasks=average(route, "delivered_words"),
                draft_counts=total(route, "draft_marker"),
                sent_counts=total(route, "delivery_marker"),
            )
        )
    save(out / "car_editors.csv", summary)
    return {r["arm"]: r["success"] for r in summary}
