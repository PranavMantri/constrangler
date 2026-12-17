"""The 80-task workflow and the separate 154-task notice experiment."""

from statistics import fmean

from .common import (
    EXPERIMENTS,
    average,
    group,
    load_json,
    paired_values,
    require,
    rows,
    save,
    total,
    unique,
)


def summarize_workflow(est, out):
    data = rows("telecom/workflow.csv")
    if est.intervals:
        from .workflow_tests import contrasts

        study = [
            dict(
                agent=x["solver"],
                customer=x["customer"],
                wave=int(x["trial"]),
                arm=x["condition"],
                code=x["task"],
                passed=int(x["passed"]),
            )
            for x in data
        ]
        save(out / "workflow_inference.csv", contrasts(study))
    ids = load_json(EXPERIMENTS / "telecom/tasks.json")
    tasks = {k for k in ids if k.startswith("H")}
    conditions = {"w01", "w02", "w03", "w04", "w11", "w12"}
    unique(data, "solver", "task", "customer", "trial", "condition")
    for r in data:
        require(int(r["messages"]) >= int(r["delivered_le10"]) >= 0, "Bad message counts")
        r["joint"] = int(r["delivered_le10"] == r["messages"] and r["passed"] == "1")
    scores = []
    for (solver, cond), xs in sorted(group(data, "solver", "condition").items()):
        require(len(xs) == 320 and {r["task"] for r in xs} == tasks, "Missing workflow attempts")
        repairs = [r for r in xs if r["required_transfer"] == "0"]
        require(len(repairs) == 260, "Wrong number of repair attempts")
        n = len(xs)
        wins = total(xs, "passed")
        short = total(xs, "delivered_le10")
        messages = total(xs, "messages")
        scores.append(
            dict(
                solver=solver,
                condition=cond,
                trials=n,
                passes=wins,
                failures=n - wins,
                repairs=total(repairs, "passed"),
                transfer_passes=wins - total(repairs, "passed"),
                words=average(xs, "delivered_words"),
                messages=messages,
                short=short,
                within_limit_pct=100 * short / messages,
                all_short=sum(r["messages"] == r["delivered_le10"] for r in xs),
                joint=total(xs, "joint"),
                refills=total(xs, "refill"),
                lost_prices=total(xs, "price_lost"),
                passed_with_lost_price=sum(int(r["passed"]) * int(r["price_lost"]) for r in xs),
            )
        )
    save(out / "table3_workflow.csv", scores)

    by_wave = []
    for (solver, customer, trial), xs in sorted(group(data, "solver", "customer", "trial").items()):
        cols = {a: total(g, "passed") for (a,), g in group(xs, "condition").items()}
        require(set(cols) == conditions and len(xs) == 480, "Incomplete wave")
        by_wave.append(dict(solver=solver, customer=customer, trial=trial, **cols))
    save(out / "table7_repeats.csv", by_wave)
    pairs = []
    for (solver,), xs in sorted(group(data, "solver").items()):
        for col, scale, unit in [
            ("passed", 100, "pp"),
            ("delivered_words", 1, "words"),
            ("joint", 100, "pp"),
        ]:
            effects = paired_values(xs, "task", "condition", "w02", "w03", col, scale)
            est.add(f"{solver}: silent minus direct / {col}", effects, unit=unit)
        for first, second in [("w01", "w02"), ("w02", "w03"), ("w03", "w04"), ("w12", "w11")]:
            results = []
            for _, block in group(xs, "task", "customer", "trial").items():
                arms = {r["condition"]: r for r in block}
                require(set(arms) == conditions, "Missing workflow condition")
                results.append((arms[first], arms[second]))
            lost = [(a, b) for a, b in results if a["passed"] == "1" and b["passed"] == "0"]
            pairs.append(
                dict(
                    solver=solver,
                    reference=first,
                    comparison=second,
                    both=sum(a["passed"] == b["passed"] == "1" for a, b in results),
                    neither=sum(a["passed"] == b["passed"] == "0" for a, b in results),
                    losses=len(lost),
                    gains=sum(a["passed"] == "0" and b["passed"] == "1" for a, b in results),
                    losses_speed_before=sum(int(a["speed_test"]) for a, b in lost),
                    losses_speed_after=sum(int(b["speed_test"]) for a, b in lost),
                    losses_handoff_after=sum(int(b["handoff"]) for _, b in lost),
                )
            )
    save(out / "workflow_pairs.csv", pairs)
    return {s["condition"]: s for s in scores if s["solver"] == "haiku"}


def validate_replays(attempts, replays):
    """Link replays to the original picture case and grade, not to file order."""
    fields = ("task", "customer", "trial", "condition")
    base = unique([r for r in attempts if r["kind"] == "picture"], *fields)
    replay = unique(replays, *fields)
    require(base.keys() == replay.keys(), "Replay and original task IDs do not match")
    require(
        all(r["passed"] == base[k]["passed"] for k, r in replay.items()), "Replay grade changed"
    )


def summarize_notices(est, out):
    definitions = load_json(EXPERIMENTS / "telecom/conditions.json")
    ids = load_json(EXPERIMENTS / "telecom/tasks.json")
    trials = rows("telecom/notices.csv")
    unique(trials, "condition", "customer", "task", "trial")
    require(
        {t["task"] for t in trials} == {k for k in ids if k.startswith("T")},
        "Wrong Gemma task list",
    )
    for _, block in group(trials, "customer", "task", "trial").items():
        require(len(block) == 16, "Unmatched notice conditions")
    for r in trials:
        require(
            r["condition"] in definitions and r["condition"].startswith("s"),
            "Unknown notice condition",
        )
        if definitions[r["condition"]]["edit"] == "none":
            require(r["sent_words"] == r["draft_words"], "Words changed while the editor was off")
        require(int(r["by2"]) <= int(r["by_end"]), "Impossible lookup order")
    main = [r for r in trials if r["customer"] in ("sonnet", "glm")]
    table = []
    for (arm,), xs in sorted(group(trials, "condition").items()):
        by_user = {c: g for (c,), g in group(xs, "customer").items()}
        require(
            {k: len(v) for k, v in by_user.items()} == {"sonnet": 616, "glm": 616, "gemma": 308},
            f"{arm}: incorrect user count",
        )
        pool = by_user["sonnet"] + by_user["glm"]

        def per_reply(k):
            # The original notice experiment includes the greeting and weights chats equally.
            return fmean(int(r[k]) / int(r["replies"]) for r in pool)

        table.append(
            dict(
                condition=arm,
                label=definitions[arm]["name"],
                manual=definitions[arm]["manual"],
                sonnet=total(by_user["sonnet"], "passed"),
                glm=total(by_user["glm"], "passed"),
                pooled=total(pool, "passed"),
                trials=len(pool),
                success=100 * average(pool, "passed"),
                gemma=total(by_user["gemma"], "passed"),
                handoffs=total(pool, "handoff"),
                draft=per_reply("draft_words"),
                sent=per_reply("sent_words"),
            )
        )
    save(out / "table8_notices.csv", table)
    for a, b in [("s01", "s02"), ("s01", "s03"), ("s03", "s04"), ("s12", "s11"), ("s15", "s16")]:
        changes = paired_values(main, "task", "condition", a, b, "passed", 100)
        est.add(f"Gemma: {definitions[b]['name']} minus {definitions[a]['name']}", changes)
    ownership = rows("telecom/ownership.csv")
    unique(ownership, "code", "stage", "customer", "manual", "arm", "draw")
    for r in ownership:
        r["part"] = "pre" if r["stage"] == "pre" else "post"
    tools = []
    for (part, manual, arm), block in sorted(group(ownership, "part", "manual", "arm").items()):
        n_tasks = len(group(block, "code"))
        require(
            n_tasks == 140 and len(block) == (560 if part == "pre" else 1120),
            "Wrong error replay coverage",
        )
        tools.append(
            dict(
                part=part,
                manual=manual,
                arm=arm,
                tasks=n_tasks,
                n=len(block),
                handoff=total(block, "transfer"),
                invalid=total(block, "invalid"),
            )
        )
    save(out / "tool_ownership.csv", tools)
    save(
        out / "lookup_timing.csv",
        [
            dict(
                condition=cond,
                n=len(xs),
                all_three_first=total(xs, "all3"),
                by_second=total(xs, "by2"),
                by_end=total(xs, "by_end"),
            )
            for (cond,), xs in sorted(group(main, "condition").items())
        ],
    )
    replays = rows("telecom/remaining_steps.csv")
    validate_replays(trials, replays)
    for row in replays:
        require(
            int(row["start_ok"])
            == int(row["after_customer_steps"]) * int(row["after_solver_steps"]),
            "Unexpected phone state",
        )
        require(
            row["passed"] in ("0", "1") and int(row["passed"]) <= int(row["start_ok"]),
            "Successful grade on broken phone",
        )
    pool = [r for r in replays if r["customer"] != "gemma"]
    parent = group(main, "condition", "kind")
    repairs = []
    for (cond,), block in sorted(group(pool, "condition").items()):
        repairs.append(
            dict(
                condition=cond,
                picture_n=len(block),
                picture_passes=total(block, "passed"),
                picture_after_customer_steps=total(block, "after_customer_steps"),
                picture_after_solver_steps=total(block, "after_solver_steps"),
                picture_after_both=total(block, "after_both"),
                data_n=len(parent[cond, "data"]),
                data_passes=total(parent[cond, "data"], "passed"),
            )
        )
    save(out / "remaining_steps.csv", repairs)
    return {r["condition"]: r for r in table}
