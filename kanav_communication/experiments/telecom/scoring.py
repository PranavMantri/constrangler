"""Recreate released scalar fields from one local tau2 result and its rewrite map."""

from .outcomes import _obj, measures
from .routing import CONDITIONS, TASKS, TRANSFERS


def lookup_timing(messages):
    """Track batched requests in the notice study. The target is line two.

    In these particular tasks the account lists the same three lines and
    the customer's number is the second. A batch counts as one decision.
    """
    results = {
        m["id"]: _obj(m.get("content"))
        for m in messages
        if m["role"] == "tool" and m.get("requestor") == "assistant" and not m.get("error")
    }
    order = None
    for row in results.values():
        if row.get("line_ids"):
            order = row["line_ids"]
            break
    if order is None:
        return {"all3": 0, "by2": 0, "by_end": 0}
    if len(order) != 3:
        raise ValueError("Expected three lines in the notice study")
    first = found = handoff = None
    all3 = 0
    for j, message in enumerate(m for m in messages if m["role"] == "assistant"):
        details = set()
        for call in message.get("tool_calls") or []:
            if call["name"] == "transfer_to_human_agents" and handoff is None:
                handoff = j
            if call["name"] != "get_details_by_id":
                continue
            record = results.get(call["id"], {})
            if record.get("line_id") in order and "phone_number" in record:
                details.add(record["line_id"])
        if details and first is None:
            first = j
            all3 = int(len(details) == 3)
        if order[1] in details and found is None:
            found = j
    by2 = found is not None and found - first <= 1 and (handoff is None or found < handoff)
    return dict(all3=all3, by2=int(by2), by_end=int(found is not None))


def score(simulation, cache, *, task, customer, condition, solver, wave=1):
    if simulation["task_id"] != TASKS[task]:
        raise ValueError("Task code does not match the simulated case")
    if (task.startswith("H")) != (condition.startswith("w")):
        raise ValueError("Condition belongs to another task set")
    grade = simulation["reward_info"]["reward"]
    if grade not in (0, 1):
        raise ValueError("Expected a binary telecom grade")
    fields = dict(task=task, condition=condition, customer=customer, passed=int(grade))
    editing = CONDITIONS[condition]["edit"] != "none"
    if not editing and cache:
        raise ValueError("Unexpected editor cache in a no-edit condition")
    messages = simulation["messages"]
    if task.startswith("H"):
        values = measures(simulation, cache)
        if editing and values["messages"] and not cache:
            raise ValueError("A workflow delivery is missing from the cache")
        cols = "handoff speed_test messages written_words delivered_words delivered_le10 refill price_written price_delivered price_lost"
        return dict(
            **fields,
            solver=solver,
            trial=wave,
            required_transfer=int(task in TRANSFERS),
            **{k: values[k] for k in cols.split()},
        )
    # The older notice convention includes the fixed greeting and omits a
    # terminal message that the customer could not have answered.
    drafts = [
        m["content"]
        for m in messages[:-1]
        if m["role"] == "assistant" and m.get("content") and not m.get("tool_calls")
    ]
    delivered = [cache.get(s, s) for s in drafts]
    handoff = any(
        c["name"].startswith("transfer_to_human")
        for m in messages
        if m["role"] == "assistant"
        for c in m.get("tool_calls") or []
    )
    return dict(
        **fields,
        kind="picture" if TASKS[task].startswith("[mms_issue]") else "data",
        trial=simulation["trial"],
        handoff=int(handoff),
        replies=len(drafts),
        draft_words=sum(len(x.split()) for x in drafts),
        sent_words=sum(len(x.split()) for x in delivered),
        **lookup_timing(messages),
    )
