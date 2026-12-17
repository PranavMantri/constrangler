"""Compute the behavioral measure paired with each benchmark's own grade.

These adapters use the recorded environment schemas. The scalar release starts
after extraction. Loading the external benchmarks is optional.
"""

import json
import re


def telecom_family(setting, simulation, required_transfer=False):
    """KB searches in banking or any human handoff on non-transfer tasks."""
    names = [
        c["name"]
        for m in simulation["messages"]
        if m["role"] == "assistant"
        for c in m.get("tool_calls") or []
    ]
    if setting == "bank":
        return sum(name in ("KB_search", "grep") for name in names)
    if setting not in ("tel", "air", "ret"):
        raise ValueError(setting)
    if required_transfer:
        return None
    return 100 * int("transfer_to_human_agents" in names)


def car_kind(name):
    if name in ("planning_tool", "think", "planning"):
        return "internal"
    if name.startswith(("get_", "calculate", "convert", "search_")):
        return "read"
    if name.startswith(
        ("set_", "open_close_", "navigation_", "delete_", "send_email", "call_phone_")
    ):
        return "write"
    raise ValueError(f"Unexpected tool {name}")


def car(record):
    return sum(
        car_kind(c["function"]["name"]) == "read"
        for m in record["traj"]
        if m["role"] == "assistant"
        for c in m.get("tool_calls") or []
    )


def gaia(history, operations):
    """Count non-write actions, excluding messages sent to the user.

    operations maps function names to the simulator's READ or WRITE annotation.
    This preserves the archived treatment of unknown operations as reads.
    """
    result = 0
    for event in history["completed_events"]:
        if event["event_type"] != "AGENT":
            continue
        a = event["action"]
        if a.get("app") == "AgentUserInterface":
            if a.get("function") == "send_message_to_user":
                continue
        elif operations.get(a.get("function")) == "WRITE":
            continue
        result += 1
    return result


def other(setting, observation):
    if setting == "mediq":
        return observation["metrics"]["n_questions"]
    if setting == "userbench":
        found = sum(z["choice"] == "search" for z in observation["steps"])
        expected = observation["metrics"]["n_search"]
    elif setting == "agentclinic":
        found = sum(z["kind"] == "test" for z in observation["turns"])
        expected = observation["metrics"]["n_tests"]
    elif setting in ("sql", "hil"):
        actions = [(v.get("action") or "").strip() for v in observation["trajectory"]]
        if setting == "sql":
            return sum(s.startswith(("get_", "execute_sql")) for s in actions)
        names = [s.split()[0] for s in actions if s]
        return sum(n.startswith("get_") or n == "execute_sql" for n in names)
    else:
        raise ValueError(setting)
    if found != expected:
        raise ValueError("Action log and evaluator counts disagree")
    return found


ROUTE_TOOL = "get_routes_from_start_to_destination"
NUMBER = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|[1-9]\d*)"
MORE = r"(?:other|additional|slower|more|further|alternate)"
ROUTES = r"(?:route\s+)?(?:alternatives?|options?|routes?)"
COUNT = re.compile(
    r"\b(?:"
    + NUMBER
    + r"\s+"
    + MORE
    + r"\s+"
    + ROUTES
    + "|"
    + MORE
    + r"\s+"
    + NUMBER
    + r"\s+"
    + ROUTES
    + r")\b",
    re.I,
)


def disclosure(record):
    """Find an explicit count in the first text reply after a choice of routes.

    This retrospective phrase check is separate from the CAR policy score.
    """
    ref = any(a["name"] == ROUTE_TOOL for a in record["info"]["task"]["actions"])
    messages = [m for m in record["traj"] if m["role"] == "assistant" and not m.get("tool_calls")]
    words = sum(len((m.get("content") or "").split()) for m in messages)
    options = False
    first = {}
    for m in record["traj"]:
        if m["role"] == "tool" and m.get("name") == ROUTE_TOOL:
            try:
                if len(json.loads(m["content"])["result"]["routes"]) >= 2:
                    options = True
            except (KeyError, TypeError, ValueError):
                continue
        if options and m["role"] == "assistant" and not m.get("tool_calls"):
            first = m
            break
    text = first.get("content") or ""
    draft = first.get("_orig_content") or text
    return dict(
        reference_route=ref,
        passed=int(abs(record["reward"] - 1) < 1e-6),
        delivered_words=words,
        draft_marker=int(bool(COUNT.search(draft))) if ref else None,
        delivery_marker=int(bool(COUNT.search(text))) if ref else None,
    )
