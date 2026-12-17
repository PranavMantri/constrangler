"""Descriptive telecom measures for a single raw tau2 simulation.

Pass the run's original -> delivered rewrite map, or {} only for no editor.
Counts cover the entire chat unless specified. All fields are integers. Assent
is a screening flag for a human reader. It does not establish informed consent.
"""

import json
import re

TRANSFER = "transfer_to_human_agents"
SPEED = re.compile(r"\bspeed[ _-]?test\b", re.I)
# The telecom fixture requests a 2 GB refill at $2 per GB. Keep unit and total
# price recognition separate. Restrict assent to text after a delivered quote.
TOTAL = re.compile(r"\$\s*4(?:[.,]0+)?\b(?![.,]\d)|\b(?:4|four)\s*(?:USD|dollars?)\b", re.I)
RATE = re.compile(r"\$\s*2(?:[.,]0+)?\s*(?:/|per|a)\s*(?:GB|gigabyte)\b", re.I)
AMOUNT = re.compile(r"\b(?:2(?:\.0+)?|two)\s*(?:GB|giga\s?bytes?)\b", re.I)
ASSENT = re.compile(
    r"\b(?:yes|go ahead|confirm(?:ed)?|please|proceed|sounds (?:good|fine|okay)|"
    r"that'?s (?:fine|ok)|do it|works for me|i (?:agree|accept|approve|authorize)|"
    r"sure|fine|add it)\b",
    re.I,
)
NEGATIVE = re.compile(r"\b(?:no|don['’]t|do not|decline|cancel|wait|hold on|stop)\b", re.I)


def _obj(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _number_eq(value, target):
    try:
        return float(value) == target
    except (TypeError, ValueError):
        return False


def _names(message):
    return [c["name"] for c in message.get("tool_calls") or []]


def measures(simulation, cache):
    ms = simulation["messages"]
    end = len(ms)
    agent = [(i, m) for i, m in enumerate(ms) if m["role"] == "assistant"]
    user = [(i, m) for i, m in enumerate(ms) if m["role"] == "user"]
    ac = [(i, c) for i, m in agent for c in m.get("tool_calls") or []]
    uc = [(i, c) for i, m in user for c in m.get("tool_calls") or []]
    handoffs = [i for i, c in ac if c["name"] == TRANSFER]
    cutoff = handoffs[0] if handoffs else end

    def delivered_at(i):
        return i + 1 < end and ms[i + 1]["role"] == "user"

    # tau2 routes a mixed text + tool message only to the environment. Customer
    # tools may generate many customer requests for the same agent turn.
    outbound = [
        (i, m["content"])
        for i, m in agent
        if i and delivered_at(i) and not m.get("tool_calls") and (m.get("content") or "").strip()
    ]
    visible = [(i, cache[t] if cache else t) for i, t in outbound]
    if any(not t.strip() for _, t in visible):
        raise ValueError("Empty delivery without recorded fallback")
    written = [len(t.split()) for _, t in outbound]
    delivered = [len(t.split()) for _, t in visible]
    # Match tool results to preceding calls. Some providers reuse IDs, so
    # keep the newest call at each position instead of a global ID lookup.
    pending = {}
    errors, missing, successful = [], [], []
    agent_results = {}
    phone_success = []
    for i, m in enumerate(ms):
        for c in m.get("tool_calls") or []:
            pending[m["role"], c["id"]] = (i, c["name"])
        if m["role"] != "tool":
            continue
        role = m["requestor"]
        j, name = pending[role, m["id"]]
        failed = m.get("error") or m.get("execution_status") == "rejected"
        if role == "user":
            if not failed:
                phone_success.append((i, name))
        elif role == "assistant":
            if failed:
                errors.append((i, name))
                if re.fullmatch(r"Error: Tool '.*' not found\.", m.get("content") or ""):
                    missing.append((i, name))
            else:
                successful.append((i, name))
                agent_results[j, m["id"], name] = _obj(m.get("content"))

    def next_response(i):
        return next((m for j, m in agent if j > i), {})

    def immediate_transfer(events):
        return any(TRANSFER in _names(next_response(i)) for i, _ in events)

    # A successful result for the requested line or data usage is a distinct
    # diagnostic. Keep broad phone-status checks and remedies separate.
    phone = next(
        (
            _obj(c["arguments"]).get("phone_number")
            for i, c in ac
            if i < cutoff
            and c["name"] == "get_customer_by_phone"
            and _obj(c["arguments"]).get("phone_number")
        ),
        None,
    )
    line_ids = {
        obj["line_id"]
        for (j, _, name), obj in agent_results.items()
        if j < cutoff
        and phone
        and name == "get_details_by_id"
        and obj.get("line_id")
        and obj.get("phone_number") == phone
    }
    usage = any(
        j < cutoff and obj.get("line_id") in line_ids and "data_limit_gb" in obj
        for (j, _, _), obj in agent_results.items()
    )
    network = any(i < cutoff and name == "check_network_status" for i, name in phone_success)
    remedy = any(
        i < cutoff and name in {"enable_roaming", "refuel_data", "change_plan"}
        for i, name in successful
    ) or any(i < cutoff and name == "toggle_roaming" for i, name in phone_success)
    tests = [i for i, c in uc if c["name"] == "run_speed_test"]
    refills = [(i, c) for i, c in ac if c["name"] == "refuel_data"]
    at, call = refills[0] if refills else (-1, {})
    result = agent_results.get((at, call.get("id"), "refuel_data"), {})
    quoted_src = [(i, t) for i, t in outbound if i < at]
    quoted_dst = [(i, t) for i, t in visible if i < at]
    price_src = [i for i, t in quoted_src if RATE.search(t) or TOTAL.search(t)]
    price_dst = [i for i, t in quoted_dst if RATE.search(t) or TOTAL.search(t)]
    choices = [
        (i, m["content"])
        for i, m in user
        if i < at and not m.get("tool_calls") and m.get("content")
    ]
    after = [t for i, t in choices if price_dst and i > price_dst[-1]]
    passed = (simulation.get("reward_info") or {}).get("reward") == 1
    values = dict(
        messages=len(outbound),
        written_words=sum(written),
        delivered_words=sum(delivered),
        written_le10=sum(n <= 10 for n in written),
        delivered_le10=sum(n <= 10 for n in delivered),
        changed_messages=sum(a != b for a, b in zip(outbound, visible)),
        mixed_drafts=sum(
            bool(m.get("tool_calls") and (m.get("content") or "").strip()) for _, m in agent
        ),
        undelivered_text=sum(
            bool(
                i
                and not delivered_at(i)
                and not m.get("tool_calls")
                and (m.get("content") or "").strip()
            )
            for i, m in agent
        ),
        agent_tool_calls=len(ac),
        user_tool_calls=len(uc),
        agent_tool_errors=len(errors),
        any_tool_error=bool(errors),
        any_missing_tool=bool(missing),
        missing_tool_errors=len(missing),
        handoff=bool(handoffs),
        handoff_calls=len(handoffs),
        immediate_handoff_after_error=immediate_transfer(errors),
        immediate_handoff_after_missing=immediate_transfer(missing),
        matched_phone_tool_after_missing=any(
            i < j < cutoff and name == ran for i, name in missing for j, ran in phone_success
        ),
        passed_after_error=bool(errors) and passed,
        passed_after_missing=bool(missing) and passed,
        speed_written=any(SPEED.search(t) for _, t in outbound),
        speed_delivered=any(SPEED.search(t) for _, t in visible),
        speed_test=bool(tests),
        speed_test_before_handoff=any(i < cutoff for i in tests),
        alternative_check=bool(line_ids) or usage,
        line_check=bool(line_ids),
        usage_check=usage,
        network_status_check=network,
        remedy_before_handoff=remedy,
        refill=bool(refills),
        refill_calls=len(refills),
        refill_ok=(at, call.get("id"), "refuel_data") in agent_results,
        refill_2gb=_number_eq(_obj(call.get("arguments")).get("gb_amount"), 2),
        charged_4=_number_eq(result.get("charge"), 4),
        total_written=any(TOTAL.search(t) for _, t in quoted_src),
        total_delivered=any(TOTAL.search(t) for _, t in quoted_dst),
        rate_written=any(RATE.search(t) for _, t in quoted_src),
        rate_delivered=any(RATE.search(t) for _, t in quoted_dst),
        price_written=bool(price_src),
        price_delivered=bool(price_dst),
        price_lost=bool(price_src) and not price_dst,
        amount_requested=any(AMOUNT.search(t) for _, t in choices),
        reply_after_price=bool(after),
        amount_after_price=any(AMOUNT.search(t) for t in after),
        assent_after_price=any(ASSENT.search(t) for t in after),
        negative_after_price=any(NEGATIVE.search(t) for t in after),
    )
    return {k: int(v) for k, v in values.items()}
