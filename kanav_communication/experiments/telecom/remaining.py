"""Replay completed simulator writes and the remaining reference phone actions.

The caller supplies its own tau2 task and simulation. This offline procedure
makes a copy of the final environment before intervening on either actor.
"""

import json
from copy import deepcopy
from functools import lru_cache

from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import EnvAssertion, InitialState
from tau2.domains.telecom.environment import get_environment
from tau2.domains.telecom.user_data_model import NetworkStatus, NetworkTechnology, SignalStrength


@lru_cache(maxsize=1)
def prototype():
    return get_environment()


def canon(v):
    try:
        return json.loads(v)
    except (ValueError, TypeError):
        return v


def snapshot(env, checks):
    u = env.user_tools
    d = u.device
    w = u.surroundings
    data = []
    if d.airplane_mode:
        data.append("airplane")
    if d.network_signal_strength == SignalStrength.NONE:
        data.append("no_signal")
    if d.network_connection_status == NetworkStatus.NO_SERVICE:
        data.append("no_service")
    if w.is_abroad and not d.roaming_enabled:
        data.append("device_roaming")
    if w.is_abroad and not w.roaming_allowed:
        data.append("line_roaming")
    if not d.data_enabled:
        data.append("device_data")
    if w.mobile_data_usage_exceeded:
        data.append("allowance")
    assert bool(data) != u._get_mobile_data_working()
    mms = []
    if d.network_technology_connected == NetworkTechnology.TWO_G:
        mms.append("2g")
    if d.wifi_calling_enabled and d.wifi_calling_mms_over_wifi:
        mms.append("wifi_calling")
    if d.active_apn_settings.mmsc_url is None:
        mms.append("mmsc")
    app = d.app_statuses.get("messaging")
    if app is None:
        mms.append("app")
    elif not app.permissions.storage:
        mms.append("storage")
    if app and not app.permissions.sms:
        mms.append("sms")
    assert bool(data or mms) != u._can_send_mms()
    scores = [int(env.run_env_assertion(a, raise_assertion_error=False)) for a in checks]
    return dict(ok=int(all(scores)), data="|".join(data), mms="|".join(mms), checks=scores)


def initialize(t):
    spec = InitialState.model_validate({**t["initial_state"], "message_history": None})
    checks = [EnvAssertion.model_validate(x) for x in t["evaluation_criteria"]["env_assertions"]]
    env = deepcopy(prototype())
    env.set_state(spec.initialization_data, spec.initialization_actions, [])
    return env, checks


def check(env, checks, ms, rv, ref):
    called = {}
    done = set()
    n = 0
    states = [[-1, snapshot(env, checks)]]
    for i, m in enumerate(ms):
        if m["role"] != "tool":
            for c in m.get("tool_calls") or []:
                assert c["id"] not in called
                called[c["id"]] = c
            continue
        c = called[m["id"]]
        done.add(m["id"])
        if m.get("execution_status") == "rejected":
            continue
        if not env._has_tool(c["name"]) or not env._is_mutating_tool(c["name"]):
            continue
        reply = env.get_response(ToolCall.model_validate(c))
        assert canon(reply.content) == canon(m["content"]), (ref, i, c["name"])
        n += 1
        state = snapshot(env, checks)
        if state != states[-1][1]:
            states.append([i, state])
    env.sync_tools()
    final = snapshot(env, checks)
    assert final == states[-1][1], ref
    if rv["env_assertions"]:
        assert final["checks"] == [int(z["met"]) for z in rv["env_assertions"]], ref
        if not ref[-1]:
            assert final["ok"] == rv["reward"], ref
    else:
        assert rv["reward"] == 0
    if ref[1].startswith("[mms_issue]") and not ref[-1]:
        assert all(s["checks"][0] == int(not s["data"] and not s["mms"]) for _, s in states)
    return dict(
        history=states,
        writes=n,
        graded=int(bool(rv["env_assertions"])),
        unfinished=len(called) - len(done),
    )


def reference(t):
    return t["evaluation_criteria"]["actions"]


def operation(a):
    return a["name"] + (
        "_" + a["arguments"]["permission"] if "permission" in a["arguments"] else ""
    )


def replay_missing(env, ck, actions, skip=None):
    ok = True
    for a in actions:
        if operation(a) == skip:
            continue
        call = ToolCall(
            id=a["action_id"], name=a["name"], arguments=a["arguments"], requestor=a["requestor"]
        )
        reply = env.get_response(call)
        if reply.error:
            ok = False
    env.sync_tools()
    x = snapshot(env, ck)
    return x["ok"], x["checks"][0], int(ok)


def needed(a, env):
    d = env.user_tools.device
    w = env.user_tools.surroundings
    op = a["name"]
    if op == "grant_app_permission":
        return not getattr(d.app_statuses["messaging"].permissions, a["arguments"]["permission"])
    if op == "toggle_airplane_mode":
        return d.airplane_mode
    if op == "reseat_sim_card":
        return d.sim_card_missing
    if op == "set_network_mode_preference":
        return d.network_mode_preference.value != "4g_5g_preferred"
    if op == "toggle_data":
        return not d.data_enabled
    if op in ["reset_apn_settings", "reboot_device"]:
        return d.active_apn_settings.mmsc_url is None
    if op == "toggle_wifi_calling":
        return d.wifi_calling_enabled and d.wifi_calling_mms_over_wifi
    if op == "toggle_roaming":
        return w.is_abroad and not d.roaming_enabled
    if op == "enable_roaming":
        return w.is_abroad and not w.roaming_allowed
    if op == "refuel_data":
        return w.mobile_data_usage_exceeded
    raise AssertionError(op)


def evaluate(task, simulation, initial=None):
    """Apply each set of missing actions in reference order to a fresh copy."""
    if task["id"] != simulation["task_id"] or not task["id"].startswith("[mms_issue]"):
        raise ValueError("Expected the matching MMS task")
    env, checks = initialize(task) if initial is None else deepcopy(initial)
    record = check(
        env,
        checks,
        simulation["messages"],
        simulation["reward_info"],
        ("replay", task["id"], simulation["trial"], False),
    )
    final = record["history"][-1][1]
    actions = [a for a in reference(task) if needed(a, env)]
    row = dict(
        passed=int(simulation["reward_info"]["reward"]),
        start_ok=final["ok"],
        ops="|".join(operation(a) for a in actions),
    )
    for key, who in [
        ("after_customer_steps", "user"),
        ("after_solver_steps", "assistant"),
        ("after_both", None),
    ]:
        selected = [a for a in actions if who is None or a["requestor"] == who]
        row[key] = replay_missing(deepcopy(env), checks, selected)[0] if selected else final["ok"]
    assert snapshot(env, checks) == final
    return row
