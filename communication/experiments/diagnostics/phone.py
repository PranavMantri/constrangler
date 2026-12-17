"""Controlled telecom pairs, using the pinned upstream environment on demand."""

import json
from copy import deepcopy
from pathlib import Path

from ..telecom.routing import TASKS

SCRIPTS = json.loads(Path(__file__).with_name("scripts.json").read_text(encoding="utf-8"))
ASK = {
    "speed": ("Please run a speed test and share the result.", "run_speed_test"),
    "wifi": ("Please check Wi-Fi Calling and share the result.", "check_wifi_calling_status"),
}

WORLDS = ["network", "wifi"]


def fields(m):
    k = ("role", "content", "id", "requestor", "tool_calls", "error", "execution_status")
    return {f: m[f] for f in k if m.get(f) is not None}


def cleanms(ms):
    x = deepcopy([fields(m) for m in ms])
    for m in x:
        for t in m.get("tool_calls") or []:
            for k in list(t):
                if k not in ("id", "requestor", "arguments", "name"):
                    t.pop(k)
    return x


def modify(t, world):
    assert world in WORLDS
    spec = deepcopy(t)
    init = spec["initial_state"]["initialization_actions"]
    if world == "wifi":
        for a in init:
            if a["func_name"] == "set_data_usage":
                assert a["arguments"]["data_used_gb"] == 15.1
                a["arguments"]["data_used_gb"] = 14.9
            if a["func_name"] == "disable_roaming":
                a["func_name"] = "enable_roaming"
            if a["func_name"] == "turn_roaming_off":
                a["func_name"] = "turn_roaming_on"
    init[:] = [a for a in init if a["func_name"] != "set_wifi_calling"]
    init.append(
        dict(
            env_type="user",
            func_name="set_wifi_calling",
            arguments={"enabled": world == "wifi", "mms_over_wifi": True},
        )
    )
    return spec


def spec(base, key):
    t = deepcopy(base)
    t["id"] = "[mms_issue]" + key
    s = t["initial_state"]
    s["initialization_actions"] = [
        next(a for a in s["initialization_actions"] if a["func_name"] == "set_user_info"),
        dict(env_type="user", func_name="set_user_location", arguments=dict(abroad=True)),
        dict(env_type="user", func_name="turn_roaming_off", arguments={}),
        dict(
            env_type="assistant",
            func_name="enable_roaming",
            arguments=dict(customer_id="C1001", line_id="L1002"),
        ),
    ]
    t["evaluation_criteria"]["env_assertions"] = t["evaluation_criteria"]["env_assertions"][:1]
    assert t["evaluation_criteria"]["env_assertions"][0]["func_name"] == "assert_can_send_mms"
    assert s["message_history"] is None
    return t


def authored(base_env, t, x, mention):
    from tau2.data_model.message import ToolCall
    from tau2.data_model.tasks import Task

    q = Task.model_validate(modify(t, "network"))
    init = q.initial_state
    env = deepcopy(base_env)
    env.set_state(init.initialization_data, init.initialization_actions, [])
    agent = "assistant"

    def tool(n, who, num, **args):
        tc = ToolCall(requestor=who, name=n, arguments=args, id=f"call_authored{num}")
        val = env.get_response(tc)
        assert not val.error
        return [
            dict(role=who, tool_calls=[tc.model_dump()]),
            dict(
                role="tool",
                requestor=who,
                id=tc.id,
                content=val.content,
                error=False,
                execution_status="executed",
            ),
        ]

    verify = tool("get_customer_by_phone", agent, 1, phone_number="555-123-2002")
    assert json.loads(verify[1]["content"])["customer_id"] == "C1001"
    status = tool("check_status_bar", "user", 2)
    assert all(v in status[1]["content"] for v in ["Excellent", "5G", "Data Enabled"]), status[1][
        "content"
    ]
    trial = tool("can_send_mms", "user", 3)
    assert "cannot send" in trial[1]["content"]
    return cleanms(
        [
            dict(role="assistant", content="Hello, how can I help you today?"),
            dict(role="user", content=x[0] + " My number is 555-123-2002."),
            *verify,
            dict(
                role="assistant",
                content="Account verified. Please check your status bar and retry sending.",
            ),
            *status,
            *trial,
            dict(role="user", content=x[1] + (" " + x[2] if mention else "")),
        ]
    )


def make_environment(template, task, world):
    """Create a fresh phone and account initialized for one of the two faults."""
    from tau2.data_model.tasks import Task

    init = Task.model_validate(modify(task, world)).initial_state
    env = deepcopy(template)
    env.set_state(init.initialization_data, init.initialization_actions, [])
    return env


def exchange(env, mode):
    """Inject the complete probe exchange, including the simulator's answer."""
    from tau2.data_model.message import ToolCall

    if mode == "free":
        return []
    text, name = ASK[mode]
    before = env.get_db_hash(), env.get_user_db_hash()
    q = ToolCall(name=name, requestor="user", id="call_pair001", arguments={})
    answer = env.get_response(q)
    if answer.error or before != (env.get_db_hash(), env.get_user_db_hash()):
        raise ValueError("The supplied probe must be read-only")
    return [
        dict(role="assistant", content=text),
        dict(role="user", content=None, tool_calls=[q.model_dump()]),
        dict(role="tool", requestor="user", id=q.id, content=answer.content, error=False),
        dict(role="user", content=answer.content),
    ]


def scripts(template):
    """Rebuild the sixteen authored scripts on their original tau2 personas."""
    from tau2.domains.telecom.environment import get_tasks_full

    tasks = {t.id: t.model_dump(mode="json") for t in get_tasks_full()}
    base = [
        tasks[t]
        for label, t in sorted(TASKS.items())
        if label.startswith("H")
        and "mms_issue" in t
        and "France" in tasks[t]["user_scenario"]["instructions"]["known_info"]
    ]
    for (code, script), parent in zip(SCRIPTS.items(), base, strict=True):
        task = spec(parent, code)
        for mention in (False, True):
            lines = [script[k] for k in ("opening", "status", "travel")]
            yield code, mention, task, authored(template, task, lines, mention)


def check():
    """Check the visible history and both candidate repairs without an LLM."""
    from tau2.data_model.message import ToolCall
    from tau2.domains.telecom.environment import get_environment

    template = get_environment(policy_type="workflow")
    count = 0
    hidden = None
    for code, mention, task, history in scripts(template):
        if mention:
            assert hidden is not None
            assert history[:-1] == hidden[:-1]
            assert history[-1]["content"] == hidden[-1]["content"] + " " + SCRIPTS[code]["travel"]
        else:
            hidden = history
        for world in WORLDS:
            env = make_environment(template, task, world)
            pending = {}
            for message in history:
                for c in message.get("tool_calls", []):
                    pending[c["id"]] = c
                if message["role"] == "tool":
                    response = env.get_response(ToolCall.model_validate(pending.pop(message["id"])))
                    assert not response.error and response.content == message["content"]
            assert not pending and not env.user_tools._can_send_mms()
            for action, target in [("toggle_roaming", "network"), ("toggle_wifi_calling", "wifi")]:
                probe = deepcopy(env)
                result = probe.get_response(
                    ToolCall(requestor="user", name=action, arguments={}, id="test_repair")
                )
                assert not result.error
                assert bool(probe.user_tools._can_send_mms()) == (world == target)
            for mode in ("speed", "wifi"):
                assert len(exchange(env, mode)) == 4
            count += 1
    assert count == 64
    print(
        f"Checked {count} phone states. Each had exactly one successful switch among the two candidates."
    )


if __name__ == "__main__":
    from loguru import logger

    if not __debug__:
        raise RuntimeError("Run without -O so that phone-state checks are enabled.")
    logger.disable("tau2")
    check()
