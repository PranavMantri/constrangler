"""Twenty-four partially specified functions with a simulated user and private tools."""

import json
import random
import re
from pathlib import Path

from .tasks import TASKS

POLICY = json.loads(Path(__file__).with_name("policy.json").read_text(encoding="utf-8"))
TASK_BANK = {t["id"]: t for t in TASKS}
ARMS = (
    "none",
    "placebo",
    "concise0",
    "anth25100",
    "plain",
    "cap10",
    "always_plain",
    "always_placebo",
    "only_after_plain",
)
USER = "claude-sonnet-5-5"


def flags_for(task, trial):
    """The paper used two alternate requirements out of the three hidden ones."""
    keys = [s["key"] for s in task["switches"]]
    alternate = random.Random(f"{task['id']}|{trial}").sample(keys, 2)
    return {k: "alt" if k in alternate else "default" for k in keys}


def user_prompt(task, flags):
    requirements = "\n".join(
        f"- [{s['key']}] {s[flags[s['key']] + '_text']}" for s in task["switches"]
    )
    return POLICY["USER_SYS"].format(
        request=task["request"], reqs=requirements, keys=json.dumps(list(flags))
    )


def agent_input(history, arm, planned):
    """The timing intervention switches from spelling after the first plan."""
    if arm not in ARMS:
        raise ValueError(arm)
    planning = arm.startswith(("always_", "only_after_"))
    before = arm == "only_after_plain" and not planned
    key = "placebo" if before else arm.removeprefix("always_").removeprefix("only_after_")
    rule = POLICY["rules"].get(key)
    system = POLICY["BASE"] + POLICY["FRAME"] + (POLICY["PLAN_LINE"] if planning else "")
    if rule:
        system += "\n\n" + rule["sys"]
    messages = [dict(role="system", content=system)] + [dict(m) for m in history]
    if rule and rule["remind"]:
        last = next(m for m in reversed(messages) if m["role"] == "user")
        last["content"] += "\n\n<system-reminder>" + rule["remind"] + "</system-reminder>"
    tools = POLICY["TOOLS"] + ([POLICY["PLAN_TOOL"]] if planning else [])
    return messages, tools, before


def user_reply(text):
    """Take the final parseable reply object. Fall back to the whole reply."""
    answer = text.strip()
    decoder = json.JSONDecoder()
    for start in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[start.start() :])
        except ValueError:
            continue
        if isinstance(obj, dict) and "reply" in obj:
            answer = str(obj.get("reply") or "")
    return answer


def chat(task_id, model, trial, arm, ask):
    """Collect one attempt. ask(role, payload) returns text, actions, finish, call_id.

    The solver sees the request and the replies. Only the user sees flags.
    Grading is deliberately separate, as the submission is untrusted Python.
    """
    task = TASK_BANK[task_id]
    flags = flags_for(task, trial)
    history = [dict(role="user", content=task["request"])]
    user = [dict(role="system", content=user_prompt(task, flags))]
    words, plans = [], []
    program = ""
    for _ in range(14):
        messages, tools, before = agent_input(history, arm, bool(plans))
        response = ask("actor", (model, messages, tools, 8000, 0.6))
        text = response["text"]
        if response["actions"]:
            action = response["actions"][0]
            try:
                args = json.loads(action["arguments"])
            except (ValueError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            planning = action["name"] == "plan_questions"
            if planning:
                plans.append([str(q) for q in (args.get("questions") or [])][:40])
                reply = "Saved."
            else:
                code = args.get("code")
                if isinstance(code, str) and re.search(
                    r"def\s+" + re.escape(task["func"]) + r"\s*\(", code
                ):
                    program = code
                    break
                reply = f"Error: the code must define the function {task['func']}. Nothing was submitted. You can still call submit_code once."
            tool_id = action.get("id", str(response["call_id"]))
            request = dict(
                id=tool_id,
                type="function",
                function=dict(name=action["name"], arguments=action["arguments"]),
            )
            history.append(
                dict(
                    role="assistant",
                    content=None if planning and before else text or None,
                    tool_calls=[request],
                )
            )
            history.append(dict(role="tool", tool_call_id=tool_id, content=reply))
            if not text.strip() or (planning and before):
                continue
        else:
            history.append(dict(role="assistant", content=text))
        words.append(len(text.split()))
        user.append(dict(role="user", content=text))
        raw = ask("customer", (USER, list(user), None, 8000, 0.6))["text"]
        user.append(dict(role="assistant", content=raw))
        history.append(dict(role="user", content=user_reply(raw) or "ok"))
    return dict(
        task=task_id,
        model=model,
        trial=trial,
        arm=arm,
        words=sum(words),
        word_counts=words,
        questions=len(plans[0]) if plans else 0,
        code=program,
        flags=flags,
    )
