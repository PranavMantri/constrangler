"""Solver–Communicator delivery for the two telecom experiments.

A solver sees original drafts. Its simulated customer sees an independently
constructed history, where outbound replies can be edited. Messages with tool
calls bypass editing. No provider or benchmark import is needed to test this.
"""

import json
import re
from pathlib import Path
from time import sleep


def config(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf-8"))


CONDITIONS = config("conditions")
TASKS = config("tasks")
TRANSFERS = set(config("transfers"))
END_TOKEN = re.compile(r"<\|(end|start|channel|message|return|call|constrain)\|>")


def revise_manual(policy):
    """Apply the seven local substitutions to the upstream default manual."""
    for original, revised in config("manual_edits"):
        if policy.count(original) != 1:
            raise ValueError("Unexpected manual version. Check the tau2 revision.")
        policy = policy.replace(original, revised)
    return policy


def replace_text(message, text):
    if isinstance(message, dict):
        return {**message, "content": text}
    return message.model_copy(update={"content": text})


def field(m, k):
    return m.get(k) if isinstance(m, dict) else getattr(m, k, None)


def content(m):
    text = field(m, "content")
    return text if isinstance(text, str) else ""


def previous_note(message):
    """Read a prior open-model note only for the s13 history intervention."""
    choices = (field(message, "raw_data") or {}).get("choices", [])
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return (
        msg.get("reasoning_content")
        or (msg.get("provider_specific_fields") or {}).get("reasoning_content")
        or ""
    )


class Channel:
    """One condition and rewrite cache per run, used serially.

    edit(messages, max_tokens) returns a text string. Use a fresh Channel for a
    new condition. Messages are copied on change so drafts remain unmodified.
    """

    def __init__(self, condition, edit=None, delay=5):
        self.spec = CONDITIONS[condition]
        self.edit = edit
        self.delay = delay
        self.cache = {}
        self.fallbacks = 0
        if self.enabled and edit is None:
            raise ValueError("This condition requires an editor callback")
        if self.enabled and (self.spec["sham"] or self.spec["instruction"]):
            raise ValueError("Unexpected combination of direct rule and editor")

    @property
    def enabled(self):
        return self.spec["edit"] != "none"

    def instruction(self, original):
        parts = [original, self.spec["instruction"], self.spec["announcement"]]
        return "\n\n".join(p for p in parts if p)

    def solver_view(self, messages):
        view = list(messages)
        if self.spec["history"] == "earlier reasoning":
            notes = [previous_note(m) for m in view if field(m, "role") == "assistant"]
            turns = [f"[your turn {i}]\n{r}" for i, r in enumerate(notes, 1) if r]
            if turns:
                note = (
                    "<earlier_private_reasoning>\n"
                    + config("history_note")
                    + "\n\n"
                    + "\n\n".join(turns)
                    + "\n</earlier_private_reasoning>"
                )
                i = next(i for i, m in enumerate(view) if field(m, "role") == "system")
                view[i] = replace_text(view[i], content(view[i]) + "\n\n" + note)
        reminder = self.spec["reminder"]
        if reminder:
            for i in range(len(view) - 1, -1, -1):
                m = view[i]
                if field(m, "role") == "user" and content(m):
                    view[i] = replace_text(
                        m, content(m) + "\n\n<system-reminder>" + reminder + "</system-reminder>"
                    )
                    break
        return view

    def deliver(self, draft):
        if not self.enabled or not draft:
            return draft
        if draft not in self.cache:
            request = [
                {"role": "system", "content": self.spec["editor_prompt"]},
                {"role": "user", "content": draft},
            ]
            for attempt in range(4):
                try:
                    answer = (self.edit(request, self.spec["max_editor_tokens"]) or "").strip()
                except (ConnectionError, TimeoutError, OSError):
                    if attempt < 3:
                        sleep(self.delay)
                    continue
                if answer:
                    self.cache[draft] = answer
                    break
            else:
                self.fallbacks += 1
                self.cache[draft] = draft
        return self.cache[draft]

    def customer_view(self, flipped):
        """tau2 has reversed the roles here. 'user' is now the solver."""
        return [
            replace_text(m, self.deliver(content(m)))
            if field(m, "role") == "user" and content(m) and not field(m, "tool_calls")
            else m
            for m in flipped
        ]
