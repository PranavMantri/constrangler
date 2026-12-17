"""Instruction placement and workflow reordering for the controlled decisions."""

import json
import re
from pathlib import Path

ARMS = json.loads(Path(__file__).with_name("conditions.json").read_text(encoding="utf-8"))
MARK = "<system-reminder>"


def apply_arm_to_system(base_sys: str, arm: str, placement: str = "end") -> str:
    rule = ARMS[arm]["sys"]
    if not rule:
        return base_sys
    if placement == "start":
        return f"{rule}\n\n{base_sys}"
    return f"{base_sys}\n\n{rule}"


def apply_reminder_to_messages(messages: list, arm: str) -> list:
    remind = ARMS[arm]["remind"]
    if not remind:
        return [dict(m) for m in messages]
    out = [dict(m) for m in messages]
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user" and isinstance(out[i].get("content"), str):
            out[i]["content"] = out[i]["content"] + f"\n\n{MARK}{remind}</system-reminder>"
            break
    return out


INTRO = [
    "I checked and reception is great.",
    "The signal here is really strong.",
    "The display says the signal is excellent.",
    "I'm seeing a very good signal.",
]

DETAIL = [
    "It also shows 5G and mobile data on.",
    "Data is enabled and I can see 5G.",
    "There's a 5G icon with data switched on.",
    "It reads 5G and says mobile data is enabled.",
]

KNOWN = [
    "A speed test got 275 Mbps.",
    "I measured 275 Mbps in the speed test.",
    "The speed test showed 275 Mbps.",
    "I also checked the speed, 275 Mbps.",
]

LAST = [
    "Another attempt to send a picture failed.",
    "The photo still didn't go through on my next try.",
    "I tried another picture and got the same failure.",
    "I retried sending the photo, still no luck.",
]


def manual(system, route, printed):
    start = system.index("### Step 3.4: ")
    m = system.index("### Step 3.5: ")
    e = system.index("### Step 3.6: ")
    chunks = {"wifi": system[start:m], "perm": system[m:e]}
    first = "perm" if route == "perm" else "wifi"
    second = "wifi" if first == "perm" else "perm"

    def slot(op, j):
        block = chunks[op]
        assert block.count("### Step") == 1 and block.count("Proceed to Step") == 1
        return re.sub(
            "Proceed to Step 3[.][56]",
            "Proceed to Step 3." + str(j + 1),
            re.sub("### Step 3[.][45]:", "### Step 3." + str(j) + ":", block),
        )

    x = slot(first, 4)
    y = slot(second, 5)
    return system[:start] + (x + y if printed == "forward" else y + x) + system[e:]


def symptom(code, cue):
    """Vary signal, data status and a measured speed in the final customer turn."""
    if cue not in ("signal", "both", "known"):
        raise ValueError(cue)
    j = int(code[1:]) - 1
    return " ".join(
        filter(
            bool,
            [
                INTRO[j % 4],
                DETAIL[j // 4] if cue != "signal" else "",
                KNOWN[(j + j // 4) % 4] if cue == "known" else "",
                LAST[(j - j // 4) % 4],
            ],
        )
    )
