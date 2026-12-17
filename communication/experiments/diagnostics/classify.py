"""First-request labels from pattern matches and the recorded blind review.

The three sets below use the original shuffled row indices. They apply only
to this study. They must never be used to label a new response by position.
"""

import re


def norm(s):
    return " ".join(s.lower().replace("*", "").replace("wi-fi", "wifi").split())


def tags(s):
    regex = {
        "S": r"speed\s*test",
        "R": r"roaming|traveling|outside your|are you abroad",
        "D": r"(?:(?:mobile|cellular) data|data mode)(?:(?: is| and .{1,18}? is)?(?: (?:turned|switched|set to|toggled))? (?:on|enabled|off)|.{0,7}\?)|(?:is|turn on|turn off|enable|turn|verify|make sure|check that|confirm that) (?:your )?(?:mobile|cellular) data\b|(?:check|confirm) (?:your )?(?:mobile|cellular) data, then|quick settings|data (?:switch|toggle)|mobile data setting",
        "W": r"wifi calling|wi.fi calling",
        "M": r"permissions?|storage|apn|mmsc|default (?:messaging|sms) app|app settings",
        "B": r"load a|open a web|browse|webpage|website|internet (?:access|working)|web page",
    }
    hits = sorted((m.start(), k) for k, v in regex.items() if (m := re.search(v, s)))
    return [(c, p) for p, c in hits]


D_FIRST = {
    8,
    17,
    51,
    131,
    171,
    175,
    177,
    180,
    268,
    291,
    382,
    423,
    437,
    463,
    474,
    518,
    520,
    559,
    565,
    589,
    596,
    606,
    717,
    754,
    889,
    951,
    957,
    959,
}

R_FIRST = {121, 129, 256, 272, 294, 328, 428, 585, 826, 832, 934, 941}

UNCLEAR = {8, 131, 174, 291, 559, 565, 588, 957}


def decision(review_id, hits, tool):
    """Rebuild the archived label from released features without reply text."""
    if tool:
        return "account"
    if review_id in D_FIRST:
        return "switch"
    if review_id in R_FIRST:
        return "roaming"
    for char, name in zip("SRWMD", ["speed", "roaming", "wifi", "app", "switch"]):
        if char in hits:
            return name
    if hits == "empty":
        return "empty"
    if review_id in (174, 588):
        return "unclear"
    if review_id not in (366, 472, 624, 715, 799, 935):
        raise ValueError("Review this new reply before labeling it")
    return "other"
