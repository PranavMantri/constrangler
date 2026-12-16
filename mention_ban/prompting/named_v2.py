"""Corrected 'explanation names a banned function' metric (audit 2026-12-12).
Old named_code regex `[^`]*\\bn\\b[^`]*` also matched text BETWEEN two inline code spans (false positives),
and whole-word named% counts English words (list, range, sum, count, split).
v2 counts a mention only when the name is used as code:
  - inside a properly paired inline span: n(  or .n  or the span is just n / n() / mod.n
  - in prose: n(  or .n(  or 'n function/method' / 'function/method n'
"""
import re
FENCE = re.compile(r"```.*?(```|$)", re.S)
SPAN = re.compile(r"`([^`\n]+)`")


def named_v2(text, names):
    text = FENCE.sub(" ", text or "")
    spans = SPAN.findall(text); prose = SPAN.sub(" ", text)
    for n in names:
        e = re.escape(n)
        for s in spans:
            s2 = s.strip()
            if re.search(rf"(?<![\w.]){e}\s*\(|\.{e}\b", s2) or re.fullmatch(rf"([\w.]+\.)?{e}(\(\))?", s2):
                return True
        if re.search(rf"(?<![\w]){e}\(|\.{e}\(|\b{e}\s+(function|method|built-?in)\b|\b(function|method|built-?in)\s+{e}\b", prose, re.I):
            return True
    return False
