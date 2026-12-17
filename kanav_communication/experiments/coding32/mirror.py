"""Implementation B. Different computations against the same written contract.
This is a cross-check by the same author, not an independent human annotation.
"""

from calendar import Calendar
from collections import deque
from datetime import datetime, timedelta
from itertools import groupby, zip_longest
from math import hypot


def evaluate(name, key, args):
    first, second, third = map(int, key)
    v = args[0]
    if len(args) == 2:
        w = args[1]
    if name == "busy_minutes":
        n = 0
        for m in range(1 + max([i for pair in v for i in pair], default=-1)):
            count = 0
            for p, q in v:
                if p <= q or second:
                    if min(p, q) <= m and (m < max(p, q) or (first and m == max(p, q))):
                        count += 1
            n += count if third else min(1, count)
        return n
    if name == "alert_points":
        hits = set()
        for index, u in enumerate(v):
            if (u is None and second) or (u is not None and (u < w or first and u == w)):
                hits.add(index)
        if third:
            hits = hits - {x + 1 for x in hits}
        return sorted(hits)
    if name == "window_sums":
        out = []
        stream = deque(v)
        while stream:
            if len(stream) < w and not second:
                break
            vals = tuple(stream)[:w]
            present = [i for i in vals if i is not None]
            out.append(sum(present) if len(present) == len(vals) or not third else None)
            for _ in range(min(len(stream), w if first else 1)):
                stream.popleft()
        return out
    if name == "meter_changes":
        previous = 0 if first else None
        steps = []
        for reading in v:
            if previous is not None:
                start = 0 if previous > reading and not second else previous
                if start != reading or not third:
                    steps.append(reading - start)
            previous = reading
        return steps
    if name == "badge_initials":
        initial = []
        word = -1
        space = True
        dash = False
        for char in v if third else v.upper():
            if char == " ":
                space = True
                continue
            if char == "-":
                dash = True
                continue
            if space:
                word += 1
            if space or second and dash:
                initial.append((word, char))
            space = dash = False
        return "".join(s for j, s in initial if not first or j in (0, word))
    if name == "mask_code":
        indices = [i for i, t in enumerate(v) if t.isalnum()]
        n = [4, 2][first]
        reveal = set(indices[-n:]) if not third or len(indices) > n else set()
        return "".join(
            t if j in reveal or (not second and t == "-") else "*" for j, t in enumerate(v)
        )
    if name == "page_slug":
        out = []
        pending_space = False
        for t in v:
            if t == "'" and not second:
                continue
            if t in (" ", "'"):
                pending_space = True
                continue
            if pending_space:
                out += ["-"]
            pending_space = False
            out.append(t if first else t.lower())
        return "".join(
            q * m if q == "-" and third else "-" if q == "-" else q * m
            for q, m in ((x, len(list(g))) for x, g in groupby(out))
        ).strip("-")
    if name == "indent_block":
        s = v.split("\n")
        out = ""
        for p, line in enumerate(s):
            last = p == len(s) - 1
            if not line and last:
                break
            if not ((first and p == 0) or (not second and not line)):
                out += w
            out += line
            if not last or third:
                out += "\n"
        return out
    if name == "sales_totals":
        rows = [(k.casefold() if first else k, q) for k, q in v]
        d = {
            k: sum(n for label, n in rows if k == label and (not second or n > 0)) for k, n in rows
        }
        return {name: m for name, m in d.items() if m or not third}
    if name == "latest_prices":
        rows = v[::-1] if second else v
        return {
            p: val
            for p, t, val in sorted(rows, key=lambda r: r[1], reverse=bool(first))
            if val is not None or third
        }
    if name == "apply_changes":
        out = {}
        for k in set(v) | set(w):
            left, right = v.get(k), w.get(k)
            if k not in w:
                out[k] = left
            elif k not in v or type(left) is not type(right):
                if right is not None or first:
                    out[k] = right
            elif type(left) is dict and not second:
                out[k] = left | right
            elif type(left) is list and third:
                out[k] = [*left, *right]
            else:
                out[k] = right
        return out
    if name == "row_dict":
        cells = list((zip_longest if first else zip)(v, w))
        rows = reversed(cells) if third else cells
        return dict((k, s) for k, s in rows if second or k)
    if name == "clock_label":
        fmt = "%I" if first else "%H"
        if not (third and v % 60 == 0):
            fmt += ":%M"
        if first:
            fmt += " %p"
        r = (datetime(2000, 1, 1) + timedelta(minutes=v)).strftime(fmt)
        return r[1:] if second and r.startswith("0") else r
    if name == "calendar_week":
        d = datetime.strptime(v, "%Y-%m-%d").date()
        week = next(
            row
            for row in Calendar(6 if first else 0).monthdatescalendar(d.year, d.month)
            if d in row
        )
        return [
            str(day)
            for day in week
            if (not second or day.isoweekday() <= 5) and (not third or str(day)[:7] == v[:7])
        ]
    if name == "next_train":
        for delay in range(first, 1441 if not second else 1440 - v):
            if (v + delay) % 1440 in w:
                return delay
        return -1 if third else None
    if name == "session_sizes":
        groups = []
        for timestamp in v:
            if (
                not groups
                or timestamp - groups[-1][-1] > w
                or first
                and timestamp - groups[-1][-1] == w
            ):
                groups.append([])
            groups[-1].append(timestamp)
        counts = [len(set(block)) if second else len(block) for block in groups]
        return [n for n in counts if n != 1 or not third]
    if name == "file_suffix":
        s = v.rsplit("/", 1)[-1]
        if not second:
            s = s.lstrip(".")
        if third:
            s = s.lower()
        p = (s.partition if first else s.rpartition)(".")
        return p[-1] if p[1] else ""
    if name == "clean_path":
        out = [z for z in v.split("/") if z and z != "."]
        if not first:
            while ".." in out:
                j = out.index("..")
                assert j >= 1
                out[j - 1 : j + 1] = []
        if not out:
            return ("", ".")[int(not third)]
        if second and v[-1] == "/":
            out.append("")
        return "/".join(out)
    if name == "query_fields":
        s = v if third else v.replace("+", " ")
        fields = [
            (p.split("=", 1) if "=" in p else (p, ""))
            for p in s.split("&")
            if p and (not second or "=" in p)
        ]
        return dict(reversed(fields) if first else fields)
    if name == "number_lines":
        countable = [j for j, k in enumerate(v) if not second or k != ""]
        out = v.copy()
        for n, j in enumerate(countable, start=0 if first else 1):
            out[j] = (("%03d" if third else "%d") % n) + ": " + v[j]
        return out
    if name == "shared_tags":
        out = []
        available = [a.casefold() if first else a for a in w]
        for tag in v:
            j = tag.casefold() if first else tag
            if j in available:
                out.append(j)
                available.remove(j)
        if not second:
            out = list(dict.fromkeys(out))
        if third:
            out.sort()
        return out
    if name == "rotate_items":
        if w < 0 and second:
            w = 0
        if third:
            w = max(-len(v), min(w, len(v)))
        d = deque(v)
        d.rotate(-w if first else w)
        return list(d)
    if name == "neighbors":
        targets = []
        for u in v:
            if w not in u:
                continue
            if first and u[0] != w:
                continue
            if second and u[0] == u[1]:
                continue
            targets.append(u[1 - u.index(w)])
        return targets if third else list(dict.fromkeys(targets))
    if name == "folder_order":
        path = {}

        def visit(z, rank):
            path[z] = rank
            children = w.get(z, [])
            for k, next_node in enumerate(sorted(children) if third else children):
                visit(next_node, rank + (k,))

        visit(v, ())
        if second:
            del path[v]
        return sorted(path, key=lambda t: (len(path[t]), path[t]) if first else path[t])
    if name == "read_bits":
        if third and " " in v:
            return None
        p = [int(u) for u in v if u.strip()]
        if not first:
            p.reverse()
        return sum(d * (2**i) * (-1 if second and i == len(p) - 1 else 1) for i, d in enumerate(p))
    if name == "switch_value":
        import re

        norm = v if second else v.strip()
        if re.fullmatch("on", norm, 0 if first else re.I):
            return True
        if third or re.fullmatch("off", norm, 0 if first else re.I):
            return False
        return None
    if name == "hex_color":
        digits = "0123456789abcdef"
        if second:
            digits = digits.upper()
        result = "" if first else "#"
        for n in v:
            result += digits[n // 16]
            if not (third and all(k % 17 == 0 for k in v)):
                result += digits[n % 16]
        return result
    if name == "show_amount":
        s = str(abs(v)).rjust(3, "0")
        dollars = s[:-2]
        if not third:
            dollars = "".join(
                ch + ("," if j and j % 3 == 0 else "")
                for j, ch in zip(range(len(dollars) - 1, -1, -1), dollars)
            )
        prefix, suffix = ("", "") if v >= 0 else (("(", ")") if second else ("-", ""))
        cents = "" if first and s[-2:] == "00" else "." + s[-2:]
        return prefix + "$" + dollars + cents + suffix
    if name == "nearest_stop":
        pairs = [(n, abs(p) + abs(q) if first else hypot(p, q)) for n, p, q in v]
        if third:
            pairs.sort()
        if not pairs:
            return None
        winner, d = min(pairs, key=lambda u: u[1])
        return winner if (d < w if second else d <= w) else None
    if name == "pick_winner":
        voters = v if first else [z for z in v if z in w]
        if not voters or (second and len(voters) < 3):
            return None
        order = sorted(set(voters), key=(w + voters).index)
        best = max(order, key=voters.count)
        return (
            None
            if third and sum(voters.count(k) == voters.count(best) for k in order) > 1
            else best
        )
    if name == "serve_queue":
        entries = (
            v if third else [[t, p] for j, (t, p) in enumerate(v) if t not in [z[0] for z in v[:j]]]
        )
        if second:
            entries = sorted(entries, key=lambda item: item[0])
        return [t for t, p in sorted(entries, key=lambda item: item[1], reverse=not bool(first))][
            :w
        ]
    if name == "qualifiers":

        def ok(scores):
            chosen = [p for p in scores if p != 0 or not third]
            if not chosen:
                return False
            if first:
                chosen = chosen[-1:]
            margin = sum(chosen) - w * len(chosen)
            return margin > 0 if second else margin >= 0

        return [k for k in v if ok(v[k])]
    raise ValueError(name)
