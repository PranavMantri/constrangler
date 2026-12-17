"""Implementation A of 256 function specifications."""

import re
from collections import Counter
from datetime import date, timedelta

from .specs import bits


def result(name, key, args):
    a, b, c = bits(key)
    x = args[0]
    if len(args) == 2:
        y = args[1]
    if name == "busy_minutes":
        v = []
        for lo, hi in x:
            if hi < lo and b:
                hi, lo = lo, hi
            v += range(lo, hi + a)
        return len(v if c else set(v))
    if name == "alert_points":
        low = [b if v is None else v < y + a for v in x]
        return [i for i, f in enumerate(low) if f and not (c and i and low[i - 1])]
    if name == "window_sums":
        out = []
        for start in range(0, len(x), y if a else 1):
            w = x[start : start + y]
            if not b and len(w) != y:
                continue
            out.append(None if c and None in w else sum(v or 0 for v in w))
        return out
    if name == "meter_changes":
        out = x[:1] if a else []
        for i, j in zip(x, x[1:]):
            out.append(j - i if b or j >= i else j)
        return [d for d in out if d or not c]
    if name == "badge_initials":
        w = x.split()
        if a and len(w) > 1:
            w = [w[0], w[-1]]
        text = "".join(z[0] for k in w for z in (k.split("-") if b else [k]))
        return text if c else text.upper()
    if name == "mask_code":
        show = 2 if a else 4
        n = len(x.replace("-", ""))
        mask = n if c and n <= show else n - show
        out = ""
        for ch in x:
            if ch == "-":
                out += "*" if b else ch
                continue
            out += "*" if mask > 0 else ch
            mask -= 1
        return out
    if name == "page_slug":
        y = x if a else x.lower()
        y = re.sub(" +", "-", y.replace("'", " " if b else ""))
        return (y if c else re.sub("-+", "-", y)).strip("-")
    if name == "indent_block":
        s = x.splitlines()
        return "\n".join(
            ((y if (i or not a) and (z or b) else "") + z) for i, z in enumerate(s)
        ) + ("\n" if c or x.endswith("\n") else "")
    if name == "sales_totals":
        counts = Counter()
        for sku, q in x:
            counts[sku.lower() if a else sku] += max(0, q) if b else q
        return {k: v for k, v in counts.items() if v != 0 or not c}
    if name == "latest_prices":
        items = {}
        for product, t, v in x:
            if v is None and not c:
                continue
            stamp = -t if a else t
            if (
                product not in items
                or stamp > items[product][0]
                or (not b and items[product][0] == stamp)
            ):
                items[product] = stamp, v
        return {k: v for k, (_, v) in items.items()}
    if name == "apply_changes":
        out = x.copy()
        for k, v in y.items():
            u = out.get(k)
            if v is None and not a:
                out.pop(k, None)
            elif isinstance(v, dict) and isinstance(u, dict) and not b:
                out[k] = {**u, **v}
            elif isinstance(v, list) and isinstance(u, list) and c:
                out[k] = u + v
            else:
                out[k] = v
        return out
    if name == "row_dict":
        d = {}
        for i, k in enumerate(x):
            if not k and not b:
                continue
            if i >= len(y) and not a:
                continue
            if c and k in d:
                continue
            d[k] = y[i] if i < len(y) else None
        return d
    if name == "clock_label":
        h, m = divmod(x, 60)
        digits = str((h % 12 or 12) if a else h)
        return (
            (digits if b else digits.zfill(2))
            + ("" if c and not m else f":{m:02d}")
            + ((" AM" if h < 12 else " PM") if a else "")
        )
    if name == "calendar_week":
        d = date.fromisoformat(x)
        st = d - timedelta((d.weekday() + a) % 7)
        days = [st + timedelta(i) for i in range(7)]
        return [
            v.isoformat()
            for v in days
            if (not b or v.weekday() < 5) and (not c or d.month == v.month)
        ]
    if name == "next_train":
        return min(
            (t + delay - x for delay in ([0] if b else [0, 1440]) for t in y if t + delay >= x + a),
            default=-1 if c else None,
        )
    if name == "session_sizes":
        g = []
        if b:
            x = list(dict.fromkeys(x))
        for i, v in enumerate(x):
            if not i or v - x[i - 1] > y - a:
                g.append(0)
            g[-1] += 1
        return [k for k in g if k > c]
    if name == "file_suffix":
        base = x.split("/")[-1]
        indexes = [i for i, z in enumerate(base) if z == "." and (i or b)]
        text = base[indexes[0 if a else -1] + 1 :] if indexes else ""
        return text.lower() if c else text
    if name == "clean_path":
        out = []
        for p in x.split("/"):
            if not p or p == ".":
                continue
            if not a and p == "..":
                out.pop()
            else:
                out.append(p)
        return "/".join(out) + ("/" if b and x.endswith("/") else "") if out else ("" if c else ".")
    if name == "query_fields":
        d = {}
        for v in x.split("&"):
            if not v:
                continue
            name, sep, value = v.partition("=")
            if not sep and b:
                continue
            if name in d and a:
                continue
            d[name] = value if c else value.replace("+", " ")
        return d
    if name == "number_lines":
        out = []
        counter = 1 - a
        for v in x:
            if not v and b:
                out.append(v)
                continue
            out.append(str(counter).zfill(3 if c else 1) + ": " + v)
            counter += 1
        return out
    if name == "shared_tags":
        if a:
            x = [s.lower() for s in x]
            y = [s.lower() for s in y]
        target = Counter(y)
        out = []
        for u in x:
            if target[u] and (b or u not in out):
                out.append(u)
                target[u] -= 1
        return sorted(out) if c else out
    if name == "rotate_items":
        if not x or (b and y < 0) or (c and abs(y) > len(x)):
            return x
        j = (y if a else -y) % len(x)
        return x[j:] + x[:j]
    if name == "neighbors":
        out = []
        for p, q in x:
            if b and p == q:
                continue
            if p == y:
                k = q
            elif q == y and not a:
                k = p
            else:
                continue
            if c or k not in out:
                out.append(k)
        return out
    if name == "folder_order":
        todo = [x]
        out = []
        while todo:
            z = todo.pop(0)
            out.append(z)
            nxt = y.get(z, [])
            if c:
                nxt = sorted(nxt)
            todo = todo + nxt if a else nxt + todo
        return out[b:]
    if name == "read_bits":
        if c and " " in x:
            return None
        y = x.replace(" ", "")
        if a:
            y = y[::-1]
        return int(y, 2) - ((2 ** len(y)) if b and y[0] == "1" else 0)
    if name == "switch_value":
        if not a:
            x = x.lower()
        if not b:
            x = x.strip()
        return {"on": True, "off": False}.get(x, False if c else None)
    if name == "hex_color":
        p = ["%02x" % u for u in x]
        h = "".join(u[0] for u in p) if c and all(u[0] == u[1] for u in p) else "".join(p)
        return ("" if a else "#") + (h.upper() if b else h)
    if name == "show_amount":
        w, t = divmod(abs(x), 100)
        txt = "$" + (str(w) if c else f"{w:,}") + ("" if a and not t else f".{t:02d}")
        return ("(" + txt + ")" if b else "-" + txt) if x < 0 else txt
    if name == "nearest_stop":
        best = None
        for i, (label, p, q) in enumerate(x):
            dist = abs(p) + abs(q) if a else p * p + q * q
            cutoff = y if a else y * y
            if dist > cutoff - b:
                continue
            item = dist, label if c else i, label
            if not best or item < best:
                best = item
        return best[-1] if best else None
    if name == "pick_winner":
        names = list(dict.fromkeys(y + (x if a else [])))
        votes = Counter(v for v in x if v in names)
        if sum(votes.values()) < (3 if b else 1):
            return None
        top = [v for v in names if votes[v] == max(votes.values())]
        return None if c and len(top) > 1 else top[0]
    if name == "serve_queue":
        seen = set()
        q = []
        for i, (name, v) in enumerate(x):
            if not c and name in seen:
                continue
            seen.add(name)
            q.append((v if a else -v, name if b else i, name))
        return [n for _, _, n in sorted(q)[:y]]
    if name == "qualifiers":
        out = []
        for k, w in x.items():
            r = [i for i in w if i or not c]
            if not r:
                continue
            t = r[-1] if a else sum(r) / len(r)
            if t > y or (not b and t == y):
                out.append(k)
        return out
    raise KeyError(name)
