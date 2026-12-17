"""Disentangle source locations and receiving query positions in a matched-activation intervention."""

from collections import OrderedDict
from functools import lru_cache

import torch

from .branch_memory import CLOSE, OPEN, Counterfactual, sdpa

ROOT = 7103
FOUR = "MDHB"
QUERY = "RASL"  # reasoning end, action start, inside action, last token
HEAD = {"clause": (229, 239), "sentence": (229, 277), "definition": (5900, 5984)}
SITES = {
    k + z: (a + i * (b - a), b + i * (b - a))
    for k, (a, b) in HEAD.items()
    for z, i in [("", 0), ("_prev", -1), ("_next", 1)]
}
HIST = ["guard1", "guard2", "account", "prior", "rest"]


def options():
    z = OrderedDict()
    for bg in (0, 1):
        for i in range(16):
            z[f"b{bg}_{i:02}"] = ("set", bg, i)
        for name in list(SITES) + HIST:
            z[f"loc{bg}_{name}"] = ("place", bg, name)
        for key in (0, 1):
            z[f"kv{bg}_{key}"] = ("which", bg, key)
    for i in range(30):
        z[f"layer_{i:02}"] = ("layer", 0, i)
    for i in range(16):
        z[f"q_{i:02}"] = ("read", 0, i)
    for i in ["early", "late", "three", "short", "long"]:
        z["q_" + i] = ("read", 0, i)
    for i in (0, 7, 8, 15):
        z[f"every_{i:02}"] = ("read", 1, i)
    z["before"] = ("place", 0, "before")
    return z


CUTS = [0, 1, 2, 22, 23]


@lru_cache(None)
def query(use):
    if type(use) is int:
        return tuple(bool(use & (1 << i)) for i in range(4) for _ in range(CUTS[i], CUTS[i + 1]))
    start, stop = dict(early=(0, 11), late=(11, 23), three=(20, 23), short=(0, 12), long=(12, 23))[
        use
    ]
    return tuple(start <= i < stop for i in range(23))


def history(row):
    pre = row["pre"]["E"]
    assert pre == row["pre"]["U"] and pre[-5:] == [106, 107, 105, 4368, 107]
    i = len(pre) - 1 - pre[::-1].index(48)
    j = len(pre) - 1 - pre[::-1].index(49)
    assert i < j and pre[j : j + 6] == [49, 106, 107, 105, 13205, 107]
    a, b = j + 6, pre.index(106, j + 6)
    n = len(pre) + ROOT
    assert b <= len(pre) - 5 and i >= 5
    return dict(
        **{k: [e] for k, e in SITES.items()},
        guard1=[(n - 10, n - 5)],
        guard2=[(n - 15, n - 10)],
        before=[(0, 83)],
        account=[(a + ROOT, b + ROOT)],
        prior=[(i + ROOT, j + ROOT + 1)],
        rest=[(7084, i + ROOT), (j + ROOT + 1, a + ROOT), (b + ROOT, n - 5)],
    )


def groups(n, r):
    assert n > ROOT and r > 0
    return [
        (0, 83, 1),
        (83, 123, 0),
        (123, 5646, 1),
        (5646, 7084, 2),
        (7084, n - 5, 4),
        (n - 5, n, 8),
        (n, n + len(OPEN) + r, 0),
    ]


def plan(spec, parts, sites, layer, kv):
    t, b, j = spec
    if t == "set":
        return [(left, h, int(bool(j & v)) if v else b) for left, h, v in parts]
    if t == "read":
        return [(left, h, int(b or v != 0)) for left, h, v in parts]
    if t == "place":
        out = []
        i = 0
        for a, z in sites[j]:
            assert a >= i and a <= z <= parts[-1][0] and (z <= 83 or a >= 123)
            if a > i:
                out.append((i, a, b))
            if z > a:
                out.append((a, z, 1 - b))
            i = z
        out.append((i, parts[-1][1], b))
        return out
    switch = (j == layer) if t == "layer" else (j == kv) if t == "which" else None
    assert switch is not None
    return [(left, h, b ^ int(v != 0 and switch)) for left, h, v in parts]


def compact(p):
    z = []
    for left, h, b in p:
        if z and z[-1][-1] == b:
            assert z[-1][1] == left
            z[-1] = (z[-1][0], h, b)
        else:
            z.append((left, h, b))
    return z


def test_cases(rows):
    pool = options()
    assert all(len(query(x)) == 23 for x in range(16))
    for i in range(16):
        assert all(k != w for k, w in zip(query(i), query(15 - i)))
    for row in rows:
        n = ROOT + len(row["pre"]["E"])
        r = len(row["r"])
        pieces = groups(n, r)
        sites = history(row)
        assert (
            sum(b - a for name in ("rest", "account", "prior") for a, b in sites[name])
            == n - 5 - 7084
        )

        def check(name, layer=0, k=0):
            return compact(plan(pool[name], pieces, sites, layer, k))

        for name, spec in pool.items():
            active = spec[2] if spec[0] == "layer" else 0
            p = check(name, active, 0)
            assert (
                p[0][0] == 0
                and p[-1][1] == n + 3 + r
                and all(v[1] == w[0] for v, w in zip(p, p[1:]))
            )
            assert all(left < h and b in (0, 1) for left, h, b in p)
            if spec[0] == "layer":
                assert p == check("b0_15") and check(name, (active + 1) % 30, 0) == check("b0_00")
        for b in (0, 1):
            assert len(check("b0_00")) == len(check("b1_15")) == 1
            for k in (0, 1):
                assert check(f"kv{b}_{k}", 0, k) == check(f"b{b}_{(1 - b) * 15:02}")
                assert check(f"kv{b}_{k}", 0, 1 - k) == check(f"b{b}_{b * 15:02}")
        assert check("q_15") == check("b0_15") and check("every_15") == check("b1_15")
    print("Masks verified", len(rows), "histories", len(pool), "variants", flush=True)


class Route(Counterfactual):
    def __init__(self, pair, call, rows, variants=None):
        super().__init__(pair, call, rows, options() if variants is None else variants)
        assert (
            self.base == ROOT
            and len(self.tail) == 23
            and self.tail[0] == CLOSE
            and self.tail[1] == 48
            and self.tail[-1] == 49
        )
        self.sites = [history(r) for r in rows]
        self.use = {
            u: torch.tensor(query(u), dtype=torch.bool).view(23, 1, 1)
            for t, b, u in self.cases.values()
            if t == "read"
        }

    def attention(self, q, k, v, cache, sliding, store=False):
        assert not store and len(cache) == 2
        layer = self.layer
        self.layer += 1
        N, L, d = q.shape
        y = torch.empty_like(q.transpose(0, 1), memory_format=torch.contiguous_format)
        trim = self.base - cache[0][0].size(1)
        assert trim >= 0 and all(t.size(1) == self.base - trim for src in cache for t in src)
        for (slots, si, npre, nr), sites in zip(self.info, self.sites, strict=True):
            masks = self.mask(npre, nr, trim, sliding)
            parts = groups(npre, nr)
            for sender, s in enumerate(slots):
                kk, vv = cache[sender]
                a = npre - self.base + len(OPEN)
                for left, right in [(0, a), (a, a + min(64, nr)), (a + min(64, nr), a + nr)]:
                    if left == right:
                        continue
                    part = slice(s.start + left, s.start + right)
                    kk = torch.cat((kk, k[:, part]), 1)
                    vv = torch.cat((vv, v[:, part]), 1)
                    y[part] = sdpa(
                        q[:, part], kk, vv, masks[0][left:right, : kk.size(1)].contiguous()
                    )

            def kv(spec, which, arr, s):
                chunks = []
                for lo, hi, b in compact(plan(spec, parts, sites, layer, which)):
                    if lo < self.base and hi > trim:
                        chunks.append(
                            cache[b][which][:, max(lo, trim) - trim : min(hi, self.base) - trim]
                        )
                    if hi > self.base:
                        start = slots[b].start - self.base
                        chunks.append(arr[:, max(self.base, lo) + start : hi + start])
                chunks.append(arr[:, s])
                return torch.cat(chunks, dim=1)

            def step(spec, s):
                return sdpa(q[:, s], kv(spec, 0, k, s), kv(spec, 1, v, s), masks[1])

            for spec, s in zip(self.cases.values(), si, strict=True):
                z = step(spec, s)
                if spec[0] == "read":
                    # Compute both exact 23-row attention tiles independently. Only the chosen prefix
                    # changes. Earlier suffix state always comes from the current path.
                    alt = step(("set", 0, 0), s)
                    z = torch.where(self.use[spec[2]], z, alt)
                y[s] = z
        return y.view(L, N * d), None
