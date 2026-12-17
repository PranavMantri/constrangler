"""Interchange aligned prefix keys/values inside each Gemma4 self-attention layer.
Each variant has the same first query. Nothing after that query is in this computation.
"""

from collections import OrderedDict
from types import MethodType

import torch
from torch.nn import functional as F

from .gem_engine import Gemma as RawGemma
from .gem_engine import Packet


def project(self, x):
    # Even router scores in BF16 can change with the number of rows. Use fixed blocks.
    block = 1024
    shape = x.shape[:-1]
    a = x.reshape(-1, x.shape[-1])
    n = len(a)
    if n % block:
        a = F.pad(a, (0, 0, 0, block - n % block))
    return torch.cat([F.linear(y, self.weight, self.bias) for y in a.split(block)])[:n].reshape(
        *shape, -1
    )


class Gemma(RawGemma):
    def __init__(self, threads):
        super().__init__(threads)
        for module in self.m.modules():
            if isinstance(module, torch.nn.Linear):
                module.forward = MethodType(project, module)


OPEN = [100, 45518, 107]
CLOSE = 101
OFFSET = 83
RIGHT = 123
LAYFULL = [5, 11, 17, 23, 29]
# bit 1 = note (I), bit 2 = context including history (C), bit 4 = opener (O), bit 8 = reasoning (T)
ALL = list(range(16))


def standard_cases():
    opts = [("c%02d" % a, a) for a in ALL]
    opts += [
        ("matched_up", "ctrl0"),
        ("matched_down", "ctrl1"),
        ("early0", "early0"),
        ("early1", "early1"),
    ]
    return OrderedDict(opts)


def extensions():
    return OrderedDict(
        [("note_%d" % z, ("layer", 1, z, 0)) for z in LAYFULL]
        + [("text_%d" % z, ("layer", 8, z, 0)) for z in range(30)]
        + [("text_until_%d" % z, ("upto", 8, z, 0)) for z in LAYFULL[:-1]]
        + [("text_after_%d" % z, ("after", 8, z, 0)) for z in LAYFULL[:-1]]
        + [
            ("only_k", ("part", 8, 0)),
            ("only_v", ("part", 8, 1)),
            ("no_text_k", ("part", 8, 0, 1)),
            ("no_text_v", ("part", 8, 1, 1)),
            ("note_k", ("part", 1, 0)),
            ("note_v", ("part", 1, 1)),
        ]
    )


def rules(spec, layer, which):
    if not isinstance(spec, tuple):
        return spec
    if spec[0] == "part":
        d = 15 if len(spec) == 4 else 0
        return (spec[1] ^ d) if which == spec[2] else d
    m, b, target_layer, d = spec
    return (
        b ^ d
        if dict(
            layer=layer == target_layer, upto=layer <= target_layer, after=layer > target_layer
        )[m]
        else d
    )


def boundaries(npre, nr):
    return [
        (0, OFFSET, 2),
        (OFFSET, RIGHT, 1),
        (RIGHT, npre, 2),
        (npre, npre + len(OPEN), 4),
        (npre + len(OPEN), npre + len(OPEN) + nr, 8),
    ]


def plan(spec, npre, nr):
    end = npre + len(OPEN) + nr
    assert nr < npre - RIGHT
    if spec in ("ctrl0", "ctrl1"):
        q = int(spec[-1])
        return [(0, npre - nr, q), (npre - nr, npre, 1 - q), (npre, end, q)]
    if spec in ("early0", "early1"):
        q = int(spec[-1])
        return [(0, OFFSET, 1 - q), (OFFSET, end, q)]
    assert spec in ALL
    return [(i, j, int(bool(b & spec))) for i, j, b in boundaries(npre, nr)]


def sdpa(q, k, v, mask):
    h, n, d = q.shape
    g = h // k.shape[0]
    assert g * k.shape[0] == h and k.shape == v.shape and mask.shape == (n, k.shape[1])
    y = F.scaled_dot_product_attention(
        q.reshape(k.shape[0], g, n, d),
        k[:, None].expand(-1, g, -1, -1),
        v[:, None].expand(-1, g, -1, -1),
        attn_mask=mask,
        dropout_p=0.0,
        scale=1.0,
    )
    return y.reshape(h, n, d).transpose(0, 1)


class Counterfactual:
    """Pack the E and U contexts and multiple isolated suffix trajectories.
    Gemma.run queries this packet once per layer. The result uses neither checkpoint mutation nor a cache write.
    """

    def __init__(self, pair, first_call, rows, cases=None, window=1024):
        cases = standard_cases() if cases is None else cases
        self.layer = 0
        self.cases = cases
        self.win = window
        self.base = len(pair[0])
        assert self.base == len(pair[1])
        diff = [i for i, (x, y) in enumerate(zip(*pair)) if x != y]
        assert not diff or min(diff) >= OFFSET and max(diff) < RIGHT
        self.tail = [CLOSE] + first_call
        assert self.tail[-1] == 49
        L = len(self.tail)
        self.rows = rows
        self.info = []
        ids = []
        pos = []
        for r in rows:
            p = r["pre"]["E"]
            assert p == r["pre"]["U"]
            z = p + OPEN + r["r"]
            n = len(z)
            q = n + self.base
            slots = []
            si = []
            for _ in range(2):
                slots.append(slice(len(ids), len(ids) + n))
                ids += z
                pos.extend(range(self.base, q))
            for name in cases:
                si.append(slice(len(ids), len(ids) + L))
                ids += self.tail
                pos.extend(range(q, q + L))
            self.info.append((slots, si, self.base + len(p), len(r["r"])))
        self.ids = ids
        self.x = torch.tensor(ids, dtype=torch.long)
        self.positions = torch.tensor(pos, dtype=torch.long).unsqueeze(0)
        self.idx = torch.tensor([[s.stop - 1 for s in row[1]] for row in self.info])
        self.memo = {}

    def mask(self, n, nr, trim, sliding):
        ky = (n, nr, trim, sliding)
        if ky not in self.memo:
            lo = trim
            top = n + len(OPEN) + nr
            end = top + len(self.tail)

            def valid(left, right):
                qi = torch.arange(left, right)[:, None]
                ki = torch.arange(lo, right)[None, :]
                m = ki <= qi
                if sliding:
                    m &= ki > qi - self.win
                assert m.any(1).all()
                return m.contiguous()

            self.memo[ky] = (valid(self.base, top), valid(top, end))
        return self.memo[ky]

    def attention(self, q, k, v, cache, sliding, store=False):
        assert not store and len(cache) == 2
        layer = self.layer
        self.layer += 1
        n, L, d = q.shape
        d0 = cache[0][0].size(1)
        trim = self.base - d0
        assert trim >= 0 and all(t.size(1) == d0 for src in cache for t in src)
        y = torch.empty_like(q.transpose(0, 1), memory_format=torch.contiguous_format)
        for slots, si, npre, nr in self.info:
            # Fixed position, independent E and U representations of the same history and thought.
            masks = self.mask(npre, nr, trim, sliding)
            for b, s in enumerate(slots):
                keys = torch.cat((cache[b][0], k[:, s]), dim=1)
                vals = torch.cat((cache[b][1], v[:, s]), dim=1)
                y[s] = sdpa(q[:, s], keys, vals, masks[0])

            # A position's *own* suffix history is always used. Select the source only for cached prefix positions.
            def spliced(spec, which, arr, s):
                spec = rules(spec, layer, which)
                chunks = []
                for lo, hi, b in plan(spec, npre, nr):
                    if lo < self.base and hi > trim:
                        chunks.append(
                            cache[b][which][:, max(lo, trim) - trim : min(hi, self.base) - trim]
                        )
                    if hi > self.base:
                        j0 = slots[b].start - self.base
                        chunks.append(arr[:, max(self.base, lo) + j0 : hi + j0])
                chunks.append(arr[:, s])
                return torch.cat(chunks, dim=1)

            for spec, s in zip(self.cases.values(), si):
                keys = spliced(spec, 0, k, s)
                vals = spliced(spec, 1, v, s)
                y[s] = sdpa(q[:, s], keys, vals, masks[1])
        return y.view(L, n * d), None


def caches(pair, e):
    vv = []
    for stem in pair:
        _, c = e.run(Packet(stem), store=True)
        vv.append(c)
    assert len(vv) == 2 and len(vv[0]) == len(vv[1]) == 30
    assert [i for i, (k, v) in enumerate(vv[0]) if k.size(1) == len(pair[0])] == LAYFULL
    for b in LAYFULL:
        for kv in (0, 1):
            assert torch.equal(vv[0][b][kv][:, :OFFSET], vv[1][b][kv][:, :OFFSET])
    return list(zip(*vv))


def readout(e, h, idx):
    shape = idx.shape
    z = []
    for ix in idx.flatten().split(96):
        a = e.logits(F.pad(h[ix], (0, 0, 0, 96 - len(ix))))[: len(ix)]
        best = a.argmax(-1)
        vals = [best.float(), a.max(-1).values, a[:, 48], a[:, 50], a[:, 106], a[:, 1]]
        for temp in (0.6, 1.0):
            logits = a / temp
            den = torch.logsumexp(logits, dim=-1)
            vals.extend(
                [
                    den,
                    *[(logits[:, t] - den).exp() for t in (48, 50, 106, 1)],
                    (logits.max(-1).values - den).exp(),
                ]
            )
        z.append(torch.stack(vals, -1))
    return torch.cat(z).reshape(*shape, -1).numpy()


def normal(e, head, rows, call, which):
    # Reference uses an unmodified Packet, separate prefix passes, no variants.
    paths = [(r["pre"][which] + OPEN + r["r"] + [CLOSE] + call, []) for r in rows]
    pkt = Packet(head[-1:], paths, past=len(head) - 1)
    _, old = e.run(Packet(head[:-1]), store=True)
    h, _ = e.run(pkt, old)
    return readout(e, h, torch.tensor([v[-1] for v in pkt.line]))
