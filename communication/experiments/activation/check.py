"""Synthetic check of the 120 intervention masks. Uses no weights or private tokens."""

import torch

from .branch_aligned import Segmented
from .branch_memory import standard_cases
from .route_packet import ROOT, Route, options, query, test_cases


def synthetic():
    pair = [[1] * ROOT for _ in range(2)]
    pair[1][84] = 2
    call = [48] + [1] * 20 + [49]
    prefix = [1] * 12 + [48, 42, 49, 106, 107, 105, 13205, 107, 9, 106] + [106, 107, 105, 4368, 107]
    return pair, call, [dict(pre={"E": prefix, "U": prefix}, r=[2] * 12)]


SHARED = {
    "b0_00": "c00",
    "b0_15": "c02",
    "b1_00": "c13",
    "b1_15": "c15",
    "before": "early0",
    "q_00": "c00",
    "q_15": "c02",
    "every_00": "c00",
    "every_15": "c15",
}


@torch.inference_mode()
def toy():
    torch.set_num_threads(1)
    pair, call, dev = synthetic()
    test_cases(dev)
    g = torch.Generator().manual_seed(17714)

    def t(shape):
        return torch.randn(*shape, generator=g) * 0.23

    ns = options()
    for slide, layer in [(False, 5), (True, 0), (True, 23), (False, 29)]:
        rows = dev[:1]
        rt = Route(pair, call, rows)
        old = Segmented(pair, call, rows, standard_cases())
        for a in (rt, old):
            a.layer = layer
        pre = 1023 if slide else ROOT
        cache = [tuple(t((1, pre, 8)) for i in range(2)) for z in range(2)]
        if not slide:
            for i in range(2):
                cache[1][i][:, :83] = cache[0][i][:, :83]
        total = len(rt.ids)
        q, k, v = t((2, total, 8)), t((1, total, 8)), t((1, total, 8))
        slots, si, n, nr = rt.info[0]
        # Identity up to the first 83, unmodified body and identical suffix queries.
        for z in (q, k, v):
            z[:, slots[1]] = z[:, slots[0]]
            for s in si[1:]:
                z[:, s] = z[:, si[0]]
        orig = old.attention(
            q[:, : len(old.ids)], k[:, : len(old.ids)], v[:, : len(old.ids)], cache, slide
        )[0]
        cur = rt.attention(q, k, v, cache, slide)[0]
        m = {key: cur[s] for key, s in zip(ns, si)}
        zo = {key: orig[s] for key, s in zip(standard_cases(), old.info[0][1])}
        for a, b in SHARED.items():
            assert torch.equal(zo[b], m[a]), (a, b)
        for i in range(16):
            pick = torch.tensor(query(i))[:, None]
            assert torch.equal(m[f"q_{i:02}"], torch.where(pick, zo["c02"], zo["c00"]))
        assert torch.equal(m["q_08"][:-1], zo["c00"][:-1])
        assert torch.equal(m[f"layer_{layer:02}"], zo["c02"])
        assert torch.equal(m[f"layer_{(layer + 1) % 30:02}"], zo["c00"])
        if not slide:
            assert not torch.equal(m["b0_01"], zo["c02"])
        print(
            "mask",
            int(slide),
            "layer",
            layer,
            "match to primary implementation",
            len(SHARED),
            "and receiving masks 16/16",
        )
    print("artificial full and sliding attention checks PASS")


if __name__ == "__main__":
    toy()
