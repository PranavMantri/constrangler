"""Score the private first action in equal-length blocks in the standard and intervention runs.
Cached trunk, history through the reasoning opener, first 64 reasoning tokens, remaining reasoning,
optional insert, end and first call, second call. Expose the same keys to each shared block.
"""

import torch

from .branch_memory import OPEN, Counterfactual, sdpa


class Segmented(Counterfactual):
    def attention(self, q, k, v, cache, sliding, store=False):
        # The reference implementation handles all suffix variants, including the cache replacements.
        # Recompute the ordinary bodies in three smaller tiles. Suffix K,V here are generated
        # *before* the attention result of this layer. The replacement takes effect next layer.
        out, _ = super().attention(q, k, v, cache, sliding, store)
        n, L, d = q.shape
        trim = self.base - cache[0][0].size(1)
        for slots, si, npre, nr in self.info:
            mask = self.mask(npre, nr, trim, sliding)[0]
            for sender, s in enumerate(slots):
                kk, vv = cache[sender]
                a = npre - self.base + len(OPEN)
                for left, h in [(0, a), (a, a + min(64, nr)), (a + min(64, nr), a + nr)]:
                    if left == h:
                        continue
                    part = slice(s.start + left, s.start + h)
                    kk = torch.cat((kk, k[:, part]), 1)
                    vv = torch.cat((vv, v[:, part]), 1)
                    out[part] = sdpa(
                        q[:, part], kk, vv, mask[left:h, : kk.size(1)].contiguous()
                    ).reshape(h - left, -1)
        return out, None
