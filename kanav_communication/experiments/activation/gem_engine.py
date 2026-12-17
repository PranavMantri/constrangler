"""CPU inference for auditing archived Gemma choices. Uses the public BF16 weights and the
installed Transformers model. Packs trace branches behind an audited causal mask.
"""

import itertools
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_gemma(threads):
    from safetensors import safe_open
    from transformers.models.gemma4 import modeling_gemma4 as g

    D = Path(os.environ["GEMMA_DIR"])
    torch.set_num_threads(threads)
    q = g.Gemma4TextConfig.from_pretrained(D, local_files_only=True)
    q._attn_implementation = "sdpa"
    q._experts_implementation = "eager"
    with torch.device("meta"):
        m = g.Gemma4TextModel(q)
    params = {}
    for f in sorted(D.glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as store:
            for k in store.keys():
                if k.startswith("model.language_model."):
                    params[k.removeprefix("model.language_model.")] = store.get_tensor(k)
    assert len(params) == 657 and not (set(m.state_dict()) ^ set(params))
    m.load_state_dict(params, strict=True, assign=True)
    m.embed_tokens.embed_scale = torch.tensor(m.embed_tokens.scalar_embed_scale)
    m.rotary_emb = g.Gemma4TextRotaryEmbedding(q)
    assert all(v.device.type == "cpu" for v in itertools.chain(m.buffers(), m.parameters()))
    assert all(v.dtype == torch.bfloat16 for v in m.parameters()), {v.dtype for v in m.parameters()}
    assert (
        not q.hidden_size_per_layer_input
        and not q.num_kv_shared_layers
        and q.enable_moe_block
        and q.tie_word_embeddings
    )
    m.requires_grad_(False)
    m.eval()
    return m


def experts(layer, x, indices, rates, block=128):
    """Same gather and accumulation order as eager's torch.where. Avoid a token x expert one-hot."""
    n = x.shape[0]
    E = layer.num_experts
    lookup = indices.T.contiguous().view(-1)
    sums = torch.bincount(lookup, minlength=E).tolist()
    ids = lookup.argsort(stable=True)
    tok = ids % n
    w = rates.T.contiguous().view(-1).index_select(0, ids)
    begin = 0
    y = torch.zeros_like(x)
    for ix, size in enumerate(sums):
        if not size:
            continue
        end = begin + size
        t = tok[begin:end]
        a = x.index_select(0, t)

        # A future token can change the number of rows routed to an expert.
        # Keep arithmetic on the evaluated row independent of this batch count.
        # Unpadded shapes can select different CPU kernels and 1-ulp drift can
        # alter the next layer's active experts. Use fixed-height blocks.
        def project(a):
            gate, up = F.linear(a, layer.gate_up_proj[ix]).chunk(2, dim=-1)
            return F.linear(layer.act_fn(gate) * up, layer.down_proj[ix])

        if block:
            if size % block:
                a = F.pad(a, (0, 0, 0, block - size % block))
            r = torch.cat([project(t0) for t0 in a.split(block, dim=0)])[:size]
        else:
            r = project(a)
        z = r * w[begin:end, None]
        y.index_add_(0, t, z.to(x.dtype))
        begin = end
    assert begin == len(ids)
    return y


class Packet:
    """One common prompt and a list of independent continuations, each with arbitrary
    side branches. A side branch can see a prefix of its own continuation plus its own history.
    No child can affect its parent. Absolute positions are never advanced by another branch.
    """

    def __init__(self, base, paths=(), past=0, window=1024):
        # paths is (body, [(branch point, sequence),...]) list
        assert base
        self.base = base
        self.past = past
        self.paths = paths
        self.stem = past + len(base)
        self.ids = list(base)
        self.pos = list(range(past, self.stem))
        self.groups = []
        self.line = []
        self.leaf = []
        self.win = window
        self._base()
        for body, leaves in paths:
            self._add(body, leaves)
        self.x = torch.tensor(self.ids, dtype=torch.long)
        self.positions = torch.tensor(self.pos, dtype=torch.long)[None, :]

    def _base(self):
        start = self.past
        total = self.stem
        # For long attention on the trunk split into tiles for reduced memory.
        for slide in (False, True):
            chunks = []
            for left in range(start, total, 768 if slide else 1600):
                right = min(left + (768 if slide else 1600), total)
                lo = max(0, left + 1 - self.win) if slide else 0
                pi = torch.arange(left, right)[:, None]
                ki = torch.arange(lo, right)[None, :]
                mask = ki <= pi
                if slide:
                    mask = mask & (ki > pi - self.win)
                chunks.append((left - start, right - start, lo, right, mask.contiguous()))
            self.groups.append(chunks)
        self.body = {False: [], True: []}

    def _add(self, seq, leaves):
        start = len(self.ids)
        m = len(seq)
        base = self.stem
        self.ids.extend(seq)
        self.pos.extend(range(base, base + m))
        self.line.append(np.arange(start, start + m, dtype=np.int64))
        self.leaf.append([])
        edges = list(range(1, 1 + m))
        labels = [0] * m
        for z, (at, tokens) in enumerate(leaves):
            assert 0 <= at <= m
            j = len(self.ids)
            length = len(tokens)
            self.leaf[-1].append(np.arange(j, j + length, dtype=np.int64))
            self.ids.extend(tokens)
            self.pos.extend(range(base + at, base + at + length))
            labels.extend([1 + z] * length)
            edges.extend([at] * length)
        n = len(self.ids) - start
        q = torch.tensor(self.pos[start:])[:, None] - base
        tag = torch.tensor(labels)[:, None]
        qend = torch.tensor(edges)[:, None]
        # main keys visible up to branch edge, branch keys visible for current branch only
        inside = ((tag.T == 0) & (q.T < qend)) | ((tag > 0) & (tag.T == tag) & (q.T <= q))
        for slide in (False, True):
            lo = max(0, base - self.win + 1) if slide else 0
            outer = torch.ones((n, base - lo), dtype=torch.bool)
            if slide:
                outer &= torch.arange(lo - base, 0)[None, :] > q - self.win
                inner = inside & (q.T > q - self.win)
            else:
                inner = inside
            mask = torch.cat((outer, inner), 1).contiguous()
            self.body[slide].append((start, start + n, lo, mask))

    def attention(self, q, k, v, cache, sliding, store=False):
        # [H,T,D] inputs. A zero-stride dimension maps contiguous query groups onto their KV head.
        n, L, D = q.shape
        h = k.shape[0]
        g = n // h
        result = torch.empty_like(q.transpose(0, 1), memory_format=torch.contiguous_format)

        def call(i, j, kk, vv, valid):
            assert kk.shape[1] == valid.shape[1]
            y = F.scaled_dot_product_attention(
                q[:, i:j].reshape(h, g, j - i, D),
                kk[:, None].expand(-1, g, -1, -1),
                vv[:, None].expand(-1, g, -1, -1),
                attn_mask=valid,
                dropout_p=0.0,
                scale=1.0,
            )
            result[i:j] = y.reshape(n, j - i, D).transpose(0, 1)

        b = len(self.base)
        if cache is None:
            assert not self.past
            kk = k[:, :b]
            vv = v[:, :b]
            trim = 0
        else:
            ck, cv = cache
            trim = self.past - ck.shape[1]
            kk = torch.cat((ck, k[:, :b]), 1)
            vv = torch.cat((cv, v[:, :b]), 1)
        for i, j, lo, right, mask in self.groups[int(sliding)]:
            assert lo >= trim
            call(i, j, kk[:, lo - trim : right - trim], vv[:, lo - trim : right - trim], mask)
        for i, j, lo, mask in self.body[sliding]:
            assert lo >= trim
            keys = torch.cat((kk[:, lo - trim :], k[:, i:j]), dim=1)
            vals = torch.cat((vv[:, lo - trim :], v[:, i:j]), dim=1)
            call(i, j, keys, vals, mask)
            del keys, vals
        if store:
            keep = max(0, kk.shape[1] - self.win + 1) if sliding else 0
            state = (
                kk[:, keep:].clone(memory_format=torch.contiguous_format),
                vv[:, keep:].clone(memory_format=torch.contiguous_format),
            )
        else:
            state = None
        return result.view(L, n * D), state


def attention(layer, x, pe, pack, cache, store):
    from transformers.models.gemma4 import modeling_gemma4 as g

    assert not layer.is_kv_shared_layer and layer.scaling == 1.0
    cos, sin = pe

    def rotate(y, hnorm):
        return g.apply_rotary_pos_emb(hnorm(y), cos, sin, unsqueeze_dim=2)[0].transpose(0, 1)

    def shape(v):
        return v.view(1, len(x), -1, layer.head_dim)

    q = rotate(shape(layer.q_proj(x)), layer.q_norm)
    raw = shape(layer.k_proj(x))
    k = rotate(raw, layer.k_norm)
    v = layer.v_norm(raw if layer.v_proj is None else shape(layer.v_proj(x)))[0].transpose(0, 1)
    z, c = pack.attention(q, k, v, cache, layer.is_sliding, store)
    return layer.o_proj(z), c


class Gemma:
    def __init__(self, threads):
        self.m = load_gemma(threads)
        self.cap = self.m.config.final_logit_softcapping
        self.W = self.m.embed_tokens.weight

    @torch.inference_mode()
    def logits(self, h):
        # same dtype as HF, with bottleneck projected only for scored token locations
        out = F.linear(h, self.W)
        if self.cap is not None:
            out = (out / self.cap).tanh() * self.cap
        return out.float()

    @torch.inference_mode()
    def run(self, pack, cache=None, store=False, hook=None, profile=False):
        layer_time = np.zeros(5)
        tm = time.monotonic()
        m = self.m
        x = m.embed_tokens(pack.x)
        pe = {k: m.rotary_emb(x[None], pack.positions, k) for k in set(m.config.layer_types)}
        stored = []
        for i, L in enumerate(m.layers):
            if hook is not None:
                x = hook(i, x)
            a = time.monotonic()
            r, c = attention(
                L.self_attn,
                L.input_layernorm(x),
                pe[L.self_attn.layer_type],
                pack,
                cache[i] if cache else None,
                store,
            )
            if store:
                stored.append(c)
            x = x + L.post_attention_layernorm(r)
            b = time.monotonic()
            y = L.post_feedforward_layernorm_1(L.mlp(L.pre_feedforward_layernorm(x)))
            _, w, idx = L.router(x)
            c0 = time.monotonic()
            z = experts(L.experts, L.pre_feedforward_layernorm_2(x), idx, w)
            e = time.monotonic()
            x = (
                x + L.post_feedforward_layernorm(y + L.post_feedforward_layernorm_2(z))
            ) * L.layer_scalar
            layer_time += np.array(
                [b - a, c0 - b, e - c0, time.monotonic() - e, time.monotonic() - a]
            )
            if profile and i in (0, 5, 14, 29):
                print("layer", i, len(x), layer_time.round(3), flush=True)
        if hook is not None:
            x = hook(len(m.layers), x)
        if profile:
            print("elapsed", round(time.monotonic() - tm, 3), flush=True)
        return m.norm(x), stored
