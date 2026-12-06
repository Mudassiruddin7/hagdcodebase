"""Canonical ACDC (Conmy et al., NeurIPS 2023) on GPT-2: edge-level pruning of the component graph.

The baseline in ``acdc.py`` runs ACDC over transcoder features (HAGD's node space), which is not the
setting ACDC was published in.  This module is the published setting:

* nodes are the token+position embedding, every attention head and every MLP; the receivers are each
  head's query, key and value inputs, each MLP's input and the final residual stream (logits);
* an edge sender -> receiver carries the sender's output into the receiver's input; a removed edge carries
  the sender's output on a *corrupted* input instead (each receiver's input is the sum of its senders'
  outputs, so edges can be patched one at a time);
* the metric is KL(clean model || patched model) at the scored positions; receivers are visited in reverse
  topological order and an edge is removed when that raises the metric by less than ``tau``; nodes left
  without any outgoing edge lose all their incoming edges (they cannot reach the output).

``EdgeGPT2`` re-implements the GPT-2 forward pass on the model's own modules (layer norms, MLPs, and the
attention projections - including LoRA adapters, which are affine, by reading their effective weights), so a
graph with every edge present reproduces the model's logits exactly (tested).
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch

from ..data.tasks import Example, TaskBatch, encode_examples, score_batch
from ..utils import log


def _affine(module, d_in: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """(W, b) with module(x) == x @ W + b for an affine module (Conv1D / Linear, with or without LoRA)."""
    with torch.no_grad():
        b = module(torch.zeros(1, d_in, device=device, dtype=dtype))[0]
        w = module(torch.eye(d_in, device=device, dtype=dtype)) - b
    return w.float(), b.float()


class EdgeGPT2:
    """GPT-2 with every edge of the head/MLP graph individually patchable (see the module docstring)."""

    def __init__(self, lm) -> None:
        model = lm.model
        tr = model.transformer
        cfg = model.config
        if getattr(cfg, "scale_attn_by_inverse_layer_idx", False) or getattr(cfg, "reorder_and_upcast_attn", False):
            raise ValueError("EdgeGPT2 supports the standard GPT-2 attention only")
        self.lm, self.tr, self.head = lm, tr, model.lm_head
        self.L, self.H, self.d = len(tr.h), int(cfg.n_head), int(cfg.n_embd)
        self.dh = self.d // self.H
        self.scale = (1.0 / self.dh ** 0.5) if getattr(cfg, "scale_attn_weights", True) else 1.0
        dev, dt = lm.device, next(model.parameters()).dtype
        self.n_send = 1 + self.L * (self.H + 1)
        # per layer: query/key/value weights of each head (3H, d, dh) and biases (3H, dh); per-head output maps
        self.w_qkv, self.b_qkv, self.w_o, self.b_o = [], [], [], []
        for blk in tr.h:
            w, b = _affine(blk.attn.c_attn, self.d, dev, dt)  # (d, 3d)
            w3 = w.view(self.d, 3, self.H, self.dh).permute(1, 2, 0, 3).reshape(3 * self.H, self.d, self.dh)
            self.w_qkv.append(w3.contiguous())
            self.b_qkv.append(b.view(3, self.H, self.dh).reshape(3 * self.H, self.dh))
            wo, bo = _affine(blk.attn.c_proj, self.d, dev, dt)  # (d, d): rows h*dh:(h+1)*dh belong to head h
            self.w_o.append(wo.view(self.H, self.dh, self.d).contiguous())
            self.b_o.append(bo)
        # receivers: per layer 3H attention inputs (q heads, k heads, v heads), then the MLP; finally the output
        self.receivers: list[tuple] = []
        for li in range(self.L):
            self.receivers += [(li, kind, h) for kind in ("q", "k", "v") for h in range(self.H)]
            self.receivers.append((li, "mlp", None))
        self.receivers.append((self.L, "out", None))
        self.n_up = [self.upstream(r) for r in self.receivers]

    # ------------------------------------------------------------------ graph indexing
    def sender_head(self, li: int, h: int) -> int:
        return 1 + li * (self.H + 1) + h

    def sender_mlp(self, li: int) -> int:
        return 1 + li * (self.H + 1) + self.H

    def upstream(self, r: tuple) -> int:
        """Number of senders feeding receiver ``r`` (they are senders 0 .. n-1)."""
        li, kind, _ = r
        if kind == "out":
            return self.n_send
        return 1 + li * (self.H + 1) + (self.H if kind == "mlp" else 0)

    def sender_of_receiver(self, r: tuple) -> int | None:
        li, kind, h = r
        if kind == "out":
            return None
        return self.sender_mlp(li) if kind == "mlp" else self.sender_head(li, h)

    def full_mask(self) -> list[torch.Tensor]:
        return [torch.ones(n, dtype=torch.bool, device=self.lm.device) for n in self.n_up]

    def sender_names(self) -> list[str]:
        names = ["embed"]
        for li in range(self.L):
            names += [f"a{li}.{h}" for h in range(self.H)] + [f"m{li}"]
        return names

    # ------------------------------------------------------------------ forward
    def run(self, ids: torch.Tensor, mask: list[torch.Tensor] | None = None, corrupt: torch.Tensor | None = None,
            keep_outputs: bool = False):
        """Logits with the edges of ``mask`` present (others carry ``corrupt``'s sender outputs).

        ``mask=None`` is the unpatched model.  ``corrupt`` is the (n_senders, B, S, d) tensor of sender outputs on the
        corrupted input (``run(corrupt_ids, keep_outputs=True)``).  Returns logits, or (logits, outputs).
        """
        B, S = ids.shape
        tr, H = self.tr, self.H
        pos = torch.arange(S, device=ids.device)
        outs = torch.zeros(self.n_send, B, S, self.d, device=ids.device, dtype=torch.float32)
        outs[0] = (tr.wte(ids) + tr.wpe(pos)[None]).float()
        causal = torch.ones(S, S, dtype=torch.bool, device=ids.device).tril()
        patched = mask is not None and corrupt is not None
        if patched:
            csum = torch.cumsum(corrupt, 0)  # csum[n-1] = sum of the first n senders' corrupted outputs

        def receiver_input(rows: list[int], n: int) -> torch.Tensor:
            if not patched:
                return outs[:n].sum(0).expand(len(rows), B, S, self.d)
            m = torch.stack([mask[r] for r in rows]).float()  # (R, n)
            diff = outs[:n] - corrupt[:n]
            return csum[n - 1][None] + torch.einsum("rs,sbtd->rbtd", m, diff)

        r0 = 0
        for li, blk in enumerate(tr.h):
            n_attn = 1 + li * (H + 1)
            rows = list(range(r0, r0 + 3 * H))
            x = receiver_input(rows, n_attn)  # (3H, B, S, d)
            ln = blk.ln_1(x.to(blk.ln_1.weight.dtype)).float()
            qkv = torch.einsum("rbtd,rdk->rbtk", ln, self.w_qkv[li]) + self.b_qkv[li][:, None, None, :]
            q, k, v = qkv[:H], qkv[H:2 * H], qkv[2 * H:]
            att = torch.einsum("hbik,hbjk->hbij", q, k) * self.scale
            att = att.masked_fill(~causal, torch.finfo(att.dtype).min).softmax(-1)
            z = torch.einsum("hbij,hbjk->hbik", att, v)  # (H, B, S, dh)
            head_out = torch.einsum("hbtk,hkd->hbtd", z, self.w_o[li])
            head_out[0] = head_out[0] + self.b_o[li]  # the output bias is the same on every input: carried by head 0
            outs[1 + li * (H + 1): 1 + li * (H + 1) + H] = head_out
            n_mlp = n_attn + H
            xm = receiver_input([r0 + 3 * H], n_mlp)[0]
            outs[n_mlp] = blk.mlp(blk.ln_2(xm.to(blk.ln_2.weight.dtype))).float()
            r0 += 3 * H + 1
        xo = receiver_input([r0], self.n_send)[0]
        logits = self.head(tr.ln_f(xo.to(tr.ln_f.weight.dtype))).float()
        return (logits, outs) if keep_outputs else logits


# ---------------------------------------------------------------------- data: clean / corrupted pairs
def _row_lengths(lm, ex: Example) -> tuple[int, ...]:
    return tuple(len(lm.encode_pair(c, t)[0]) for c, t in ex.choices)


def resample_pairs(lm, examples: list[Example], seed: int = 0) -> list[tuple[Example, Example]]:
    """Each example paired with a different example of identical token lengths (resample ablation)."""
    rng = random.Random(seed)
    groups: dict[tuple, list[int]] = {}
    for i, ex in enumerate(examples):
        groups.setdefault(_row_lengths(lm, ex), []).append(i)
    pairs = []
    for idx in groups.values():
        if len(idx) < 2:
            continue
        rng.shuffle(idx)
        perm = idx[1:] + idx[:1]  # a cyclic shift of a shuffled group: nobody is paired with itself
        pairs += [(examples[a], examples[b]) for a, b in zip(idx, perm)]
    return pairs


def ioi_abc_pairs(lm, examples: list[Example], seed: int = 0, tries: int = 50) -> list[tuple[Example, Example]]:
    """IOI prompts paired with their ABC corruption (three different names; Wang et al. 2022, Conmy et al. 2023)."""
    from ..data.tasks import _NAMES

    rng = random.Random(seed)
    pairs = []
    for ex in examples:
        ctx = ex.choices[0][0]
        words = ctx.replace(",", " ,").split()
        a, b = words[1], words[3]  # "When {a} and {b} went to the {place} , {b} gave a {obj} to"
        want = _row_lengths(lm, ex)
        for _ in range(tries):
            x, y, z = rng.sample([n for n in _NAMES if n not in (a, b)], 3)
            c_ctx = ctx.replace(f"When {a} and {b}", f"When {x} and {y}", 1).replace(f", {b} gave", f", {z} gave", 1)
            corrupt = Example([(c_ctx, cont) for _, cont in ex.choices], ex.label, ex.meta)
            if _row_lengths(lm, corrupt) == want:
                pairs.append((ex, corrupt))
                break
    return pairs


def pair_batches(lm, pairs: list[tuple[Example, Example]], kind: str, batch_size: int, max_len: int):
    clean = encode_examples(lm, [p[0] for p in pairs], kind, batch_size, max_len)
    corrupt = encode_examples(lm, [p[1] for p in pairs], kind, batch_size, max_len)
    for a, b in zip(clean, corrupt):
        assert a.input_ids.shape == b.input_ids.shape, "clean and corrupted batches must align"
    return list(zip(clean, corrupt))


# ---------------------------------------------------------------------- ACDC
class _Batches:
    """Clean / corrupted batches with the cached corrupted sender outputs and clean reference distributions."""

    def __init__(self, net: EdgeGPT2, pairs: list[tuple[TaskBatch, TaskBatch]], ablation: str = "resample") -> None:
        """``ablation``: "resample" - removed edges carry the sender's output on the paired corrupted input;
        "mean" - its mean output over the batch at the same position (mean ablation)."""
        assert ablation in ("resample", "mean")
        dev = net.lm.device
        self.items = []
        with torch.no_grad():
            for clean, corrupt in pairs:
                clean, corrupt = clean.to(dev), corrupt.to(dev)
                if ablation == "mean":
                    _, outs = net.run(clean.input_ids, keep_outputs=True)
                    outs = outs.mean(1, keepdim=True).expand_as(outs).contiguous()
                else:
                    _, outs = net.run(corrupt.input_ids, keep_outputs=True)
                ref = score_batch(net.run(clean.input_ids), clean)
                self.items.append((clean, outs, ref["dist"], ref["correct"].float().mean().item(), clean.n_examples))

    def kl(self, net: EdgeGPT2, mask) -> float:
        tot, n = 0.0, 0
        with torch.no_grad():
            for clean, corr, ref, _, ne in self.items:
                dist = score_batch(net.run(clean.input_ids, mask, corr), clean)["dist"]
                tot += float((ref.exp() * (ref - dist)).sum(-1).clamp_min(0).mean()) * ne
                n += ne
        return tot / max(n, 1)

    def accuracy(self, net: EdgeGPT2, mask) -> float:
        tot, n = 0.0, 0
        with torch.no_grad():
            for clean, corr, _, _, ne in self.items:
                tot += float(score_batch(net.run(clean.input_ids, mask, corr), clean)["correct"].float().sum())
                n += ne
        return tot / max(n, 1)

    def full_accuracy(self) -> float:
        n = sum(it[4] for it in self.items)
        return sum(it[3] * it[4] for it in self.items) / max(n, 1)


def alive_senders(net: EdgeGPT2, mask) -> set[int]:
    """Senders with at least one outgoing edge in ``mask``."""
    alive = set()
    for r, m in enumerate(mask):
        alive.update(int(s) for s in torch.nonzero(m).flatten().tolist())
    return alive


def acdc(net: EdgeGPT2, data: _Batches, tau: float, max_minutes: float = 1e9) -> tuple[list[torch.Tensor], dict]:
    """ACDC (Conmy et al. 2023, Algorithm 1): reverse topological sweep over receivers, edge removal if the KL
    to the clean model grows by less than ``tau``."""
    t0 = time.time()
    mask = net.full_mask()
    cur = data.kl(net, mask)
    tests, timed_out = 0, False
    for r in reversed(range(len(net.receivers))):
        own = net.sender_of_receiver(net.receivers[r])
        if own is not None and not any(bool(mask[q][own]) for q in range(len(mask)) if net.n_up[q] > own):
            mask[r][:] = False  # the node reaches nothing downstream: its inputs are irrelevant
            continue
        for s in reversed(range(net.n_up[r])):
            mask[r][s] = False
            new = data.kl(net, mask)
            tests += 1
            if new - cur < tau:
                cur = new
            else:
                mask[r][s] = True
        if (time.time() - t0) / 60 > max_minutes:
            timed_out = True
            log.warning("canonical ACDC: time budget reached at receiver %d of %d", len(net.receivers) - r, len(net.receivers))
            break
    edges = int(sum(int(m.sum()) for m in mask))
    alive = sorted(alive_senders(net, mask))
    names = net.sender_names()
    return mask, {"tau": tau, "kl": cur, "edges": edges, "edges_total": int(sum(net.n_up)), "tests": tests,
                  "nodes": [names[s] for s in alive], "n_nodes": len(alive), "seconds": time.time() - t0,
                  "timed_out": timed_out}


# Wang et al. (2022) IOI circuit in GPT-2 Small (name movers, negative and backup name movers, S-inhibition,
# induction, duplicate-token and previous-token heads): the ground truth ACDC was validated against.
IOI_HEADS = {"a9.9", "a9.6", "a10.0", "a10.7", "a11.10", "a7.3", "a7.9", "a8.6", "a8.10", "a5.5", "a5.8", "a5.9", "a6.9",
             "a0.1", "a0.10", "a3.0", "a2.2", "a4.11", "a9.0", "a9.7", "a10.1", "a10.2", "a10.6", "a10.10", "a11.2", "a11.9"}
