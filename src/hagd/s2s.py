"""Sparse-to-sparse fine-tuning of trained transcoders (Kaneko, Niwa & Baldwin 2026, arXiv:2611.33640).

HAGD's dictionaries are trained layer by layer to reconstruct their own hidden state (Eq. 4); nothing makes
the sparse code at one instrumented layer predict the code at the next, although attribution graphs are
built from exactly those layer-to-layer links.  S2S Phase 2 adds that objective, trained from the output
backwards with every later layer frozen:

    last layer  L = KL( p_model || p_model(h_L replaced by D_L z_L) )                          (S2S Eq. 5)
    layer t     L = || TopK(E_{t+1}(F_{t->t+1}(D_t z_t))) - TopK(E_{t+1}(h_{t+1})) ||^2        (S2S Eq. 6-8)

where F_{t->t+1} is the frozen model between the two instrumented blocks (the residual stream after block
t is replaced by its reconstruction and the blocks up to the next instrumented one run unchanged), E_{t+1}
is the (already fine-tuned, frozen) encoder of the next layer, and the target code comes from the true
hidden state.  Adaptations, all deliberate: HAGD's dictionaries reconstruct the residual stream of their
own layer (S2S maps h_t to h_{t+1}), so the reconstruction term is kept with weight ``recon_weight`` - the
dictionary must still serve the replacement model the attribution graphs are built on; the S2S term is
normalised by the target code's energy so both terms are fractions of unexplained variance; decoder
columns stay at unit norm (S2S Eq. 9).  ``correspondence`` computes the paper's linearised coupling
metrics (S2S Eq. 10-14: top-5 ratio, column-wise effective rank).
"""

from __future__ import annotations

import copy
import math
import time

import torch

from .data.corpus import token_batches
from .models import LM, StopForward
from .transcoder import CrossLayerTranscoder
from .utils import log


def _content_mask(ids: torch.Tensor) -> torch.Tensor:
    m = torch.ones_like(ids, dtype=torch.bool)
    m[:, 0] = False  # the BOS state is an outlier every dictionary leaves alone
    return m


def _layer_loss(lm: LM, tc: CrossLayerTranscoder, ids: torch.Tensor, t: int, k_fine: int, recon_weight: float,
                kl_weight: float) -> tuple[torch.Tensor, dict]:
    """S2S loss of layer index ``t`` on one batch of token ids (gradients reach layer t's dictionary only)."""
    layers, last = tc.layers, t == len(tc.layers) - 1
    mask = _content_mask(ids)
    with torch.no_grad():
        if last:
            ref = torch.log_softmax(lm.run(ids, None).float(), -1)[mask]
            target = None
        else:
            h_next = lm.hidden_states(ids, None, [layers[t + 1]])[0]
            target = tc.topk(tc.pre_acts(h_next, t + 1), k_fine)[mask]
    store: dict = {}

    def replace(h: torch.Tensor) -> torch.Tensor:
        x = h.detach().float()
        f = tc.topk(tc.pre_acts(x, t), k_fine)
        xs = tc.standardize(x, t)
        store["recon"] = ((xs - f @ tc.W_dec[t].t()).pow(2).sum(-1))[mask].mean() / xs[mask].pow(2).sum(-1).mean().clamp_min(1e-8)
        return torch.where(mask.unsqueeze(-1), tc.decode(f, t), x)

    def capture(h: torch.Tensor) -> None:
        store["h_next"] = h.float()
        raise StopForward

    fns = {layers[t]: replace} if last else {layers[t]: replace, layers[t + 1]: capture}
    out = lm.run(ids, None, fns)
    if last:
        logp = torch.log_softmax(out.float(), -1)[mask]
        s2s = (ref.exp() * (ref - logp)).sum(-1).mean()
    else:
        pred = tc.topk(tc.pre_acts(store["h_next"], t + 1), k_fine)[mask]
        s2s = (pred - target).pow(2).sum(-1).mean() / target.pow(2).sum(-1).mean().clamp_min(1e-8)
    loss = kl_weight * s2s + recon_weight * store["recon"]
    return loss, {"s2s": float(s2s.detach()), "recon": float(store["recon"].detach())}


def s2s_finetune(lm: LM, tc: CrossLayerTranscoder, cfg, seed: int = 0, state: dict | None = None,
                 on_layer_done=None, ids_stream=None) -> tuple[CrossLayerTranscoder, dict]:
    """Phase 2 of S2S on a copy of ``tc``: layers from last to first, later layers frozen.

    ``state`` (``{"done": [...], "history": [...]}``) resumes a partly fine-tuned dictionary;
    ``on_layer_done(tc, state)`` is called after each layer (checkpointing); ``ids_stream`` (an iterator of
    token-id batches) replaces the training corpus.
    """
    s = cfg.s2s
    tc = copy.deepcopy(tc)
    tc.train()
    k_fine = int(s.get("k_fine") or tc.k)
    state = state or {"done": [], "history": [], "k_fine": k_fine}
    c = cfg.corpus
    steps = int(s.steps_per_layer)
    budget = float(s.get("max_minutes") or 1e9)
    t0 = time.time()
    corpus = ids_stream if ids_stream is not None else token_batches(
        lm, c.source, c.subsets, int(c.ctx_len), int(s.batch_seqs), seed + 7919 * (1 + len(state["done"])), bool(c.english_only))
    for p in tc.parameters():
        p.requires_grad_(False)
    with lm.adapter_on(False):
        for t in reversed(range(len(tc.layers))):
            if t in state["done"]:
                continue
            params = [tc.W_enc[t], tc.b_enc[t], tc.W_dec[t]]
            for p in params:
                p.requires_grad_(True)
            opt = torch.optim.Adam(params, lr=float(s.lr))
            hist = []
            for step in range(steps):
                for g in opt.param_groups:  # cosine annealing within the layer (S2S: Adam + cosine)
                    g["lr"] = float(s.lr) * 0.5 * (1 + math.cos(math.pi * step / steps))
                ids = next(corpus).to(lm.device)
                loss, st = _layer_loss(lm, tc, ids, t, k_fine, float(s.recon_weight), float(s.kl_weight))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                with torch.no_grad():
                    tc.W_dec[t].div_(tc.W_dec[t].norm(dim=0, keepdim=True).clamp_min(1e-8))
                hist.append(st)
                if step % 100 == 0 or step == steps - 1:
                    log.info("s2s %s layer %d (block %d) step %d/%d | s2s %.4f recon %.4f", lm.key, t, tc.layers[t], step + 1,
                             steps, st["s2s"], st["recon"])
            for p in params:
                p.requires_grad_(False)
            tail = hist[-max(1, len(hist) // 5):]
            state["done"].append(t)
            state["history"].append({"layer": t, "block": tc.layers[t],
                                     **{k: sum(h[k] for h in tail) / len(tail) for k in ("s2s", "recon")}})
            if on_layer_done is not None:
                on_layer_done(tc, state)
            if (time.time() - t0) / 60 > budget:
                log.warning("s2s %s: time budget of %s min reached; %d of %d layers done", lm.key, budget,
                            len(state["done"]), len(tc.layers))
                break
    tc.eval()
    tc.k = k_fine
    state["complete"] = len(state["done"]) == len(tc.layers)
    return tc, state


@torch.no_grad()
def correspondence(tc: CrossLayerTranscoder, chunk: int = 2048, eps: float = 1e-12) -> dict:
    """S2S Eq. 10-14 per adjacent pair: M = E_{t+1} D_t (in raw activation space), column-normalised |M|,
    mean top-5 mass (higher = more concentrated) and mean column effective rank exp(H) (lower = more)."""
    top5, rank = [], []
    for t in range(len(tc.layers) - 1):
        w_enc = tc.W_enc[t + 1].float()
        ratio = float(tc.scale[t]) / float(tc.scale[t + 1])
        t5, er, n = 0.0, 0.0, 0
        for i in range(0, tc.m, chunk):
            m_cols = (w_enc @ tc.W_dec[t][:, i:i + chunk].float()).abs() * ratio  # (m_next, chunk)
            p = m_cols / (m_cols.sum(0, keepdim=True) + eps)
            t5 += float(p.topk(5, dim=0).values.sum(0).sum())
            er += float(torch.exp(-(p * torch.log(p + eps)).sum(0)).sum())
            n += p.shape[1]
        top5.append(t5 / n)
        rank.append(er / n)
    return {"top5_ratio": top5, "effective_rank": rank,
            "mean_top5_ratio": sum(top5) / max(len(top5), 1), "mean_effective_rank": sum(rank) / max(len(rank), 1)}


@torch.no_grad()
def code_consistency(lm: LM, tc: CrossLayerTranscoder, cfg, seed: int, n_batches: int = 8, ids_stream=None) -> dict:
    """Held-out S2S quality per adjacent pair: share of the next layer's code energy that decoding layer t's
    code, running the frozen model to t+1 and encoding recovers (1 - normalised S2S loss), plus FVU."""
    s, c = cfg.s2s, cfg.corpus
    stream = ids_stream if ids_stream is not None else token_batches(
        lm, c.source, c.subsets, int(c.ctx_len), int(s.batch_seqs), seed + 999_331, bool(c.english_only))
    k = tc.k
    s2s = [0.0] * (len(tc.layers) - 1)
    recon = [0.0] * len(tc.layers)
    with lm.adapter_on(False):
        for _ in range(n_batches):
            ids = next(stream).to(lm.device)
            for t in range(len(tc.layers) - 1):
                _, st = _layer_loss(lm, tc, ids, t, k, 1.0, 1.0)
                s2s[t] += st["s2s"] / n_batches
                recon[t] += st["recon"] / n_batches
            _, st = _layer_loss(lm, tc, ids, len(tc.layers) - 1, k, 1.0, 1.0)
            recon[-1] += st["recon"] / n_batches
    return {"code_r2": [1 - x for x in s2s], "fvu_standardised": recon,
            "mean_code_r2": 1 - sum(s2s) / max(len(s2s), 1), "mean_fvu_standardised": sum(recon) / len(recon)}
