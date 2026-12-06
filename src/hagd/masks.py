"""HAGD v2 pruning: learned hard-concrete gates over HAGD's ranked candidates.

Eq. 2 asks for the smallest circuit whose score reaches theta.  The v1 protocol approaches it with Eq. 9,
removing one feature at a time with a validation pass per test; on candidate sets of thousands of
features that runs out of its time budget long before the circuit is minimal, and minimising directly
against the validation split overfits it (validation ~0.91 vs held-out 0.75-0.89 in the claims run).

Here every candidate gets a stochastic gate (hard concrete; Louizos et al. 2018), trained through the
frozen model to keep its output distribution (KL to the full model) on a separate *train* split, while an
expected-size penalty walks the circuit down a geometric size schedule - the learned-mask formulation of
circuit discovery (edge pruning, Bhaskar et al. 2024; multi-granular node pruning, Haider et al. 2026).
HAGD's hierarchical, GNN-guided ranking supplies the candidates and the gates' initial order ("attribute,
then prune"; Gu et al. 2025).  Several runs on bootstrap resamples of the train split are combined by
selection frequency (stability selection; Nikankin et al. 2025).  The circuit is the smallest schedule
point whose *validation* score reaches theta; every reported number comes from the *test* split.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .data.tasks import TaskBatch, score_batch
from .replacement import FeatureModel, FeatureStats, SoftIntervention
from .utils import free_memory, is_oom, log

BETA, LO, HI = 2.0 / 3.0, -0.1, 1.1  # hard-concrete temperature and stretch interval (Louizos et al. 2018)


class Gates(torch.nn.Module):
    """One hard-concrete gate per candidate feature."""

    def __init__(self, init_logits: torch.Tensor) -> None:
        super().__init__()
        self.log_alpha = torch.nn.Parameter(init_logits.detach().clone().float())

    def noise(self) -> torch.Tensor:
        return torch.rand_like(self.log_alpha).clamp(1e-6, 1 - 1e-6)

    def weights(self, u: torch.Tensor) -> torch.Tensor:
        """A gate sample in [0, 1] for the uniform noise ``u`` (exactly 0 or 1 with positive probability)."""
        s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + self.log_alpha) / BETA)
        return (s * (HI - LO) + LO).clamp(0.0, 1.0)

    def expected_size(self) -> torch.Tensor:
        """E[number of open gates] (the L0 penalty)."""
        return torch.sigmoid(self.log_alpha - BETA * math.log(-LO / HI)).sum()

    def order(self) -> np.ndarray:
        return np.argsort(-self.log_alpha.detach().float().cpu().numpy(), kind="stable")


def size_schedule(n_candidates: int, t_min: int, shrink: float) -> list[int]:
    """Geometric target sizes below the candidate count, down to ``t_min``."""
    sizes, t = [], int(n_candidates)
    while t > t_min:
        t = max(int(t_min), int(t * float(shrink)))
        sizes.append(t)
    return sizes


def combine(orders: list[np.ndarray], t: int) -> np.ndarray:
    """The ``t`` candidates chosen most often among the runs' top ``t`` (ties: better mean rank)."""
    n = len(orders[0])
    ranks = np.empty((len(orders), n), dtype=np.int64)
    for r, o in enumerate(orders):
        ranks[r, o] = np.arange(n)
    count = (ranks < t).sum(0)
    mean_rank = ranks.mean(0)
    return np.lexsort((mean_rank, -count))[:t]


class _Trainer:
    """Gate optimisation for one candidate set (all bootstrap runs)."""

    def __init__(self, fm: FeatureModel, stats: FeatureStats, graph, cand: np.ndarray, batches: list[TaskBatch], mcfg,
                 vcfg, seed: int) -> None:
        self.fm, self.stats, self.batches = fm, stats, batches
        dev = fm.lm.device
        layer = graph.node_layer[cand]
        self.pos = [torch.as_tensor(np.nonzero(layer == li)[0], dtype=torch.long, device=dev) for li in range(fm.n_layers)]
        self.idx = [torch.as_tensor(graph.node_feat[cand[p.cpu().numpy()]], dtype=torch.long, device=dev) for p in self.pos]
        self.n = len(cand)
        self.err, self.abl = str(vcfg.error_mode), str(vcfg.ablation)
        self.rho, self.lr = float(mcfg.rho), float(mcfg.lr)
        self.parts = 1  # chunks per batch (grows on out-of-memory; the gradient is unchanged)
        self.refs: dict[tuple, torch.Tensor] = {}
        init = torch.linspace(float(mcfg.init_high), float(mcfg.init_low), self.n)  # HAGD's ranking as the prior
        b_runs = max(1, int(mcfg.bootstrap))
        self.gates = [Gates(init).to(dev) for _ in range(b_runs)]
        self.opts = [torch.optim.Adam(g.parameters(), lr=self.lr) for g in self.gates]
        rngs = [np.random.default_rng(seed + 1000 * r) for r in range(b_runs)]
        # run 0 uses the train split as it is; the others bootstrap resamples of its batches
        self.pools = [np.arange(len(batches))] + [rngs[r].choice(len(batches), len(batches), replace=True) for r in range(1, b_runs)]
        self.rngs, self.queues = rngs, [[] for _ in range(b_runs)]
        torch.manual_seed(seed)

    def _next(self, r: int) -> int:
        if not self.queues[r]:
            q = list(self.pools[r])
            self.rngs[r].shuffle(q)
            self.queues[r] = q
        return int(self.queues[r].pop())

    def _ref(self, bi: int, j: int, part: TaskBatch) -> torch.Tensor:
        key = (bi, self.parts, j)
        if key not in self.refs:
            with torch.no_grad():
                self.refs[key] = score_batch(self.fm.forward(part, None), part)["dist"].float().cpu()
        return self.refs[key]

    def step(self, r: int, target: int) -> float:
        """One optimiser step of run ``r`` towards ``target`` open gates; returns the batch KL."""
        g, opt = self.gates[r], self.opts[r]
        bi = self._next(r)
        b = self.batches[bi]
        dev = self.fm.lm.device
        while True:
            try:
                opt.zero_grad(set_to_none=True)
                u = g.noise()
                total = 0.0
                for j, part in enumerate(b.split(self.parts)):
                    part = part.to(dev)
                    ref = self._ref(bi, j, part).to(dev)
                    w = g.weights(u)  # same noise for every chunk: one sample per step
                    iv = SoftIntervention(self.fm, self.stats, self.idx, [w[p] for p in self.pos], self.err, self.abl)
                    # forward and backward inside the hooks: gradient checkpointing re-runs the blocks during backward
                    with self.fm.active(part, iv):
                        dist = score_batch(self.fm.lm.logits(part.input_ids, part.attention_mask), part)["dist"].float()
                        kl = (ref.exp() * (ref - dist)).sum(-1).clamp_min(0).mean() * (part.n_examples / b.n_examples)
                        kl.backward()
                    total += float(kl.detach())
                penalty = self.rho * ((g.expected_size() - float(target)) / self.n) ** 2
                penalty.backward()
                opt.step()
                return total
            except RuntimeError as err:
                if not is_oom(err) or self.parts >= b.n_examples:
                    raise
                free_memory()
                self.parts *= 2
                log.info("gates: out of memory - %d chunks per batch from now on", self.parts)


def mask_prune(fm: FeatureModel, graph, stats: FeatureStats, order: np.ndarray, prefix_len: int, batches: list[TaskBatch],
               evaluate, crit, theta: float, mcfg, vcfg, seed: int = 0, keep_stages: bool = False) -> tuple[np.ndarray, dict]:
    """Smallest gate-selected circuit whose validation score reaches ``theta`` (see the module docstring).

    ``order`` is HAGD's ranking of the graph's vertices and ``prefix_len`` the size of the ranked prefix the
    size search (Eq. 2) selected; ``evaluate`` / ``crit`` score a vertex set on the validation split.
    """
    t0 = time.time()
    order = np.asarray(order, dtype=np.int64)
    n_c = int(min(len(order), max(int(mcfg.min_candidates), math.ceil(float(mcfg.candidate_factor) * max(prefix_len, 1)))))
    cand = order[:n_c]
    prefix = order[:prefix_len]
    sizes = size_schedule(n_c, int(mcfg.t_min), float(mcfg.shrink))
    steps, patience = int(mcfg.steps_per_stage), int(mcfg.patience)
    budget = float(mcfg.get("max_minutes") or 1e9)
    lm = fm.lm
    checkpointing = bool(mcfg.get("gradient_checkpointing", False)) and hasattr(lm.model, "gradient_checkpointing_enable")
    tr = _Trainer(fm, stats, graph, cand, batches, mcfg, vcfg, seed)
    trace, stage_nodes, passing, fails, out_of_time, kl = [], [], [], 0, False, float("nan")
    if checkpointing:
        lm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.model.train()
    try:
        for stage, t in enumerate(sizes):
            kls = [tr.step(r, t) for _ in range(steps) for r in range(len(tr.gates))]
            kl = float(np.mean(kls[-max(1, len(kls) // 4):]))
            nodes = cand[combine([g.order() for g in tr.gates], t)]
            stage_nodes.append(nodes)
            res = evaluate(nodes)
            score = float(crit(res))
            trace.append({"stage": stage, "size": int(t), "score": score, "acc": res["acc"], "loss": res["loss"], "train_kl": kl,
                          "expected_size": float(np.mean([float(g.expected_size().detach()) for g in tr.gates]))})
            if score >= theta:
                passing.append(nodes)
                fails = 0
            else:
                fails += 1
                if fails >= patience:
                    break
            if (time.time() - t0) / 60 > budget:
                out_of_time = True
                log.warning("gates: time budget of %s min reached at size %d", budget, t)
                break
    finally:
        if checkpointing:
            lm.model.gradient_checkpointing_disable()
            lm.model.eval()
    prefix_score = float(crit(evaluate(prefix))) if len(prefix) else float("-inf")
    if prefix_score >= theta:
        passing.append(prefix)
    if passing:
        nodes = min(passing, key=len)
        source = "prefix" if nodes is prefix else "gates"
    else:  # theta out of reach: the best-scoring set seen (smallest among ties)
        options = [(prefix_score, -len(prefix), prefix)] + [(st["score"], -st["size"], sn) for st, sn in zip(trace, stage_nodes)]
        _, _, nodes = max(options, key=lambda o: (o[0], o[1]))
        source = "best_unreached"
    nodes = np.asarray(nodes, dtype=np.int64)
    logit = np.mean([g.log_alpha.detach().float().cpu().numpy() for g in tr.gates], axis=0)
    pos_in_cand = {int(v): i for i, v in enumerate(cand)}
    importance = {str(int(v)): float(logit[pos_in_cand[int(v)]]) if int(v) in pos_in_cand else float("nan") for v in nodes}
    info = {"pruner": "gates", "candidates": n_c, "prefix_nodes": int(len(prefix)), "prefix_score": prefix_score,
            "sizes": sizes, "trace": trace, "source": source, "bootstrap": len(tr.gates), "steps_per_stage": steps,
            "train_batches": len(batches), "train_examples": int(sum(b.n_examples for b in batches)), "chunks": tr.parts,
            "out_of_time": out_of_time, "seconds": time.time() - t0, "final_train_kl": kl, "importance": importance}
    if keep_stages:  # the circuit of every schedule size (not JSON: callers pop it)
        info["stage_nodes"] = stage_nodes
    log.info("gates %s/%s: %d candidates -> %d nodes (%s), validation score %s, %d stages, %.0fs", graph.model, graph.task,
             n_c, len(nodes), source, f"{float(crit(evaluate(nodes))):.3f}", len(trace), info["seconds"])
    return nodes, info
