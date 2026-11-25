"""Causal validation protocol (paper Section III-F).

Necessity (Eq. 9):  Delta_i = E_x[ L(M(x; C \\ {f_i})) - L(M(x; C)) ];  features with
Delta_i < epsilon are pruned.

Sufficiency (Eq. 10):  phi(C) = Acc(M_C) / Acc(M_full);  phi > 0.9 counts as sufficient.

To limit the validation circularity the paper warns about (Section VI-C), discovery and
pruning use the ``discover`` / ``val`` splits and every reported number comes from a
``test`` split that the search never sees.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .utils import ratio_bootstrap_ci


class Criterion:
    """Fidelity score a circuit must reach (Eq. 2: minimise |C| subject to score(C) >= theta).

    * ``ratio``    - Eq. 10 as written: Acc(M_C) / Acc(M_full).
    * ``normalized`` - share of the loss gap between the empty circuit and the full model that
      the circuit recovers: (L(empty) - L(C)) / (L(empty) - L(full)).
    * ``combined`` (default) - the smaller of the two.  The accuracy ratio alone is satisfied by
      an *empty* circuit whenever the model is close to chance (the ratio of two near-chance
      accuracies is ~1), so the search also has to recover the loss gap.
    """

    def __init__(self, kind: str, full: dict, empty: dict, chance: float = 0.0) -> None:
        assert kind in ("ratio", "ratio_cc", "normalized", "combined")
        self.kind, self.full, self.empty, self.chance = kind, full, empty, float(chance)

    def ratio(self, res: dict) -> float:
        return res["acc"] / self.full["acc"] if self.full["acc"] > 0 else 0.0

    def ratio_cc(self, res: dict) -> float:
        """Eq. 10 on accuracy above chance.  Identical to Eq. 10 when chance is ~0 (the algorithmic tasks);
        on 2- and 4-way tasks it stops near-empty circuits from passing on chance-level accuracy."""
        gap = self.full["acc"] - self.chance
        return (res["acc"] - self.chance) / gap if gap > 1e-9 else 0.0

    def normalized(self, res: dict) -> float:
        gap = self.empty["loss"] - self.full["loss"]
        return (self.empty["loss"] - res["loss"]) / gap if gap > 1e-9 else 0.0

    def __call__(self, res: dict) -> float:
        if self.kind == "ratio":
            return self.ratio(res)
        if self.kind == "ratio_cc":
            return self.ratio_cc(res)
        if self.kind == "normalized":
            return self.normalized(res)
        return min(self.ratio(res), self.normalized(res))


def necessity_prune(nodes: np.ndarray, evaluate: Callable[[np.ndarray], dict], score: Callable[[dict], float],
                    epsilon: float, theta: float, rounds: int = 2, max_tests: int | None = None,
                    max_minutes: float | None = None) -> tuple[np.ndarray, dict]:
    """Remove features whose individual ablation does not raise the task loss by epsilon (Eq. 9),
    as long as the circuit keeps its fidelity score.

    ``nodes`` must be in ranking order (most likely circuit member first).  Eq. 9 costs one model
    run per feature, so with ``max_tests`` only the last ``max_tests`` features are tested, and with
    ``max_minutes`` testing stops once the time budget is spent (the circuit found so far, which
    still meets the floor, is kept).  A very large ``epsilon`` makes every feature a removal
    candidate, so the sufficiency floor alone decides: the greedy form of Eq. 2."""
    import time

    t0 = time.time()

    def out_of_time() -> bool:
        return max_minutes is not None and (time.time() - t0) / 60 > float(max_minutes)

    nodes = np.asarray(nodes, dtype=np.int64)
    n_evals, removed_total, deltas_last, rounds_done = 0, 0, {}, 0
    for _ in range(max(1, rounds)):
        if len(nodes) <= 1 or out_of_time():
            break
        rounds_done += 1
        base = evaluate(nodes)
        n_evals += 1
        base_score = score(base)
        floor = theta if base_score >= theta else base_score - 0.02
        deltas = np.full(len(nodes), np.inf)
        start = 0 if not max_tests else max(0, len(nodes) - int(max_tests))
        for i in range(start, len(nodes)):
            if out_of_time():
                break
            deltas[i] = evaluate(np.delete(nodes, i))["loss"] - base["loss"]  # Eq. 9
            n_evals += 1
        deltas_last = {int(v): float(d) for v, d in zip(nodes, deltas) if np.isfinite(d)}
        cand = np.argsort(deltas, kind="stable")
        cand = cand[deltas[cand] < epsilon]
        if len(cand) == 0:
            break
        # drop as many unnecessary features as possible without losing fidelity
        lo, hi = 0, len(cand)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            trial = np.delete(nodes, cand[:mid])
            n_evals += 1
            if len(trial) > 0 and score(evaluate(trial)) >= floor:
                lo = mid
            else:
                hi = mid - 1
        if lo == 0:
            break
        nodes = np.delete(nodes, cand[:lo])
        removed_total += lo
    return nodes, {"evaluations": n_evals, "removed": removed_total, "deltas": deltas_last, "rounds": rounds_done,
                   "out_of_time": out_of_time()}


def sufficiency_report(fm, stats, graph, nodes: np.ndarray, batches, full: dict, vcfg, seed: int = 0) -> dict:
    """All faithfulness numbers of Section IV-C for circuit ``nodes`` on held-out ``batches``.

    ``full`` is the result of ``fm.reference(batches)`` (full-model run).
    """
    from .replacement import nodes_to_dict

    def run(node_ids, mode="restrict", error=None):
        iv = fm.intervention(stats, nodes_to_dict(graph.node_layer, graph.node_feat, node_ids), mode=mode,
                             error=error or vcfg.error_mode, ablation=vcfg.ablation)
        return fm.evaluate(batches, iv, ref=full["dist"])

    circ = run(nodes)
    empty = run(np.zeros(0, dtype=np.int64))
    strict = circ if vcfg.error_mode == "mean" else run(nodes, error="mean")
    lenient = circ if vcfg.error_mode == "clean" else run(nodes, error="clean")
    lenient_empty = empty if vcfg.error_mode == "clean" else run(np.zeros(0, dtype=np.int64), error="clean")
    knock = run(nodes, mode="knockout")
    acc_full, loss_full = full["acc"], full["loss"]
    phi = circ["acc"] / acc_full if acc_full > 0 else float("nan")
    lo, hi = ratio_bootstrap_ci(circ["correct"], full["correct"], int(vcfg.bootstrap), seed)
    gap_acc = acc_full - empty["acc"]
    gap_loss = empty["loss"] - loss_full
    return {
        "acc_full": acc_full, "acc_circuit": circ["acc"], "loss_full": loss_full, "loss_circuit": circ["loss"],
        "preservation": phi,  # Eq. 10
        "preservation_ci95": [lo, hi],
        "sufficient": bool(phi > 0.9),
        "error_mode": vcfg.error_mode,
        # the same circuit under both treatments of the transcoder residual
        "preservation_strict": strict["acc"] / acc_full if acc_full > 0 else float("nan"),  # residual mean-ablated
        "preservation_lenient": lenient["acc"] / acc_full if acc_full > 0 else float("nan"),  # residual kept
        # a circuit with no features at all: how much "preservation" comes for free
        "preservation_empty": empty["acc"] / acc_full if acc_full > 0 else float("nan"),
        "preservation_empty_lenient": lenient_empty["acc"] / acc_full if acc_full > 0 else float("nan"),
        "faithfulness_acc": (circ["acc"] - empty["acc"]) / gap_acc if abs(gap_acc) > 1e-9 else float("nan"),
        "faithfulness_loss": (empty["loss"] - circ["loss"]) / gap_loss if abs(gap_loss) > 1e-9 else float("nan"),
        "intervention_effect": acc_full - knock["acc"],  # accuracy change when the circuit is ablated
        "knockout_loss_increase": knock["loss"] - loss_full,
        "reconstruction_error_kl": circ["kl"],  # KL(full || circuit) of the output distribution
        "n_test": int(full["n"]),
    }
