"""Experiments aimed at the paper's claims that the main replication did not reproduce.

Every experiment keeps the paper's definitions (Eq. 2, 5, 9, 10, 11) and lifts a limit the main run
imposed for compute reasons, or adds a measurement the paper describes without defining it.  All
numbers are measured on held-out examples the searches never saw, and every verdict is computed by
a rule fixed in ``claims_report`` before the results exist.  Results go to ``runs/<run>/claims/``;
the main replication is never modified.

    c10  Theorem 1 on the real attribution graphs (operation counts, search-only time)        rows 1, 2
    c1   circuits under the paper's criterion (Eq. 10, theta = 0.9), minimised by Eq. 9      rows 3-6, 8, 9
    c3   HAGD vs attribution patching / probing / random at equal node budgets; AP as a fast
         approximation without causal validation (the paper's framing)                       row 11
    c5   ACDC with larger candidate pools; memory and time of ACDC at the full pool            rows 13, 14
    c6   exhaustive search with a validation split it cannot overfit                          row 15
    c9   parity-only adapters for GPT-2 (the main run's joint adapter never learned parity)   row 9
    c11  task adapters for GPT-2 Large on WinoGrande / HellaSwag (it is at chance otherwise)  row 7
    c12  mod-arith adapter trained on 40% of the pairs (generalisation, not memorisation),
         then the Fourier analysis of its circuit                                            row 18
    c4   GNN retrained leave-one-model-out on the validated c1 circuits; Table V with
         paired confidence intervals                                                         rows 11, 12
    c7   Eq. 11 on the c1 circuits (+ two labelled variants)                                   row 10
    c8   transcoders with 4x the tokens for the models with the most unexplained variance     row 16
"""

from __future__ import annotations

import hashlib
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .adapt import attach_lora, finetune_adapter
from .attribution import AttributionGraph, build_graph
from .baselines.acdc import _EdgeState, _ReplicaModel, run_acdc
from .baselines.exhaustive import run_exhaustive
from .baselines.sparse_probing import l1_logistic, sequence_labels
from .config import MODEL_REGISTRY, Cfg, deep_merge, for_model
from .data.tasks import get_task, task_batches
from .extract import TaskData, extract_circuit, make_evaluator
from .hub import content_id
from .masks import mask_prune
from .fourier import fourier_analysis
from .gnn import CircuitGNN, heuristic_scores, leaf_auc, make_sample, train_gnn
from .hierarchy import build_hierarchy
from .pipeline import ModelContext, Pipeline
from .replacement import FeatureModel, FeatureStats, nodes_to_dict
from .s2s import code_consistency, correspondence, s2s_finetune
from .search import FlatRanking, Traversal
from .train_transcoder import train_transcoders
from .transcoder import CrossLayerTranscoder
from .transfer import transfer_coefficient
from .utils import free_memory, is_oom, load_json, log, peak_memory_gb, reset_peak_memory, save_json

AT_CHANCE = 0.1  # same rule as the pipeline: accuracy below chance + 10% of the remaining range
EXPERIMENTS = ("c10", "c1", "c3", "c14", "c15", "c16", "c5", "c6", "c9", "c11", "c12", "c13", "c4", "c7", "c8")
TASK_ORDER = ["mod_arith", "factual_qa", "winogrande", "hellaswag", "sorting", "parity"]
# Results that depend on a model's stored task adapter: experiment -> position of the model key in the stage path.
# (c9 / c11 / c12 train their own adapter from a fresh LoRA; c4/gnn, c7 and c10 use no model's adapter directly.)
STAMPED = {"c1": 2, "c3": 3, "c5": 2, "c6": 2, "c8": 2, "c13": 2, "c14": 2, "c15": 2, "c16": 2}
# Model-level prerequisites the claims run takes from the main replication unchanged (never retrained).
PINNED_STAGES = ("adapter", "transcoder", "transcoder_nocross")


def stamp_model(rel: str, ablation_model: str | None = None) -> str | None:
    """The model whose stored task adapter the claims result at ``rel`` was computed with (None: no such model)."""
    parts = rel.strip("/").split("/")
    if len(parts) < 3 or not parts[0].startswith("claims"):
        return None
    if parts[1] == "c4" and parts[2] == "ablations":
        return ablation_model
    i = STAMPED.get(parts[1])
    return parts[i] if i is not None and len(parts) > i else None


def c15_name(ablation: str, tau) -> str:
    """Stage name of one canonical-ACDC run ("resample" keeps the v2 names)."""
    return f"tau{tau}" if ablation == "resample" else f"{ablation}_tau{tau}"


def file_stamp(path: Path | None) -> str | None:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] if path is not None and Path(path).exists() else None


def above_chance(acc, chance) -> bool:
    return acc is not None and acc >= (chance or 0.0) + AT_CHANCE * (1 - (chance or 0.0))


def record_above_chance(rec) -> bool:
    if not rec or rec.get("status") == "at_chance":
        return False
    return above_chance(rec.get("metrics", {}).get("acc_full"), rec.get("chance", 0.0))


def reset_lora(adapter) -> None:
    """Fresh LoRA weights (A random, B = 0), so a new adapter does not start from the main run's."""
    with torch.no_grad():
        for m in adapter.modules.values():
            torch.nn.init.kaiming_uniform_(m.A, a=math.sqrt(5))
            m.B.zero_()


def subcircuit(rec: dict, keep_vertices) -> dict:
    """A circuit record restricted to ``keep_vertices`` (edges re-indexed)."""
    keep = set(int(v) for v in keep_vertices)
    idx = [i for i, n in enumerate(rec["nodes"]) if int(n["vertex"]) in keep]
    remap = {old: new for new, old in enumerate(idx)}
    edges = [[remap[int(a)], remap[int(b)], w] for a, b, w in rec.get("edges", []) if int(a) in remap and int(b) in remap]
    return {"nodes": [rec["nodes"][i] for i in idx], "edges": edges}


def supernode_circuit(rec: dict, graph: AttributionGraph, hier, level: int = 1) -> tuple[dict, np.ndarray]:
    """The circuit seen at a coarser level of its own hierarchy (variant of Eq. 11, labelled as such).

    Supernodes are the level-``level`` clusters containing circuit features; a supernode's activation
    is the sum of its circuit members' activations; supernode edges are circuit edges between
    different supernodes.
    """
    verts = np.array([int(n["vertex"]) for n in rec["nodes"]], dtype=np.int64)
    parent = verts.copy()
    for r in range(level):
        parent = hier.parent[r][parent]
    sup = np.unique(parent)
    col = {int(s): j for j, s in enumerate(sup)}
    anchors = np.zeros((graph.anchors.shape[0], len(sup)), dtype=np.float64)
    for v, s in zip(verts, parent):
        anchors[:, col[int(s)]] += graph.anchors[:, v]
    edges = set()
    for a, b, _ in rec.get("edges", []):
        sa, sb = col[int(parent[int(a)])], col[int(parent[int(b)])]
        if sa != sb:
            edges.add((sa, sb))
    pseudo = {"nodes": [{"vertex": j} for j in range(len(sup))], "edges": [[a, b, 1.0] for a, b in sorted(edges)]}
    return pseudo, anchors


def key_frequency_stats(fourier: dict) -> dict:
    """How concentrated the dominant Fourier frequencies of the circuit features are."""
    feats = [f for f in fourier.get("features", []) if f.get("fourier_structured")]
    if not feats:
        return {"structured": 0}
    freqs = np.array([f["top_frequency"] for f in feats])
    values, counts = np.unique(freqs, return_counts=True)
    order = np.argsort(-counts)
    top5 = values[order[:5]]
    return {"structured": len(feats), "top_frequencies": {int(v): int(c) for v, c in zip(values[order[:10]], counts[order[:10]])},
            "top5_share": float(np.isin(freqs, top5).mean()), "share_frequency_1": float((freqs == 1).mean()),
            "share_frequency_ge_2": float((freqs >= 2).mean())}


class Claims:
    def __init__(self, cfg, experiments: list[str] | None = None) -> None:
        self.pipe = Pipeline(cfg, log_name=f"{cfg.claims.get('root') or 'claims'}.log")
        self.cfg, self.stages, self.run_dir = cfg, self.pipe.stages, self.pipe.run_dir
        self.experiments = list(experiments or cfg.claims.experiments)
        unknown = set(self.experiments) - set(EXPERIMENTS)
        if unknown:
            raise ValueError(f"unknown experiments {sorted(unknown)}; known: {EXPERIMENTS}")
        self.seed = int(cfg.seed)
        self._samples = None
        self.root = str(cfg.claims.get("root") or "claims")  # "claims" (v1) or the v2 root
        self._target: dict[str, str | None] = {}  # model -> stamp of the adapter at claims.adapter_revision
        self._pinned: set[str] = set()
        self._stale: set[str] = set()

    # ================================================================ helpers
    def c(self, key: str | None = None):
        return (for_model(self.cfg, key) if key else self.cfg).claims

    def tasks(self, key: str) -> list[str]:
        own = self.pipe._model_tasks(key)
        return [t for t in TASK_ORDER if t in own] + [t for t in own if t not in TASK_ORDER]

    def orig(self, key: str, task: str, name: str = "hierarchical") -> dict | None:
        rel = f"{key}/circuits/{task}/{name}"
        return load_json(self.run_dir / rel / "circuit.json") if self.stages.done(rel) else None

    # ---------------------------------------------------------------- task adapters
    def adapter_stamp(self, key: str) -> str | None:
        """Stamp of the adapter results for ``key`` must have been made with (None: no requirement)."""
        rev = self.c().get("adapter_revision")
        if rev:
            if self._target.get(key) is None:
                self._target[key] = file_stamp(self.pipe.hub.fetch_revision(f"{key}/adapter/adapter.json", str(rev)))
            if self._target[key] is not None:
                return self._target[key]
        return self.local_stamp(key)

    def local_stamp(self, key: str) -> str | None:
        """Stamp of the adapter in the local run directory: the one a model opened now actually uses."""
        return file_stamp(self.run_dir / key / "adapter" / "adapter.json")

    def ensure_adapter(self, key: str) -> None:
        """Make ``key``'s task adapter and transcoders exactly the files at ``claims.adapter_revision``.

        Compared by content (the Hub's content ids), not by name: a missing, partial or replaced local file is
        fetched from the revision, and a Hub copy replaced since then is put back.  (The first claims sessions
        retrained adapters whose weights file was missing locally and replaced them on the Hub.)
        """
        rev = self.c().get("adapter_revision")
        if not rev or key in self._pinned:
            return
        hub = self.pipe.hub
        for stage in PINNED_STAGES:
            rel = f"{key}/{stage}"
            want = hub.tree(rel, str(rev))
            if not want:
                if stage == "adapter":
                    log.warning("%s: no adapter at Hub revision %s; using the stored one", key, str(rev)[:12])
                continue
            fetched = []
            for f, cid in sorted(want.items()):
                dst = self.run_dir / f
                if content_id(dst, cid) == cid:
                    continue
                got = hub.fetch_revision(f, str(rev))
                if got is None:
                    raise RuntimeError(f"{key}: could not fetch {f} at Hub revision {rev}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(got), dst)
                if content_id(dst, cid) != cid:
                    raise RuntimeError(f"{key}: {f} fetched at Hub revision {rev} does not match its content id")
                fetched.append(f)
            now = hub.tree(rel, "main")
            replaced = [f for f, cid in sorted(want.items()) if now.get(f) != cid]
            for f in replaced:
                hub.push(f, f"{hub.prefix}: {f} restored to the main run's version")
            if fetched or replaced:
                log.info("%s: %s pinned to the main run's version (Hub revision %s): %d file(s) fetched, %d put back on "
                         "the Hub", key, stage, str(rev)[:12], len(fetched), len(replaced))
        self._pinned.add(key)

    def done(self, rel: str) -> bool:
        if not self.stages.done(rel):
            return False
        parts = rel.split("/")
        if len(parts) == 5 and parts[1] == "c3" and self.stages.result(rel).get("status") == "no_c1_circuit":
            # an older run recorded "no circuit" when the c1 stage had merely failed: redo it once c1 exists
            c1 = self.load(f"{parts[0]}/c1/{parts[3]}/{parts[4]}")
            if c1 and c1.get("status") == "ok":
                return False
        key = stamp_model(rel, self.c().ablation_model)
        want = self.adapter_stamp(key) if key else None
        if want is None:
            return True
        got = self.stages.result(rel).get("adapter_stamp")
        if got != want:
            if rel not in self._stale:
                self._stale.add(rel)
                log.info("claims %s is out of date (made with another task adapter of %s): left out and redone", rel, key)
            return False
        return True

    def load(self, rel: str) -> dict | None:
        p = self.run_dir / rel / "result.json"
        return load_json(p) if self.done(rel) and p.exists() else None

    def save(self, rel: str, record: dict, meta: dict | None = None, checkpoints: bool = False) -> None:
        meta = dict(meta or {})
        key = stamp_model(rel, self.c().ablation_model)
        if key:
            meta["adapter_stamp"] = self.local_stamp(key)
        save_json(self.stages.dir(rel) / "result.json", record)
        self.stages.finish(rel, meta, checkpoints)

    def guard(self, rel: str, fn):
        return self.pipe._guard(rel, fn)

    def circuit_cfg(self, key: str, prune_minutes: float | None = None, task: str | None = None) -> Cfg:
        m = for_model(self.cfg, key)
        c = m.claims
        if prune_minutes is None and task is not None:
            prune_minutes = (c.get("prune_minutes_by_task") or {}).get(task)
        return Cfg.wrap(deep_merge(m.to_dict(), {
            "search": {"criterion": c.criterion},
            "validation": {"epsilon": float(c.epsilon), "rounds": int(c.prune_rounds), "max_tests": None,
                           "max_minutes": float(prune_minutes if prune_minutes is not None else c.prune_minutes),
                           "prune_unreached": False, "pruner": self.pruner(key)}}))

    def pruner(self, key: str | None = None) -> str:
        """"necessity" (v1, Eq. 9) or "gates" (v2): claims.pruner, else validation.pruner."""
        m = for_model(self.cfg, key) if key else self.cfg
        return str(m.claims.get("pruner") or m.validation.get("pruner", "necessity"))

    def data(self, ctx: ModelContext, task: str, n_val: int | None = None, n_test: int | None = None,
             tag: str = "claims") -> TaskData:
        """Task data with the claims' larger validation / test splits (discover = the graph's own split)."""
        cache = ctx.__dict__.setdefault("claims_data", {})
        c = self.c(ctx.key)
        n_val, n_test = int(n_val or c.n_val), int(n_test or c.n_test)
        k = (task, n_val, n_test, tag)
        if k not in cache:
            d, t = ctx.cfg.data, ctx.tasks[task]
            mk = lambda split, n, bs=int(d.batch_size): task_batches(ctx.lm, t, split, int(n), bs, int(d.max_len),  # noqa: E731
                                                                   int(ctx.cfg.seed))
            cache[k] = TaskData(t, ctx.task_data(task).discover, mk("val", n_val), mk("test", n_test))
            if self.pruner(ctx.key) == "gates":  # v2: gates train on their own split (never selected on or reported)
                mc = ctx.cfg.masks
                cache[k].train = mk("train", int(mc.train_examples), min(int(d.batch_size), int(mc.batch_size)))
        return cache[k]

    def open(self, key: str) -> ModelContext | None:
        try:
            self.ensure_adapter(key)
        except Exception as err:  # noqa: BLE001
            log.error("claims %s: %s", key, err)
            return None
        # never retrain: every claims result must use the adapter the main run's graphs were built with
        return self.pipe._open(key, self.tasks(key), retrain_stale_adapter=False)

    def gnn(self, key: str, retrained: bool = False) -> CircuitGNN | None:
        if retrained:
            d = self.run_dir / self.root / "c4" / "gnn" / key
            if self.done(f"{self.root}/c4/gnn/{key}") and (d / "gnn.safetensors").exists():
                g = CircuitGNN.load(d)
                if g.meta.get("trained"):
                    g.name = f"claims-loo-{key}"
                    return g
        return self.pipe.gnn_for(key)

    @staticmethod
    def test_correct(fm: FeatureModel, stats: FeatureStats, graph: AttributionGraph, vertices, data: TaskData, vcfg) -> list[int]:
        iv = fm.intervention(stats, nodes_to_dict(graph.node_layer, graph.node_feat, np.asarray(vertices, dtype=np.int64)),
                             mode="restrict", error=vcfg.error_mode, ablation=vcfg.ablation)
        return fm.evaluate(data.test, iv)["correct"].astype(int).tolist()

    # ================================================================ c10: Theorem 1 on real graphs
    def c10(self) -> None:
        rel = f"{self.root}/c10"
        if self.done(rel):
            return

        def body():
            rows = []
            b = int(self.cfg.hierarchy.branching)
            for key in self.cfg.models:
                for task in self.tasks(key):
                    grel = f"{key}/graphs/{task}"
                    if not self.stages.done(grel):
                        continue
                    g = AttributionGraph.load(self.run_dir / grel)
                    if g.n < 16:
                        continue
                    t0 = time.perf_counter()
                    hier = build_hierarchy(g.n, g.edge_src, g.edge_dst, g.edge_w, b, int(self.cfg.hierarchy.embed_dim),
                                           int(self.cfg.hierarchy.max_cluster_factor), self.seed, g.node_layer)
                    scores = heuristic_scores(make_sample(g, hier))
                    t_build = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    trav = Traversal(hier, scores, float(self.cfg.search.gamma))
                    trav.take(g.n)  # worst case: every feature ranked
                    t_trav = time.perf_counter() - t1
                    t2 = time.perf_counter()
                    flat = FlatRanking(scores[0])
                    flat.take(g.n)
                    t_flat = time.perf_counter() - t2
                    counts = np.bincount(g.node_layer, minlength=len(g.layers))
                    edge_checks = int(sum(int(counts[i]) * int(counts[i + 1]) for i in range(len(counts) - 1)))
                    lg = math.log2(max(g.n, 2))
                    rows.append({"model": key, "task": task, "n": g.n, "depth": hier.depth, "log_b_n": math.log(g.n, b),
                                 **{k: int(v) for k, v in trav.ops.items()}, "edge_checks": edge_checks,
                                 "hierarchical_ops": trav.ops["decisions"] + trav.ops["pq_ops"] * lg + edge_checks * lg,
                                 "bound_n2_log_n": g.n * g.n * lg, "seconds_build": t_build, "seconds_traversal": t_trav,
                                 "seconds_flat": t_flat})
            if len(rows) < 2:
                raise RuntimeError("not enough attribution graphs for the Theorem 1 measurement")
            n = np.log([r["n"] for r in rows])
            fit = lambda k: float(np.polyfit(n, np.log([max(r[k], 1.0) for r in rows]), 1)[0])  # noqa: E731
            res = {"rows": rows, "exponent_hierarchical": fit("hierarchical_ops"), "exponent_decisions": fit("decisions"),
                   "exponent_pq_ops": fit("pq_ops"),
                   "max_ratio_to_bound": float(max(r["hierarchical_ops"] / r["bound_n2_log_n"] for r in rows)),
                   "depth_over_log_b_n": float(np.mean([r["depth"] / max(r["log_b_n"], 1e-9) for r in rows])),
                   "search_seconds_hier": float(sum(r["seconds_build"] + r["seconds_traversal"] for r in rows)),
                   "search_seconds_flat": float(sum(r["seconds_flat"] for r in rows))}
            log.info("c10: %d real graphs, exponent %.2f, decisions %.2f", len(rows), res["exponent_hierarchical"],
                     res["exponent_decisions"])
            self.save(rel, res, {k: v for k, v in res.items() if k != "rows"})

        self.guard(rel, body)

    # ================================================================ c1: paper-criterion circuits
    def c1(self, ctx: ModelContext, task: str) -> None:
        rel = f"{self.root}/c1/{ctx.key}/{task}"
        if self.done(rel):
            return
        orig = self.orig(ctx.key, task)
        if not record_above_chance(orig):
            status = "no_original" if orig is None else "at_chance"
            self.save(rel, {"model": ctx.key, "task": task, "status": status}, {"status": status})
            return

        def body():
            graph, stats = self.pipe.graph(ctx, task)
            data = self.data(ctx, task)
            res = extract_circuit(ctx.fm(task), graph, stats, data, self.gnn(ctx.key), self.circuit_cfg(ctx.key, task=task),
                                  "full", self.seed)
            res.update({"experiment": "c1", "status": "ok", "orig_nodes": len(orig.get("nodes", [])),
                        "orig_preservation": orig.get("metrics", {}).get("preservation")})
            m = res["metrics"]
            log.info("c1 %s/%s: %d nodes (main run %d), test phi %.3f, val %.3f", ctx.key, task, m["nodes"], res["orig_nodes"],
                     m["preservation"], res.get("val_score", float("nan")))
            self.save(rel, res, {"status": "ok", "nodes": m["nodes"], "preservation": m["preservation"]})

        self.guard(rel, body)

    # ================================================================ c3: equal-budget comparison
    def c3(self, ctx: ModelContext, task: str, gnn: CircuitGNN | None, tag: str) -> None:
        rel = f"{self.root}/c3/{tag}/{ctx.key}/{task}"
        if task not in ctx.tasks:
            return
        if self.done(rel):
            return
        c1 = self.load(f"{self.root}/c1/{ctx.key}/{task}")
        if c1 is None:
            return  # c1 not finished (e.g. it failed this session): nothing to compare yet, retried next session
        if c1.get("status") != "ok":
            self.save(rel, {"status": "no_c1_circuit", "c1_status": c1.get("status")}, {"status": "no_c1_circuit"})
            return

        def body():
            c = self.c(ctx.key)
            graph, stats = self.pipe.graph(ctx, task)
            data = self.data(ctx, task)
            fm = ctx.fm(task)
            data.ensure_refs(fm)
            hc = ctx.cfg.hierarchy
            hier = build_hierarchy(graph.n, graph.edge_src, graph.edge_dst, graph.edge_w, int(hc.branching), int(hc.embed_dim),
                                   int(hc.max_cluster_factor), self.seed, graph.node_layer)
            sample = make_sample(graph, hier)
            scores = gnn.score(sample) if gnn is not None else heuristic_scores(sample)
            n = graph.n
            ie = np.abs(graph.node_ie)
            y = sequence_labels(data.discover)
            imp = np.zeros(n)
            if len(np.unique(y)) > 1 and graph.anchors.shape[0] == len(y):
                p = ctx.cfg.baselines.sparse_probing
                imp = np.abs(l1_logistic(graph.anchors, y, float(p.C), int(p.max_iter), self.seed)).sum(0)
            rankings = {
                "hagd": np.asarray(Traversal(hier, scores, float(ctx.cfg.search.gamma)).take(n), dtype=np.int64),
                "attribution_patching": np.argsort(-ie, kind="stable"),
                "grad_x_activation": np.argsort(-graph.node_attr_abs, kind="stable"),
                "sparse_probing": np.argsort(-(imp + 1e-9 * ie), kind="stable"),
                "random": np.random.default_rng(self.seed).permutation(n),
            }
            k_c1 = len(c1["nodes"])
            k_prefix = int(c1.get("prefix_nodes") or k_c1 + int(c1.get("pruned", 0)))
            budgets = sorted({int(b) for b in c.budgets if b <= n} | {k_prefix, k_c1})
            evaluate = make_evaluator(fm, stats, graph, data.test, ctx.cfg.validation)
            acc_full = data.full_test["acc"]
            phi = lambda nodes: evaluate(nodes)["acc"] / acc_full if acc_full > 0 else 0.0  # noqa: E731
            curves = {name: {str(k): phi(order[:k]) for k in budgets} for name, order in rankings.items()}
            cum = np.cumsum(ie[rankings["attribution_patching"]]) / max(ie.sum(), 1e-12)
            k_ap = int(min(n, np.searchsorted(cum, float(c.ap_mass)) + 1))
            res = {"status": "ok", "model": ctx.key, "task": task, "gnn": getattr(gnn, "name", None), "budgets": budgets,
                   "curves": curves, "k_c1": k_c1, "k_prefix": k_prefix, "n_vertices": n,
                   "phi_c1": c1["metrics"]["preservation"], "k_ap_approx": k_ap,
                   "phi_ap_approx": phi(rankings["attribution_patching"][:k_ap]),
                   "phi_hagd_at_prefix": curves["hagd"][str(k_prefix)],
                   "phi_ap_at_prefix": curves["attribution_patching"][str(k_prefix)],
                   "auc": {name: float(np.mean(list(cv.values()))) for name, cv in curves.items()}}
            log.info("c3 %s %s/%s: at %d nodes HAGD %.3f vs AP %.3f; AP-approx (%d nodes) %.3f vs HAGD circuit %.3f", tag,
                     ctx.key, task, k_prefix, res["phi_hagd_at_prefix"], res["phi_ap_at_prefix"], k_ap, res["phi_ap_approx"],
                     res["phi_c1"])
            self.save(rel, res, {"status": "ok", "phi_hagd_at_prefix": res["phi_hagd_at_prefix"],
                                 "phi_ap_at_prefix": res["phi_ap_at_prefix"]})

        self.guard(rel, body)

    # ================================================================ c14: random-circuit controls, size-matched baselines, leakage
    def c14(self, ctx: ModelContext, task: str) -> None:
        """Controls for one c1 circuit, all on the test split.

        * random circuits of the same size (uniform over the graph, and with the circuit's per-layer counts):
          how far above chance level of "any k features" the circuit is;
        * attribution patching and gradient x activation at exactly the circuit's size;
        * leakage: the circuit, the empty circuit and the main run's circuit with interventions at the answer
          positions (the protocol) or at every position, and with the unreconstructed residual kept (clean) or
          mean-ablated (strict).  Earlier positions are context the protocol leaves intact; if a score only holds
          while they are intact, information reaches the answer around the circuit (through attention, and through
          the blocks between instrumented layers).
        """
        rel = f"{self.root}/c14/{ctx.key}/{task}"
        if self.done(rel) or task not in ctx.tasks:
            return
        c1 = self.load(f"{self.root}/c1/{ctx.key}/{task}")
        if c1 is None:
            return  # c1 not finished yet
        if c1.get("status") != "ok":
            self.save(rel, {"status": "no_c1_circuit", "c1_status": c1.get("status")}, {"status": "no_c1_circuit"})
            return

        def body():
            c = self.c(ctx.key)
            graph, stats = self.pipe.graph(ctx, task)
            data = self.data(ctx, task)
            fm = ctx.fm(task)
            data.ensure_refs(fm)
            full, chance = float(data.full_test["acc"]), float(data.task.chance)
            vcfg = ctx.cfg.validation
            fms = {"answer": FeatureModel(ctx.lm, fm.tc, adapter_on=fm.adapter_on, positions="answer"),
                   "all": FeatureModel(ctx.lm, fm.tc, adapter_on=fm.adapter_on, positions="all")}

            def score(vertices, positions="answer", error="clean") -> dict:
                v = np.asarray(vertices, dtype=np.int64)
                iv = fms[positions].intervention(stats, nodes_to_dict(graph.node_layer, graph.node_feat, v), mode="restrict",
                                                 error=error, ablation=vcfg.ablation)
                acc = float(fms[positions].evaluate(data.test, iv)["acc"])
                return {"acc": acc, "phi": acc / full if full > 0 else 0.0,
                        "phi_cc": (acc - chance) / (full - chance) if full - chance > 1e-9 else 0.0}

            nodes = np.array([int(n["vertex"]) for n in c1["nodes"]], dtype=np.int64)
            k = len(nodes)
            orig = self.orig(ctx.key, task)
            orig_nodes = np.array([int(n["vertex"]) for n in orig["nodes"]], dtype=np.int64) if orig and orig.get("nodes") else None
            leakage = {}
            for pos in ("answer", "all"):
                for err in ("clean", "mean"):
                    row = {"circuit": score(nodes, pos, err), "empty": score(np.zeros(0, dtype=np.int64), pos, err)}
                    if orig_nodes is not None:
                        row["main_run_circuit"] = score(orig_nodes, pos, err)
                        row["main_run_nodes"] = int(len(orig_nodes))
                    leakage[f"{pos}/{'strict' if err == 'mean' else 'clean'}"] = row
            hagd = leakage["answer/clean"]["circuit"]["phi"]
            rng = np.random.default_rng(self.seed)
            draws = int(c.random_draws)
            counts = np.bincount(graph.node_layer[nodes], minlength=len(graph.layers))
            by_layer = [np.nonzero(graph.node_layer == li)[0] for li in range(len(graph.layers))]
            uniform = [score(rng.choice(graph.n, k, replace=False))["phi"] for _ in range(draws)]
            layered = [score(np.concatenate([rng.choice(by_layer[li], counts[li], replace=False)
                                             for li in range(len(counts)) if counts[li]]))["phi"] for _ in range(draws)]

            def summary(xs: list[float]) -> dict:
                a = np.asarray(xs)
                return {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5)),
                        "max": float(a.max()), "draws": a.tolist(), "hagd_above_all": bool(hagd > a.max()),
                        "hagd_percentile": float((a < hagd).mean())}

            ie = np.abs(graph.node_ie)
            res = {"status": "ok", "model": ctx.key, "task": task, "nodes": k, "chance": chance, "full_acc": full,
                   "hagd_phi": hagd, "random_uniform": summary(uniform), "random_layer_matched": summary(layered),
                   "size_matched": {"attribution_patching": score(np.argsort(-ie, kind="stable")[:k])["phi"],
                                    "grad_x_activation": score(np.argsort(-graph.node_attr_abs, kind="stable")[:k])["phi"]},
                   "leakage": leakage, "layers_instrumented": len(graph.layers)}
            lk = leakage
            log.info("c14 %s/%s: HAGD %.3f | random %.3f [%.3f, %.3f], layer-matched %.3f | AP %.3f, gxa %.3f | strict: answer "
                     "%.3f, all positions %.3f (empty %.3f / %.3f)", ctx.key, task, hagd, res["random_uniform"]["mean"],
                     res["random_uniform"]["lo"], res["random_uniform"]["hi"], res["random_layer_matched"]["mean"],
                     res["size_matched"]["attribution_patching"], res["size_matched"]["grad_x_activation"],
                     lk["answer/strict"]["circuit"]["phi"], lk["all/strict"]["circuit"]["phi"],
                     lk["answer/strict"]["empty"]["phi"], lk["all/strict"]["empty"]["phi"])
            self.save(rel, res, {"status": "ok", "hagd_phi": hagd, "random_mean": res["random_uniform"]["mean"],
                                 "strict_answer": lk["answer/strict"]["circuit"]["phi"],
                                 "strict_all": lk["all/strict"]["circuit"]["phi"]})

        self.guard(rel, body)

    # ================================================================ c16: size-budgeted circuits (claim 4)
    def c16(self, ctx: ModelContext) -> None:
        """The size / preservation frontier of HAGD v2 on modular arithmetic, and the best circuit within the paper's
        size range (<= claims.size_budget nodes), chosen on the validation split and scored on the test split.

        Same graph, ranking, candidates and gate training as c1; the gates are trained down the whole size schedule
        (no stop at theta) so every size has a circuit.
        """
        from .extract import hagd_ranking, make_criterion

        task = "mod_arith"
        rel = f"{self.root}/c16/{ctx.key}/{task}"
        if self.done(rel) or not record_above_chance(self.orig(ctx.key, task)):
            return

        def body():
            c = self.c(ctx.key)
            budget = int(c.size_budget)
            cfg = self.circuit_cfg(ctx.key, task=task)
            graph, stats = self.pipe.graph(ctx, task)
            data = self.data(ctx, task)
            fm = ctx.fm(task)
            data.ensure_refs(fm)
            ranking = hagd_ranking(graph, self.gnn(ctx.key), cfg, self.seed)
            val_eval = make_evaluator(fm, stats, graph, data.val, cfg.validation)
            crit = make_criterion(data, val_eval, cfg)
            from .search import select_size

            prefix, _, _ = select_size(ranking, val_eval, crit, float(cfg.search.theta), int(cfg.search.min_nodes),
                                       int(cfg.search.max_nodes), float(cfg.search.growth), graph.n)
            order = np.asarray(ranking.take(graph.n), dtype=np.int64)
            _, info = mask_prune(fm, graph, stats, order, len(prefix), data.train or data.discover, val_eval, crit, -1e9,
                                 cfg.masks, cfg.validation, self.seed, keep_stages=True)
            stage_nodes = info.pop("stage_nodes")
            test_eval = make_evaluator(fm, stats, graph, data.test, cfg.validation)
            full, chance = float(data.full_test["acc"]), float(data.task.chance)
            phi = lambda acc: acc / full if full > 0 else 0.0  # noqa: E731
            phi_cc = lambda acc: (acc - chance) / (full - chance) if full - chance > 1e-9 else 0.0  # noqa: E731
            frontier = []
            for st, nodes in zip(info["trace"], stage_nodes):
                acc = test_eval(nodes)["acc"]
                frontier.append({"size": st["size"], "val_score": st["score"], "test_phi": phi(acc), "test_phi_cc": phi_cc(acc)})
            within = [(f, n) for f, n in zip(frontier, stage_nodes) if f["size"] <= budget]
            empty_acc = test_eval(np.zeros(0, dtype=np.int64))["acc"]
            res = {"status": "ok", "model": ctx.key, "task": task, "budget": budget, "frontier": frontier,
                   "prefix_nodes": int(len(prefix)), "empty_phi": phi(empty_acc), "empty_phi_cc": phi_cc(empty_acc), "chance": chance}
            if within:  # chosen on the validation split: best score, then the smaller circuit
                best, nodes = max(within, key=lambda fn: (fn[0]["val_score"], -fn[0]["size"]))
                res.update({"chosen": best, "nodes": [int(v) for v in nodes]})
            log.info("c16 %s/%s: within %d nodes -> %s", ctx.key, task, budget,
                     f"{res['chosen']['size']} nodes, test phi {res['chosen']['test_phi']:.3f} (val {res['chosen']['val_score']:.3f})"
                     if within else "no schedule size within the budget")
            self.save(rel, res, {"status": "ok", "size": res.get("chosen", {}).get("size"),
                                 "test_phi": res.get("chosen", {}).get("test_phi")})

        self.guard(rel, body)

    # ================================================================ c15: canonical ACDC (edge-level, heads / MLPs)
    def c15(self, ctx: ModelContext, task: str) -> None:
        """ACDC as published (Conmy et al. 2023) on GPT-2: one stage per threshold tau."""
        from .baselines.acdc_canonical import IOI_HEADS, EdgeGPT2, _Batches, acdc, ioi_abc_pairs, pair_batches, resample_pairs

        c = self.c(ctx.key)
        rels = {(abl, float(tau)): f"{self.root}/c15/{ctx.key}/{task}/{c15_name(abl, tau)}"
                for abl in (c.get("acdc_canonical_ablations") or ["resample"]) for tau in c.acdc_canonical_taus}
        if all(self.done(r) for r in rels.values()):
            return
        t = ctx.tasks[task] if task in ctx.tasks else get_task(task, ctx.cfg.data)
        on = bool(t.uses_adapter and ctx.lm.adapter is not None)
        bs, ml = int(c.acdc_canonical_batch), int(ctx.cfg.data.max_len)
        pairs_of = ioi_abc_pairs if task == "ioi" else resample_pairs
        with ctx.lm.adapter_on(on):
            net = EdgeGPT2(ctx.lm)
            search_pairs = pairs_of(ctx.lm, t.make("discover", int(c.acdc_canonical_n), self.seed), self.seed)
            test_pairs = pairs_of(ctx.lm, t.make("test", int(c.acdc_canonical_n_test), self.seed), self.seed + 1)
            data_by = {}
            for (abl, tau), rel in rels.items():
                if self.done(rel):
                    continue
                if abl not in data_by:
                    test_b = _Batches(net, pair_batches(ctx.lm, test_pairs, t.kind, bs, ml), abl)
                    data_by[abl] = (_Batches(net, pair_batches(ctx.lm, search_pairs, t.kind, bs, ml), abl), test_b,
                                    test_b.full_accuracy(), test_b.accuracy(net, [torch.zeros_like(m) for m in net.full_mask()]))
                search, test, full, empty = data_by[abl]

                def body(tau=tau, rel=rel, abl=abl, search=search, test=test, full=full, empty=empty):
                    mask, info = acdc(net, search, tau, float(c.acdc_canonical_minutes))
                    acc = test.accuracy(net, mask)
                    chance = float(t.chance)
                    info.update({"status": "ok", "model": ctx.key, "task": task, "adapter_on": on, "full_acc": full,
                                 "empty_acc": empty, "test_acc": acc, "phi": acc / full if full > 0 else 0.0,
                                 "phi_cc": (acc - chance) / (full - chance) if full - chance > 1e-9 else 0.0,
                                 "test_kl": test.kl(net, mask), "pairs_search": len(search_pairs), "pairs_test": len(test_pairs),
                                 "ablation": abl, "corruption": ("mean output over the batch" if abl == "mean" else
                                                                 "ABC names" if task == "ioi" else "resampled example of the same length"),
                                 "kept_edges": {f"{net.sender_names()[s]}->{'/'.join(str(x) for x in net.receivers[r] if x is not None)}": 1
                                                for r, m in enumerate(mask) for s in torch.nonzero(m).flatten().tolist()}})
                    if task == "ioi":
                        heads = {n for n in info["nodes"] if n.startswith("a")}
                        info["ioi_heads_found"] = sorted(heads & IOI_HEADS)
                        info["ioi_recall"] = len(heads & IOI_HEADS) / len(IOI_HEADS)
                        info["ioi_precision"] = len(heads & IOI_HEADS) / max(len(heads), 1)
                    log.info("c15 canonical ACDC %s/%s tau %g: %d / %d edges, %d nodes, test phi %.3f (full %.3f, empty %.3f)%s",
                             ctx.key, task, tau, info["edges"], info["edges_total"], info["n_nodes"], info["phi"], full, empty,
                             f", IOI heads {len(info['ioi_heads_found'])}/26" if task == "ioi" else "")
                    self.save(rel, info, {"status": "ok", "phi": info["phi"], "edges": info["edges"], "tau": tau})

                self.guard(rel, body)
            del net
            free_memory()

    # ================================================================ c5: ACDC
    def c5_probe(self, ctx: ModelContext) -> None:
        rel = f"{self.root}/c5/{ctx.key}/probe"
        if self.done(rel) or not record_above_chance(self.orig(ctx.key, "mod_arith")):
            return

        def body():
            graph, stats = self.pipe.graph(ctx, "mod_arith")
            fm = ctx.fm("mod_arith")
            data = ctx.task_data("mod_arith")
            b = data.discover[0]
            refs = fm.evaluate([b], None, keep_dist=True)["dist"]  # one output distribution per batch
            a = ctx.cfg.baselines.acdc
            per_batch = max(1, b.n_examples)
            n_batches = math.ceil(int(a.n_examples) / per_batch)
            rows = []
            for p in self.c(ctx.key).acdc_probe_pools:
                pools_v = []
                for li in range(fm.n_layers):
                    ids = np.nonzero(graph.node_layer == li)[0]
                    pools_v.append(ids[np.argsort(-np.abs(graph.node_ie[ids]), kind="stable")][: int(p)])
                sizes = [len(v) for v in pools_v]
                if min(sizes) == 0:
                    continue
                model = _ReplicaModel(fm, stats, [torch.as_tensor(graph.node_feat[v], dtype=torch.long) for v in pools_v],
                                      ctx.cfg.validation.error_mode)
                state = _EdgeState(sizes)
                free_memory()
                reset_peak_memory()
                row = {"pool_per_layer": int(p), "pool_sizes": sizes,
                       "edges": int(sum(sizes[i] * sizes[i + 1] for i in range(len(sizes) - 1)) + sizes[-1])}
                try:
                    t0 = time.perf_counter()
                    model.kl(state, [b], refs)
                    dt = time.perf_counter() - t0
                    row.update({"status": "ok", "peak_memory_gb": peak_memory_gb(), "seconds_per_edge_test": dt * n_batches,
                                "projected_hours": row["edges"] * dt * n_batches / 3600})
                except RuntimeError as err:
                    if not is_oom(err):
                        raise
                    row.update({"status": "OOM", "error": str(err)[:300]})
                free_memory()
                rows.append(row)
                log.info("c5 probe %s pool %d: %s (%s)", ctx.key, p, row["status"],
                         f"{row.get('peak_memory_gb', 0):.1f} GB, {row.get('projected_hours', 0):.1f} h" if row["status"] == "ok" else "")
            res = {"model": ctx.key, "params": MODEL_REGISTRY[ctx.key].params, "rows": rows,
                   "full_pool_status": rows[-1]["status"] if rows else None}
            self.save(rel, res, {"full_pool_status": res["full_pool_status"]})

        self.guard(rel, body)

    def c5_sweep(self, ctx: ModelContext) -> None:
        if not record_above_chance(self.orig(ctx.key, "mod_arith")):
            return
        c = self.c(ctx.key)
        for p in c.acdc_pools:
            rel = f"{self.root}/c5/{ctx.key}/pool{int(p)}"
            if self.done(rel):
                continue

            def body(p=p, rel=rel):
                graph, stats = self.pipe.graph(ctx, "mod_arith")
                cfg2 = Cfg.wrap(deep_merge(self.circuit_cfg(ctx.key).to_dict(),
                                           {"baselines": {"acdc": {"nodes_per_layer": int(p), "max_minutes": float(c.acdc_minutes)}}}))
                res = run_acdc(ctx.fm("mod_arith"), graph, stats, self.data(ctx, "mod_arith"), cfg2, self.seed)
                res.update({"experiment": "c5", "pool_per_layer": int(p)})
                m = res.get("metrics", {})
                log.info("c5 ACDC %s pool %d: %s nodes, phi %s", ctx.key, p, m.get("nodes"), m.get("preservation"))
                self.save(rel, res, {"nodes": m.get("nodes"), "preservation": m.get("preservation"), "status": res.get("status")})

            self.guard(rel, body)

    # ================================================================ c6: exhaustive search
    def c6(self, ctx: ModelContext) -> None:
        rel = f"{self.root}/c6/{ctx.key}"
        if self.done(rel) or not record_above_chance(self.orig(ctx.key, "mod_arith")):
            return

        def body():
            c = self.c(ctx.key)
            graph, stats = self.pipe.graph(ctx, "mod_arith")
            data = self.data(ctx, "mod_arith", n_val=int(c.exhaustive_n_val), tag="c6")
            cfg2 = Cfg.wrap(deep_merge(self.circuit_cfg(ctx.key).to_dict(), {"baselines": {"exhaustive": {
                "max_minutes": float(c.exhaustive_minutes), "drop_frac": 0.1, "max_enum": 12}}}))
            res = run_exhaustive(ctx.fm("mod_arith"), graph, stats, data, cfg2, self.seed, pool=96)
            res["experiment"] = "c6"
            m = res["metrics"]
            log.info("c6 exhaustive %s: %d nodes, test phi %.3f (val %.3f)", ctx.key, m["nodes"], m["preservation"],
                     res.get("val_score", float("nan")))
            self.save(rel, res, {"nodes": m["nodes"], "preservation": m["preservation"], "status": res.get("status")})

        self.guard(rel, body)

    # ================================================================ c9 / c11 / c12: new task adapters
    def adapter_experiment(self, ctx: ModelContext, exp: str, task: str, adapt_over: dict | None = None,
                           data_over: dict | None = None, fourier: bool = False) -> None:
        """Train a task adapter, then build the attribution graph and the c1-style circuit with it."""
        base = f"{self.root}/{exp}/{ctx.key}/{task}"
        # the task adapter and its graph do not depend on the method version: always the v1 ("claims") stages
        v1 = f"claims/{exp}/{ctx.key}/{task}"
        rels = [f"{v1}/adapter", f"{v1}/graph", f"{base}/circuit"] + ([f"{base}/fourier"] if fourier else [])
        if all(self.done(r) for r in rels) or task not in ctx.tasks:
            return
        lm, c = ctx.lm, self.c(ctx.key)
        a = ctx.cfg.adapt
        adapter = lm.adapter or attach_lora(lm, int(a.rank), float(a.alpha))
        original = adapter.state_dict()

        def body():
            if self.done(rels[0]):
                adapter.load(self.run_dir / rels[0])
            else:
                reset_lora(adapter)
                over = {"adapt": {"steps": int(c.adapter_steps), "max_minutes": float(c.adapter_minutes), "eval_every": 500,
                                  **(adapt_over or {})}, "data": dict(data_over or {})}
                cfg_a = Cfg.wrap(deep_merge(ctx.cfg.to_dict(), over))
                meta = finetune_adapter(lm, [ctx.tasks[task]], cfg_a, self.seed)
                adapter.save(self.stages.dir(rels[0]), meta)
                self.stages.finish(rels[0], {"val_acc": meta["val_acc"]}, checkpoints=True)
            fm = FeatureModel(lm, ctx.transcoder(), adapter_on=True,
                              positions=str(ctx.cfg.validation.get("positions", "answer")))
            data = self.data(ctx, task, tag=exp)
            data.ensure_refs(fm)
            acc, chance = data.full_test["acc"], float(data.task.chance)
            if not above_chance(acc, chance):
                for r in rels[1:]:
                    if not self.done(r):
                        self.save(r, {"status": "at_chance", "acc_full": acc, "chance": chance}, {"status": "at_chance"})
                log.info("%s %s/%s: adapted model still at chance (%.3f)", exp, ctx.key, task, acc)
                return
            gdir = self.run_dir / rels[1]
            if self.done(rels[1]) and (gdir / "graph.npz").exists():
                graph, stats = AttributionGraph.load(gdir), FeatureStats.load(gdir / "stats.npz", lm.device)
            else:
                graph, na = build_graph(fm, data.discover, ctx.cfg.attribution, ctx.key, task)
                graph.save(self.stages.dir(rels[1]))
                na.stats.save(gdir / "stats.npz")
                stats = na.stats
                self.stages.finish(rels[1], {"n": graph.n, "edges": graph.n_edges})
            if not self.done(rels[2]):
                res = extract_circuit(fm, graph, stats, data, self.gnn(ctx.key), self.circuit_cfg(ctx.key), "full", self.seed)
                res.update({"experiment": exp, "status": "ok", "adapter": rels[0]})
                m = res["metrics"]
                log.info("%s %s/%s: model acc %.3f, %d nodes, test phi %.3f", exp, ctx.key, task, acc, m["nodes"], m["preservation"])
                self.save(rels[2], res, {"status": "ok", "nodes": m["nodes"], "preservation": m["preservation"], "acc_full": acc})
            if fourier and not self.done(rels[3]):
                rec = load_json(self.run_dir / rels[2] / "result.json")
                nodes = np.array([n["vertex"] for n in rec.get("nodes", [])], dtype=np.int64)
                fr = fourier_analysis(fm, graph, nodes, ctx.tasks[task], ctx.cfg.data, int(ctx.cfg.fourier.n_examples), seed=self.seed)
                fr["key_frequencies_summary"] = key_frequency_stats(fr)
                self.save(rels[3], fr, {k: v for k, v in fr.items() if k not in ("features",)})

        try:
            self.guard(base, body)
        finally:
            adapter.load_state_dict(original)
            adapter.enabled = False

    # ================================================================ c13: sparse-to-sparse transcoders
    def c13(self, ctx: ModelContext) -> None:
        """S2S fine-tuning (Kaneko, Niwa & Baldwin 2026) of the main run's transcoder, then graphs and circuits
        built with it, compared with the c1 circuits of the original transcoder (same method, same splits)."""
        key, c = ctx.key, self.c(ctx.key)
        rel = f"{self.root}/c13/{key}/transcoder"
        d = self.run_dir / rel

        def body():
            base = ctx.transcoder(True)
            self.stages.restore(rel)  # layers fine-tuned in an earlier session
            start, state = base, None
            if (d / "transcoder.safetensors").exists() and (d / "s2s_state.json").exists():
                start, state = CrossLayerTranscoder.load(d, ctx.lm.device), load_json(d / "s2s_state.json")
                log.info("c13 %s: resuming S2S with layers %s done", key, state["done"])

            def on_layer(tc_, st_):
                tc_.save(self.stages.dir(rel), {"s2s": True, "model": key})
                save_json(d / "s2s_state.json", st_)
                self.pipe.hub.push(rel, f"{self.pipe.hub.prefix}: {rel} (S2S layer checkpoint)", checkpoints=True, background=True)

            tc2, state = s2s_finetune(ctx.lm, start, ctx.cfg, self.seed, state, on_layer)
            if not state["complete"]:
                log.warning("c13 %s: S2S incomplete (%d of %d layers) - continued next session", key, len(state["done"]),
                            len(tc2.layers))
                return
            ev = {"original": {**correspondence(base), **code_consistency(ctx.lm, base, ctx.cfg, self.seed)},
                  "s2s": {**correspondence(tc2), **code_consistency(ctx.lm, tc2, ctx.cfg, self.seed)},
                  "history": state["history"], "k_fine": state["k_fine"], "config": ctx.cfg.s2s.to_dict()}
            tc2.save(d, {"s2s": True, "model": key})
            save_json(d / "eval.json", ev)
            summary = {f"{w}_{m}": ev[w][m] for w in ("original", "s2s")
                       for m in ("mean_top5_ratio", "mean_effective_rank", "mean_code_r2", "mean_fvu_standardised")}
            log.info("c13 %s: top-5 ratio %.3f -> %.3f, effective rank %.1f -> %.1f, code R2 %.3f -> %.3f, FVU %.3f -> %.3f",
                     key, *[summary[f"{w}_{m}"] for m in ("mean_top5_ratio", "mean_effective_rank", "mean_code_r2",
                                                           "mean_fvu_standardised") for w in ("original", "s2s")])
            self.hub_wait()
            self.stages.finish(rel, {**summary, "adapter_stamp": self.local_stamp(key)}, checkpoints=True)

        if not (self.done(rel) and (d / "transcoder.safetensors").exists()):
            self.guard(rel, body)
        if not (self.done(rel) and (d / "transcoder.safetensors").exists()):
            return
        tc2 = CrossLayerTranscoder.load(d, ctx.lm.device)
        tc2.eval()
        tc2.requires_grad_(False)
        for task in c.s2s_tasks:
            if task not in ctx.tasks or not record_above_chance(self.orig(key, task)):
                continue
            crel = f"{self.root}/c13/{key}/{task}"
            if self.done(crel):
                continue

            def cbody(task=task, crel=crel):
                on = bool(ctx.tasks[task].uses_adapter and ctx.lm.adapter is not None)
                fm = FeatureModel(ctx.lm, tc2, adapter_on=on, positions=str(ctx.cfg.validation.get("positions", "answer")))
                data = self.data(ctx, task, tag="c13")
                grel = f"{self.root}/c13/{key}/graphs/{task}"
                gdir = self.run_dir / grel
                if self.done(grel) and (gdir / "graph.npz").exists():
                    graph, stats = AttributionGraph.load(gdir), FeatureStats.load(gdir / "stats.npz", ctx.lm.device)
                else:
                    graph, na = build_graph(fm, data.discover, ctx.cfg.attribution, key, task)
                    graph.save(self.stages.dir(grel))
                    na.stats.save(gdir / "stats.npz")
                    stats = na.stats
                    self.stages.finish(grel, {"n": graph.n, "edges": graph.n_edges, "adapter_stamp": self.local_stamp(key)})
                res = extract_circuit(fm, graph, stats, data, self.gnn(key), self.circuit_cfg(key, task=task), "full", self.seed)
                c1 = self.load(f"{self.root}/c1/{key}/{task}") or {}
                res.update({"experiment": "c13", "status": "ok", "transcoder": "s2s",
                            "c1_nodes": len(c1.get("nodes", [])) or None,
                            "c1_preservation": (c1.get("metrics") or {}).get("preservation"),
                            "graph_edges": int(graph.n_edges), "graph_vertices": int(graph.n)})
                m = res["metrics"]
                log.info("c13 %s/%s (S2S transcoder): %d nodes, test phi %.3f (c1 with the original transcoder: %s nodes, %s)",
                         key, task, m["nodes"], m["preservation"], res["c1_nodes"], res["c1_preservation"])
                self.save(crel, res, {"status": "ok", "nodes": m["nodes"], "preservation": m["preservation"]})

            self.guard(crel, cbody)

    def hub_wait(self) -> None:
        self.pipe.hub.wait_background()

    # ================================================================ c4: retrained GNN + ablations
    def validated_samples(self) -> list:
        """(graph, circuit) training samples from every model's validated c1 circuits."""
        if self._samples is None:
            h = self.cfg.hierarchy
            out = []
            for key in self.cfg.models:
                for task in self.tasks(key):
                    rec = self.load(f"{self.root}/c1/{key}/{task}")
                    if not rec or rec.get("status") != "ok" or not rec.get("reached_theta"):
                        continue
                    if not self.stages.done(f"{key}/graphs/{task}"):
                        continue
                    g = AttributionGraph.load(self.run_dir / key / "graphs" / task)
                    hier = build_hierarchy(g.n, g.edge_src, g.edge_dst, g.edge_w, int(h.branching), int(h.embed_dim),
                                           int(h.max_cluster_factor), self.seed, g.node_layer)
                    out.append(make_sample(g, hier, np.array([n["vertex"] for n in rec["nodes"]], dtype=np.int64)))
            self._samples = out
        return self._samples

    def pass2_models(self) -> list[str]:
        skip = set(self.c().pass2_skip or [])
        return [k for k in self.cfg.models if k not in skip]

    def c4_gnns(self) -> None:
        targets = list(dict.fromkeys(self.pass2_models() + [self.c().ablation_model]))
        todo = [t for t in targets if t in self.cfg.models and not self.done(f"{self.root}/c4/gnn/{t}")]
        if not todo:
            return
        samples = self.validated_samples()
        labels = self.pipe._label_samples(None)
        for t in todo:
            rel = f"{self.root}/c4/gnn/{t}"

            def body(t=t, rel=rel):
                train = [s for s in samples + labels if s.model != t]
                model, info = train_gnn(train, self.cfg.gnn, self.seed)
                held = [s for s in samples if s.model == t]
                info["heldout_model"] = t
                info["heldout_auc"] = leaf_auc(model, held) if held else float("nan")
                info["label_sources"] = {"validated_c1_circuits": sum(s.model != t for s in samples),
                                         "exhaustive_label_models": sum(s.model != t for s in labels)}
                model.save(self.stages.dir(rel), info)
                log.info("c4 GNN without %s: %d training graphs, held-out AUROC %.3f", t, len(train), info["heldout_auc"])
                self.stages.finish(rel, {k: v for k, v in info.items() if k != "history"}, checkpoints=True)

            self.guard(rel, body)

    def c4_ablations(self, ctx: ModelContext, gnn: CircuitGNN | None) -> None:
        c = self.c(ctx.key)
        for task in c.ablation_tasks:
            if task not in ctx.tasks or not record_above_chance(self.orig(ctx.key, task)):
                continue
            data = self.data(ctx, task, n_test=int(c.ablation_n_test), tag="ablation")
            for variant in ctx.cfg.ablations.configs:
                for seed in range(int(c.ablation_seeds)):
                    rel = f"{self.root}/c4/ablations/{task}/{variant}/s{seed}"
                    if self.done(rel):
                        continue

                    def body(task=task, variant=variant, seed=seed, rel=rel):
                        cross = variant != "no_cross_layer"
                        graph, stats = self.pipe.graph(ctx, task, cross)
                        fm = ctx.fm(task, cross)
                        cfg2 = self.circuit_cfg(ctx.key, prune_minutes=float(c.ablation_prune_minutes))
                        t0 = time.perf_counter()
                        res = extract_circuit(fm, graph, stats, data, gnn, cfg2, variant, self.seed + seed)
                        res["wall_seconds"] = time.perf_counter() - t0
                        res["test_correct"] = self.test_correct(fm, stats, graph, [n["vertex"] for n in res["nodes"]], data,
                                                                cfg2.validation)
                        res["full_correct"] = data.full_test["correct"].astype(int).tolist()
                        res.update({"experiment": "c4", "variant": variant, "seed": seed, "status": "ok"})
                        m = res["metrics"]
                        log.info("c4 ablation %s/%s seed %d: %d nodes, phi %.3f, %.0fs", task, variant, seed, m["nodes"],
                                 m["preservation"], res["wall_seconds"])
                        self.save(rel, res, {"nodes": m["nodes"], "preservation": m["preservation"]})

                    self.guard(rel, body)

    # ================================================================ c7: transfer
    def c7(self) -> None:
        rel = f"{self.root}/c7"
        if self.done(rel):
            return

        def body():
            c = self.c()
            pairs = [tuple(p) for p in (c.transfer_pairs or self.cfg.transfer.pairs)]
            rows = []
            h = self.cfg.hierarchy
            hiers = {}
            for src, dst in pairs:
                for task in self.cfg.transfer.tasks:
                    recs = [self.load(f"{self.root}/c1/{m}/{task}") for m in (src, dst)]
                    if not all(r and r.get("status") == "ok" and r.get("nodes") for r in recs):
                        continue
                    if not all(self.stages.done(f"{m}/graphs/{task}") for m in (src, dst)):
                        continue
                    gs = [AttributionGraph.load(self.run_dir / m / "graphs" / task) for m in (src, dst)]
                    ls = [len(g.layers) for g in gs]
                    mc = float(self.cfg.transfer.min_corr)
                    eq11 = transfer_coefficient(recs[0], gs[0].anchors, ls[0], recs[1], gs[1].anchors, ls[1], mc)
                    # variant A: the k most necessary features of each circuit (largest Eq. 9 effect)
                    cores = []
                    for r in recs:
                        d = r.get("necessity_deltas") or {}
                        verts = [int(n["vertex"]) for n in r["nodes"]]
                        verts.sort(key=lambda v: -float(d.get(str(v), d.get(v, 0.0)) or 0.0))
                        cores.append(subcircuit(r, verts[: int(c.transfer_core_k)]))
                    core = transfer_coefficient(cores[0], gs[0].anchors, ls[0], cores[1], gs[1].anchors, ls[1], mc)
                    # variant B: the circuits one level up their own hierarchies
                    sups = []
                    for m, r, g in zip((src, dst), recs, gs):
                        if (m, task) not in hiers:
                            hiers[(m, task)] = build_hierarchy(g.n, g.edge_src, g.edge_dst, g.edge_w, int(h.branching),
                                                               int(h.embed_dim), int(h.max_cluster_factor), self.seed, g.node_layer)
                        sups.append(supernode_circuit(r, g, hiers[(m, task)], 1))
                    sup = transfer_coefficient(sups[0][0], sups[0][1], ls[0], sups[1][0], sups[1][1], ls[1], mc)
                    rows.append({"source": src, "target": dst, "task": task, "tau_eq11": eq11["tau"], "aligned": eq11["aligned"],
                                 "nodes": [len(r["nodes"]) for r in recs], "edges": [len(r.get("edges", [])) for r in recs],
                                 "tau_core": core["tau"], "core_k": int(c.transfer_core_k), "tau_supernode": sup["tau"],
                                 "supernodes": [len(s[0]["nodes"]) for s in sups]})
                    log.info("c7 %s -> %s on %s: Eq.11 tau %.3f | core %.3f | supernode %.3f", src, dst, task,
                             eq11["tau"], core["tau"], sup["tau"])
            self.save(rel, {"rows": rows}, {"pairs": len(rows)})

        self.guard(rel, body)

    # ================================================================ c8: transcoders with more tokens
    def c8(self) -> None:
        c = self.c()
        for key in c.transcoder_models:
            if key not in self.cfg.models:
                continue
            rel = f"{self.root}/c8/{key}/transcoder"
            if self.done(rel):
                continue

            def body(key=key, rel=rel):
                self.ensure_adapter(key)
                ctx = ModelContext(self.pipe, key, self.tasks(key), retrain_stale_adapter=False)
                try:
                    m = ctx.cfg
                    cfg2 = Cfg.wrap(deep_merge(m.to_dict(), {"transcoder": {
                        "num_tokens": int(float(m.transcoder.num_tokens) * float(c.transcoder_token_factor)),
                        "max_minutes": float(c.transcoder_minutes)}}))
                    train_transcoders(ctx.lm, cfg2, self.stages, rel, list(ctx.tasks.values()), True, self.seed)
                    ev = load_json(self.run_dir / rel / "eval.json")
                    log.info("c8 %s: unexplained variance %.3f with %.1fM tokens", key, ev["mean_fvu"], ev["tokens_seen"] / 1e6)
                    self.stages.finish(rel, {**ev, "adapter_stamp": self.local_stamp(key)}, checkpoints=True)
                finally:
                    ctx.close()

            self.guard(rel, body)

    # ================================================================ passes
    def pass_a_rels(self, key: str) -> list[str] | None:
        exps, c = set(self.experiments), self.c(key)
        tasks = self.tasks(key)
        rels = []
        if "c1" in exps:
            rels += [f"{self.root}/c1/{key}/{t}" for t in tasks]
        if "c3" in exps:
            rels += [f"{self.root}/c3/orig/{key}/{t}" for t in c.c3_tasks if t in tasks]
        if "c14" in exps:
            rels += [f"{self.root}/c14/{key}/{t}" for t in tasks]
        if "c15" in exps and key in (c.get("acdc_canonical_models") or []):
            rels += [f"{self.root}/c15/{key}/{t}/{c15_name(a, tau)}" for t in c.acdc_canonical_tasks
                     for a in (c.get("acdc_canonical_ablations") or ["resample"]) for tau in c.acdc_canonical_taus]
        if "c16" in exps and "mod_arith" in tasks and record_above_chance(self.orig(key, "mod_arith")):
            rels.append(f"{self.root}/c16/{key}/mod_arith")
        mod_ok = record_above_chance(self.orig(key, "mod_arith"))
        if "c5" in exps and mod_ok:
            rels.append(f"{self.root}/c5/{key}/probe")
            if key in c.acdc_sweep_models:
                rels += [f"{self.root}/c5/{key}/pool{int(p)}" for p in c.acdc_pools]
        if "c6" in exps and key in c.exhaustive_models and mod_ok:
            rels.append(f"{self.root}/c6/{key}")
        for exp, models, tasks_ in (("c9", c.parity_models, ["parity"]), ("c11", c.language_adapter_models, c.language_adapter_tasks),
                                    ("c12", c.fourier_models, ["mod_arith"])):
            if exp in exps and key in models:
                for t in tasks_:
                    if t in tasks:
                        rels += [f"claims/{exp}/{key}/{t}/{s}" for s in ("adapter", "graph")] + [f"{self.root}/{exp}/{key}/{t}/circuit"]
                        if exp == "c12":
                            rels.append(f"{self.root}/{exp}/{key}/{t}/fourier")
        if "c13" in exps and key in (c.get("s2s_models") or []):
            rels.append(f"{self.root}/c13/{key}/transcoder")
            rels += [f"{self.root}/c13/{key}/{t}" for t in c.s2s_tasks if t in tasks and record_above_chance(self.orig(key, t))]
        return rels

    def pass_a(self) -> None:
        exps = set(self.experiments)
        for key in self.cfg.models:
            rels = self.pass_a_rels(key)
            if all(self.done(r) for r in rels):
                log.info("claims %s: pass A finished earlier - skipping", key)
                continue
            ctx = self.open(key)
            if ctx is None:
                continue
            c = self.c(key)
            try:
                if "c1" in exps:
                    for task in self.tasks(key):
                        self.c1(ctx, task)
                if "c3" in exps:
                    for task in c.c3_tasks:
                        self.c3(ctx, task, self.gnn(key), "orig")
                if "c14" in exps:
                    for task in self.tasks(key):
                        self.c14(ctx, task)
                if "c15" in exps and key in (c.get("acdc_canonical_models") or []):
                    for task in c.acdc_canonical_tasks:
                        self.c15(ctx, task)
                if "c16" in exps and "mod_arith" in ctx.tasks:
                    self.c16(ctx)
                if "c5" in exps:
                    self.c5_probe(ctx)
                    if key in c.acdc_sweep_models:
                        self.c5_sweep(ctx)
                if "c6" in exps and key in c.exhaustive_models:
                    self.c6(ctx)
                if "c9" in exps and key in c.parity_models:
                    self.adapter_experiment(ctx, "c9", "parity")
                if "c11" in exps and key in c.language_adapter_models:
                    for task in c.language_adapter_tasks:
                        self.adapter_experiment(ctx, "c11", task,
                                                adapt_over={"grad_accum": int(c.get("language_adapter_grad_accum", 1))})
                if "c12" in exps and key in c.fourier_models:
                    p = int(ctx.cfg.data.mod_p)
                    self.adapter_experiment(ctx, "c12", "mod_arith",
                                            adapt_over={"full_domain": False, "weight_decay": float(c.fourier_weight_decay),
                                                        "steps": int(c.fourier_steps)},
                                            data_over={"n_train": int(float(c.fourier_train_frac) * p * p)}, fourier=True)
                if "c13" in exps and key in (c.get("s2s_models") or []):
                    self.c13(ctx)
            finally:
                ctx.close()

    def pass_b(self) -> None:
        exps = set(self.experiments)
        c = self.c()
        for key in self.pass2_models():
            rels = [f"{self.root}/c3/loo/{key}/{t}" for t in c.c3_tasks if t in self.tasks(key)] if "c3" in exps else []
            if "c4" in exps and key == c.ablation_model:
                ac = self.c(key)
                rels += [f"{self.root}/c4/ablations/{t}/{v}/s{s}" for t in ac.ablation_tasks if t in self.tasks(key)
                         for v in for_model(self.cfg, key).ablations.configs for s in range(int(ac.ablation_seeds))]
            if not rels or all(self.done(r) for r in rels):
                continue
            gnn = self.gnn(key, retrained=True)
            ctx = self.open(key)
            if ctx is None:
                continue
            try:
                if "c3" in exps:
                    for task in c.c3_tasks:
                        self.c3(ctx, task, gnn, "loo")
                if "c4" in exps and key == c.ablation_model:
                    self.c4_ablations(ctx, gnn)
            finally:
                ctx.close()

    def missing_c1(self) -> list[str]:
        """c1 stages not finished (failed or never run): c4 / c7 / pass B are built on all of them."""
        if "c1" not in self.experiments:
            return []
        return [f"{self.root}/c1/{k}/{t}" for k in self.cfg.models for t in self.tasks(k) if not self.done(f"{self.root}/c1/{k}/{t}")]

    def run(self) -> None:
        exps = set(self.experiments)
        t0 = time.time()
        if "c10" in exps:
            self.c10()
        self.pass_a()
        missing = self.missing_c1()
        if missing:
            # a GNN trained, or a transfer table built, without some models' circuits would be marked finished
            # and never redone: wait until every c1 circuit exists (failed ones are retried next session)
            log.warning("claims: %d c1 circuit(s) not finished (%s%s) - c4, pass B and c7 wait for them", len(missing),
                        ", ".join(missing[:4]), " ..." if len(missing) > 4 else "")
        if "c4" in exps and not missing:
            self.c4_gnns()
        if ("c3" in exps or "c4" in exps) and not missing:
            self.pass_b()
        if "c7" in exps and not missing:
            self.c7()
        if "c8" in exps:
            self.c8()
        self.report()
        self.pipe.hub.wait_background()
        self.pipe.hub.flush_pending()
        log.info("claims finished in %.1f min", (time.time() - t0) / 60)
        self.pipe.hub.push_logs(every_minutes=0)

    def report(self) -> None:
        from .claims_report import build_claims_report

        self.pipe.hub.flush_pending()
        self.pipe.hub.pull_matching((".json",))
        out = build_claims_report(self.run_dir, self.cfg, current=self.done)
        self.pipe.hub.push(f"{self.root}/report")
        log.info("claims report written to %s", out)
