"""Unit tests for the method's building blocks (Eq. 1-11)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from hagd.attribution import attribute_edges, attribute_nodes, build_graph, select_candidates
from hagd.baselines.acdc import _EdgeState, _ReplicaModel
from hagd.data.tasks import SPLITS, encode_examples, get_task, score_batch
from hagd.gnn import CircuitGNN, GATLayer, make_sample, sample_loss, train_gnn
from hagd.hierarchy import build_hierarchy, normalized_laplacian
from hagd.models import transcoder_layers
from hagd.replacement import FeatureModel, nodes_to_dict
from hagd.search import FlatRanking, Traversal, select_size
from hagd.transcoder import CrossLayerTranscoder
from hagd.transfer import transfer_coefficient
from hagd.validation import necessity_prune


def _batches(lm, cfg, name="mod_arith", split="discover", n=24):
    task = get_task(name, cfg.data)
    return task, encode_examples(lm, task.make(split, n, 0), task.kind, 8, 48)


# ------------------------------------------------------------------ transcoder (Eq. 1, 3, 4)


def test_topk_sparsity_and_shapes(lm, tc):
    h = torch.randn(5, 7, lm.d_model)
    f = tc.encode(h, 0)
    assert f.shape == (5, 7, tc.m)
    assert int((f > 0).sum(-1).max()) <= tc.k
    assert (f >= 0).all()
    assert tc.decode(f, 0).shape == h.shape
    pred = tc.predict(f, 0)
    assert pred.shape == f.shape and float(pred.min()) >= 0 and float(pred.max()) <= 1  # sigmoid head (Eq. 3)


def test_decoder_initialised_as_encoder_transpose():
    t = CrossLayerTranscoder([0, 1], 16, expansion=4, k=4)
    assert torch.allclose(t.W_dec[0], t.W_enc[0].t())  # Algorithm 1, step 2
    assert torch.allclose(t.W_dec[0].norm(dim=0), torch.ones(t.m), atol=1e-5)


def test_loss_matches_eq4_and_trains():
    torch.manual_seed(0)
    t = CrossLayerTranscoder([0, 1], 16, expansion=4, k=4, pred_rank=None)
    hs = [torch.randn(64, 16), torch.randn(64, 16)]
    t.fit_normalization(hs)
    total, _ = t.loss(hs, lambda_pred=0.5, lambda_l1=0.01)
    manual = 0.0
    feats = []
    for li, h in enumerate(hs):
        x = t.standardize(h, li)
        f = t.encode(h, li)
        feats.append(f)
        manual += (x - f @ t.W_dec[li].t()).pow(2).sum(-1).mean() + 0.01 * f.abs().sum(-1).mean()
    manual += 0.5 * (feats[1] - t.predict(feats[0], 0)).pow(2).sum(-1).mean()
    assert torch.allclose(total, manual, atol=1e-5)
    opt = torch.optim.Adam(t.parameters(), lr=1e-2)
    first = float(total)
    for _ in range(40):
        loss, _ = t.loss(hs, 0.5, 0.01)
        opt.zero_grad()
        loss.backward()
        opt.step()
        t.normalize_decoder()
    assert float(loss) < first


def test_transcoder_roundtrip(tmp_path, tc):
    tc.save(tmp_path)
    again = CrossLayerTranscoder.load(tmp_path)
    h = torch.randn(4, tc.d)
    assert torch.allclose(tc.encode(h, 1), again.encode(h, 1), atol=1e-6)


def test_transcoder_layers_always_include_last():
    assert transcoder_layers(12, 1) == list(range(12))
    assert transcoder_layers(32, 4)[-1] == 31
    assert transcoder_layers(10, 4) == [3, 7, 9]


# ------------------------------------------------------------------ tasks


@pytest.mark.parametrize("name", ["mod_arith", "parity", "sorting", "ioi", "greater_than", "induction"])
def test_task_splits_are_disjoint_and_deterministic(cfg, name):
    task = get_task(name, cfg.data)
    seen = {}
    for split in SPLITS:
        exs = task.make(split, 40, 0)
        assert exs == task.make(split, 40, 0) or [e.choices for e in exs] == [e.choices for e in task.make(split, 40, 0)]
        for e in exs:
            key = tuple(e.choices)
            assert seen.setdefault(key, split) == split, "example leaked across splits"


def test_task_answers_are_correct(cfg):
    for e in get_task("mod_arith", cfg.data).make("test", 30, 0):
        assert (e.meta["a"] + e.meta["b"]) % int(cfg.data.mod_p) == int(e.choices[0][1])
    for e in get_task("parity", cfg.data).make("test", 30, 0):
        assert e.choices[0][1].strip() == ("odd" if e.meta["bits"].count("1") % 2 else "even")
    for e in get_task("sorting", cfg.data).make("test", 30, 0):
        assert e.choices[0][1].split() == [str(x) for x in sorted(e.meta["nums"])]


def test_score_batch_generative_and_multiple_choice(lm, cfg):
    task, batches = _batches(lm, cfg)
    b = batches[0]
    logits = torch.full((*b.input_ids.shape, 128), -20.0)
    logits[:, :-1].scatter_(-1, b.input_ids[:, 1:].unsqueeze(-1), 20.0)  # a model that is always right
    s = score_batch(logits, b)
    assert bool(s["correct"].all()) and float(s["loss"].max()) < 1e-3
    wrong = score_batch(-logits, b)
    assert not bool(wrong["correct"].any())
    task, batches = _batches(lm, cfg, "ioi")
    s = score_batch(lm.logits(batches[0].input_ids, batches[0].attention_mask), batches[0])
    assert s["dist"].shape == (batches[0].n_examples, 2)
    assert torch.allclose(s["dist"].exp().sum(-1), torch.ones(batches[0].n_examples), atol=1e-5)


# ------------------------------------------------------------------ interventions (Eq. 9, 10)


def test_restricting_to_all_features_is_the_identity(lm, tc, cfg):
    _, batches = _batches(lm, cfg)
    fm = FeatureModel(lm, tc)
    stats = attribute_nodes(fm, batches).stats
    everything = {li: torch.arange(tc.m) for li in range(fm.n_layers)}
    clean = fm.forward(batches[0])
    same = fm.forward(batches[0], fm.intervention(stats, everything, mode="restrict", error="clean"))
    assert torch.allclose(clean, same, atol=1e-3)
    nothing = fm.forward(batches[0], fm.intervention(stats, {}, mode="knockout"))
    assert torch.allclose(clean, nothing, atol=1e-3)
    empty = fm.forward(batches[0], fm.intervention(stats, {}, mode="restrict", error="clean"))
    assert not torch.allclose(clean, empty, atol=1e-3)


def test_bos_and_padding_are_never_modified(lm, tc, cfg):
    _, batches = _batches(lm, cfg, "sorting")
    fm = FeatureModel(lm, tc)
    stats = attribute_nodes(fm, batches).stats
    b = batches[0]
    iv = fm.intervention(stats, {}, mode="restrict", error="mean")
    h = torch.randn(*b.input_ids.shape, lm.d_model)
    out = iv.apply(h, 0, b.token_mask())
    assert torch.equal(out[:, 0], h[:, 0])
    assert torch.equal(out[~b.attention_mask.bool()], h[~b.attention_mask.bool()])


# ------------------------------------------------------------------ attribution (Eq. 5)


def test_edge_attribution_matches_finite_differences(lm, tc, cfg):
    """A_{i->j} = (df_j/df_i) f_i : compare the autograd Jacobian with a numerical derivative."""
    _, batches = _batches(lm, cfg, n=8)
    fm = FeatureModel(lm, tc)
    na = attribute_nodes(fm, batches)
    cands = select_candidates(fm, na, 6, 1000)
    w_abs, w_signed, _, _ = attribute_edges(fm, batches[:1], cands, 4, batched=False)
    b = batches[0]
    tm = fm.sites(b).unsqueeze(-1).float()  # attribution is taken at the intervention sites
    li = 0
    up, down = cands[li], cands[li + 1]
    i = int(torch.argmax(w_abs[li].sum(1)))
    eps = 1e-3

    def downstream(scale: float) -> torch.Tensor:
        def fn(h):
            f = tc.encode(h.float(), li)
            delta = torch.zeros_like(f)
            delta[..., up[i]] = f[..., up[i]] * scale * tm[..., 0]  # move feature i along its own activation, at the sites
            return h + tc.decode_delta(delta, li)

        hs = {}
        lm.run(b.input_ids, b.attention_mask, {fm.layers[li]: fn, fm.layers[li + 1]: lambda h: hs.setdefault("h", h.detach())})
        return (tc.encode(hs["h"].float(), li + 1)[..., down] * tm).view(b.n_examples, -1, len(down)).sum(1)

    numeric = (downstream(eps) - downstream(-eps)) / (2 * eps)  # d f_j / d(scale) = sum_p J * f_i
    assert torch.allclose(numeric.mean(0), w_signed[li][i], atol=5e-3, rtol=0.1)


def test_batched_and_sequential_jacobians_agree(lm, tc, cfg):
    _, batches = _batches(lm, cfg, n=8)
    fm = FeatureModel(lm, tc)
    cands = select_candidates(fm, attribute_nodes(fm, batches), 5, 1000)
    a, _, _, _ = attribute_edges(fm, batches, cands, 3, batched=True)
    s, _, _, _ = attribute_edges(fm, batches, cands, 3, batched=False)
    for x, y in zip(a, s):
        assert torch.allclose(x, y, atol=1e-5)


def test_graph_is_layered(lm, tc, cfg):
    _, batches = _batches(lm, cfg)
    g, _ = build_graph(FeatureModel(lm, tc), batches, cfg.attribution, "tiny", "mod_arith")
    assert g.n > 0 and g.n_edges > 0
    assert (g.node_layer[g.edge_dst] - g.node_layer[g.edge_src] == 1).all()  # edges join adjacent layers only
    assert (g.edge_w >= 0).all() and g.anchors.shape[1] == g.n


# ------------------------------------------------------------------ hierarchy (Eq. 6, Definition 1)


def _planted(n_blocks=4, size=12, seed=0):
    rng = np.random.default_rng(seed)
    n = n_blocks * size
    src, dst, w = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            same = i // size == j // size
            if rng.random() < (0.8 if same else 0.03):
                src.append(i)
                dst.append(j)
                w.append(1.0 if same else 0.05)
    return n, np.array(src), np.array(dst), np.array(w)


def test_normalized_laplacian_formula():
    a = sp.csr_matrix(np.array([[0, 2, 0], [2, 0, 1], [0, 1, 0]], dtype=float))
    d = np.diag(np.array(a.sum(1)).ravel() ** -0.5)
    assert np.allclose(normalized_laplacian(a).toarray(), np.eye(3) - d @ a.toarray() @ d)


def test_hierarchy_recovers_planted_modules_and_has_log_depth():
    n, src, dst, w = _planted()
    hier = build_hierarchy(n, src, dst, w, branching=4, embed_dim=8)
    assert hier.levels[0].n == n and hier.levels[-1].n <= 4
    assert hier.depth <= math.ceil(math.log(n, 2)) + 1
    for r, parent in enumerate(hier.parent):  # every level is a partition of the one below
        assert len(parent) == hier.levels[r].n and parent.max() + 1 == hier.levels[r + 1].n
    members = sorted(np.concatenate(hier.levels[-1].members).tolist())
    assert members == list(range(n))
    # level-1 clusters should not mix planted blocks much
    purity = np.mean([np.bincount(m // 12).max() / len(m) for m in hier.levels[1].members])
    assert purity > 0.9


# ------------------------------------------------------------------ GNN (Eq. 7, 8)


def test_attention_weights_are_a_softmax_over_neighbours():
    torch.manual_seed(0)
    layer = GATLayer(8, use_edge_weight=False)
    z = torch.randn(5, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 0, 1, 1, 0, 2]])
    src, dst = edge_index
    e = (z @ layer.a_src)[src] + (z @ layer.a_dst)[dst]
    agg = torch.zeros_like(z)
    for v in range(5):
        incoming = dst == v
        if incoming.any():
            alpha = torch.softmax(e[incoming], 0)  # Eq. 8 by hand: softmax over the neighbours of v
            assert float(alpha.sum()) == pytest.approx(1.0, abs=1e-5)
            agg[v] = (alpha.unsqueeze(-1) * z[src[incoming]]).sum(0)
    assert torch.allclose(layer(z, edge_index, torch.zeros(6)), layer.mlp(z + agg), atol=1e-5)  # Eq. 7


def test_gnn_learns_planted_circuit(lm, tc, cfg):
    _, batches = _batches(lm, cfg)
    g, _ = build_graph(FeatureModel(lm, tc), batches, cfg.attribution, "tiny", "mod_arith")
    hier = build_hierarchy(g.n, g.edge_src, g.edge_dst, g.edge_w, 3, 8, order_hint=g.node_layer)
    circuit = np.argsort(-g.node_attr_abs)[: max(3, g.n // 6)]
    sample = make_sample(g, hier, circuit)
    assert sample.levels[0].x.shape == (g.n, 27)
    before = float(sample_loss(CircuitGNN(32, 2), sample))
    model, info = train_gnn([sample], cfg.gnn, 0)
    assert info["trained"] and float(sample_loss(model, sample)) < before
    assert info["train_auc"] > 0.9
    scores = model.score(sample)
    assert len(scores) == len(hier.levels) and all(0 <= s.min() and s.max() <= 1 for s in scores)


# ------------------------------------------------------------------ search and validation (Eq. 2, 9, 10)


def test_traversal_visits_every_leaf_once_and_prefers_high_scores():
    n, src, dst, w = _planted()
    hier = build_hierarchy(n, src, dst, w, branching=4, embed_dim=8)
    target = set(range(12))  # the first planted block is "the circuit"
    scores = [np.array([np.mean([v in target for v in m]) * 0.9 + 0.05 for m in lvl.members]) for lvl in hier.levels]
    trav = Traversal(hier, scores, gamma=0.3)
    order = trav.take(n)
    assert sorted(order) == list(range(n))
    assert set(order[:12]) == target
    assert trav.ops["decisions"] <= 3 * n  # O(n) supernode decisions (Theorem 1)


def test_select_size_finds_smallest_sufficient_prefix():
    needed = {3, 7, 11, 20}
    order = [3, 7, 99, 11, 50, 20, 1, 2, 4, 5, 6, 8, 9, 10, 12]
    ranking = FlatRanking(np.zeros(1))
    ranking.order = order

    def evaluate(nodes):
        return {"acc": len(needed & set(nodes.tolist())) / len(needed), "loss": 0.0}

    nodes, trace, reached = select_size(ranking, evaluate, lambda r: r["acc"], 0.99, 2, 15, 1.5, 15)
    assert reached and len(nodes) == 6 and needed <= set(nodes.tolist())


def test_necessity_prune_drops_only_unnecessary_features():
    needed = {0, 1, 2}

    def evaluate(nodes):
        hit = len(needed & set(nodes.tolist()))
        return {"acc": hit / 3, "loss": float(3 - hit)}

    kept, info = necessity_prune(np.arange(8), evaluate, lambda r: r["acc"], epsilon=0.5, theta=0.9, rounds=2)
    assert set(kept.tolist()) == needed and info["removed"] == 5


# ------------------------------------------------------------------ ACDC replica engine


@pytest.mark.parametrize("error", ["mean", "clean", "zero"])
def test_acdc_replicas_agree_with_node_interventions(lm, tc, cfg, error):
    """With no edge removed, the replica forward pass must equal a plain 'restrict to the pool' run."""
    _, batches = _batches(lm, cfg, n=8)
    fm = FeatureModel(lm, tc)
    na = attribute_nodes(fm, batches)
    pools = [na.attr_abs[li].topk(3).indices for li in range(fm.n_layers)]
    model = _ReplicaModel(fm, na.stats, pools, error)
    refs = fm.evaluate(batches, None, keep_dist=True)["dist"]
    state = _EdgeState([3] * fm.n_layers)
    iv = fm.intervention(na.stats, {li: p for li, p in enumerate(pools)}, mode="restrict", error=error)
    expected = fm.evaluate(batches, iv, ref=refs)["kl"]
    assert abs(model.kl(state, batches, refs) - expected) < 1e-4
    # removing every edge into the output equals dropping the last layer's pool from the circuit
    state.out_removed[:] = True
    iv = fm.intervention(na.stats, {li: p for li, p in enumerate(pools[:-1])}, mode="restrict", error=error)
    assert abs(model.kl(state, batches, refs) - fm.evaluate(batches, iv, ref=refs)["kl"]) < 1e-4
    assert not state.alive()[-1].any() and not state.alive()[0].any()


def test_removing_all_edges_of_a_layer_equals_dropping_that_layer(lm, tc, cfg):
    """Edge interventions are exact.

    When the transcoder residual is mean-ablated, a layer's hidden state is a function of its
    circuit features only.  Cutting every edge from layer 0 into layer 1 must then give exactly
    the model in which layer 0's features are not part of the circuit at all.
    """
    _, batches = _batches(lm, cfg, n=8)
    fm = FeatureModel(lm, tc)
    na = attribute_nodes(fm, batches)
    k = 24
    pools = [na.attr_abs[li].topk(k).indices for li in range(fm.n_layers)]
    refs = fm.evaluate(batches, None, keep_dist=True)["dist"]
    model = _ReplicaModel(fm, na.stats, pools, "mean")
    base = model.kl(_EdgeState([k] * fm.n_layers), batches, refs)
    cut = _EdgeState([k] * fm.n_layers)
    cut.removed[0][:, :] = True
    all_cut = model.kl(cut, batches, refs)
    iv = fm.intervention(na.stats, {li: p for li, p in enumerate(pools) if li > 0}, mode="restrict", error="mean")
    assert all_cut == pytest.approx(fm.evaluate(batches, iv, ref=refs)["kl"], abs=1e-5)
    assert abs(all_cut - base) > 1e-6, "cutting a whole layer of edges must change the output"
    # a single edge has a smaller, but real, effect
    one = _EdgeState([k] * fm.n_layers)
    one.removed[0][0, :] = True  # every input of one layer-1 feature
    single = model.kl(one, batches, refs)
    assert single != pytest.approx(all_cut, abs=1e-9)
    assert not cut.alive()[0].any() and cut.alive()[1].all()


# ------------------------------------------------------------------ transfer (Eq. 11)


def test_transfer_coefficient_bounds():
    rng = np.random.default_rng(0)
    acts = rng.random((40, 6))
    circ = {"nodes": [{"vertex": i} for i in range(6)], "edges": [[0, 2, 1.0], [1, 3, 1.0], [2, 4, 1.0], [3, 5, 1.0]]}
    same = transfer_coefficient(circ, acts, 3, circ, acts, 3)
    assert same["tau"] == pytest.approx(1.0) and same["aligned"] == 6
    other = {"nodes": circ["nodes"], "edges": [[0, 3, 1.0], [1, 2, 1.0]]}
    assert transfer_coefficient(circ, acts, 3, other, acts, 3)["tau"] == pytest.approx(0.0)
    unrelated = transfer_coefficient(circ, acts, 3, circ, rng.random((40, 6)), 3, min_corr=0.9)
    assert unrelated["tau"] == pytest.approx(0.0) and unrelated["aligned"] == 0


def test_criterion_rejects_empty_circuit_near_chance():
    """The accuracy ratio alone is ~1 for an empty circuit when the model is near chance; the combined criterion is not."""
    from hagd.validation import Criterion

    full, empty = {"acc": 0.52, "loss": 0.69}, {"acc": 0.50, "loss": 0.70}
    c = Criterion("combined", full, empty)
    assert Criterion("ratio", full, empty)(empty) > 0.9
    assert c(empty) == pytest.approx(0.0)
    assert c(full) == pytest.approx(1.0)
    cc = Criterion("ratio_cc", full, empty, chance=0.5)  # Eq. 10 on accuracy above chance
    assert cc(empty) == pytest.approx(0.0) and cc(full) == pytest.approx(1.0)
    assert Criterion("ratio_cc", {"acc": 1.0}, {"acc": 0.0}, chance=0.0)({"acc": 0.9}) == pytest.approx(0.9)  # = Eq. 10


def test_necessity_prune_only_tests_the_tail():
    calls = []

    def evaluate(nodes):
        calls.append(len(nodes))
        return {"acc": 1.0, "loss": 0.0}

    necessity_prune(np.arange(50), evaluate, lambda r: r["acc"], epsilon=0.5, theta=0.9, rounds=1, max_tests=5)
    assert calls.count(49) == 5  # five leave-one-out runs, not fifty


def test_exhaustive_search_shrinks_but_stays_above_theta(lm, tc):
    """Pool growth + bisection + elimination + enumeration on a real (tiny) model."""
    from hagd.baselines.exhaustive import run_exhaustive
    from hagd.config import load_config
    from hagd.extract import TaskData

    cfg = load_config("smoke", {"hub": {"enabled": False}, "search": {"theta": 0.5, "criterion": "ratio"},
                                "validation": {"bootstrap": 10},
                                "baselines": {"exhaustive": {"pool": 4, "max_enum": 4, "drop_frac": 0.25, "max_minutes": 2}}})
    task = get_task("ioi", cfg.data)  # two-way choice: a random model sits near 50%, so phi is well defined
    mk = lambda split, n: encode_examples(lm, task.make(split, n, 0), task.kind, 8, 48)  # noqa: E731
    data = TaskData(task, mk("discover", 16), mk("val", 16), mk("test", 16))
    fm = FeatureModel(lm, tc)
    graph, na = build_graph(fm, data.discover, cfg.attribution, "tiny", "ioi")
    res = run_exhaustive(fm, graph, na.stats, data, cfg)
    assert res["status"] in ("ok", "timeout", "unreachable")
    if res["status"] != "unreachable":
        assert res["val_score"] >= 0.5
        assert res["metrics"]["nodes"] <= res["pool"]
    else:
        assert res["metrics"]["nodes"] == graph.n  # never shrunk to a trivial circuit


def test_exhaustive_core_recovers_planted_circuit():
    """Elimination + enumeration find exactly the needed features, starting from a pool that is too small."""
    from hagd.baselines.exhaustive import search

    needed = {5, 17, 30}
    order = np.array([5, 1, 2, 17, 3, 4, 6, 7, 8, 30, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19])

    def score(nodes):
        return len(needed & set(np.asarray(nodes).tolist())) / len(needed)

    circuit, info = search(order, score, theta=0.99, pool=4, max_enum=5, drop_frac=0.25, budget_seconds=60)
    assert info["status"] == "ok" and info["pool"] >= 10  # pool had to grow past position 9 (feature 30)
    assert info["rounds"] > 0 and info["enumerated_exactly"]
    assert set(circuit.tolist()) == needed

    _, info = search(order, lambda nodes: 0.5, theta=0.99, pool=4, max_enum=5, drop_frac=0.25, budget_seconds=60)
    assert info["status"] == "unreachable" and info["pool"] == len(order)


def test_failed_hub_push_is_queued_and_retried(tmp_path, monkeypatch):
    """A push that fails (Hub outage, rate limit) must not be dropped: it is retried before later pushes."""
    import hagd.hub as hub_mod

    monkeypatch.setattr(hub_mod.time, "sleep", lambda s: None)

    class FakeApi:
        def __init__(self):
            self.fail, self.uploaded = True, []

        def upload_folder(self, folder_path, path_in_repo, **kw):
            if self.fail:
                raise RuntimeError("503 Service Unavailable")
            self.uploaded.append(path_in_repo)

        upload_file = upload_folder

    h = hub_mod.Hub("user/repo", tmp_path, "run", enabled=False)
    h.enabled, h.can_write, h._api = True, True, FakeApi()
    for rel in ("a", "b"):
        (tmp_path / rel).mkdir()
        (tmp_path / rel / "x.json").write_text("{}")
    assert h.push("a") is False and "a" in h._pending
    h._api.fail = False
    assert h.push("b") is True
    assert h._api.uploaded == ["runs/run/a", "runs/run/b"] and not h._pending  # the queued push went first

    # background uploads: a second one is refused while the first is running, and waiting drains it
    import threading

    gate = threading.Event()
    h._api.upload_folder = lambda folder_path, path_in_repo, **kw: gate.wait(5)
    assert h.push("a", checkpoints=True, background=True) is True
    assert h.background_busy() and h.push("a", checkpoints=True, background=True) is False
    gate.set()
    h.wait_background()
    assert not h.background_busy()

    # with uploads disabled nothing is attempted (and nothing waits on retries)
    off = hub_mod.Hub("user/repo", tmp_path, "run", enabled=False)
    calls = []
    monkeypatch.setattr(off, "_upload", lambda *a, **k: calls.append(a) or False)
    off.push_logs(every_minutes=0)
    off.flush_pending()
    assert off.push("a") is False and not calls


def test_adapter_training_with_gradient_checkpointing_and_low_memory_lora(cfg):
    """The Llama-70B adapter settings: checkpointed training runs, restores eval mode, and the
    low-memory LoRA path computes the same function as the default one."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from conftest import _CharTokenizer
    from hagd.adapt import attach_lora, finetune_adapter
    from hagd.config import Cfg, deep_merge
    from hagd.models import LM

    torch.manual_seed(0)
    lm = LM(GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=32, n_head=4, vocab_size=128, n_positions=96,
                                       bos_token_id=1, eos_token_id=2)), _CharTokenizer(), key="tiny-adapt")
    adapter = attach_lora(lm, 4, 4)
    for m in adapter.modules.values():  # non-zero B so the LoRA branch matters
        torch.nn.init.normal_(m.B, std=0.1)
    adapter.enabled = True
    ids = torch.randint(3, 120, (3, 10))
    ref = lm.logits(ids)
    adapter.low_memory = True
    assert torch.allclose(lm.logits(ids), ref, atol=1e-5)

    c = Cfg.wrap(deep_merge(cfg.to_dict(), {"adapt": {"steps": 6, "eval_every": 3, "batch_size": 8, "max_minutes": 5,
                                                      "gradient_checkpointing": True, "grad_accum": 2},
                                            "data": {"n_train": 24, "n_val": 8}}))
    meta = finetune_adapter(lm, [get_task("sorting", c.data)], c, 0)
    assert meta["gradient_checkpointing"] and meta["steps"] == 6 and meta["grad_accum"] == 2
    assert not lm.model.training and not lm.model.is_gradient_checkpointing


def test_claims_helpers(lm, tc, cfg, tmp_path):
    from hagd.claims import key_frequency_stats, subcircuit, supernode_circuit
    from hagd.claims_report import PEND, build_claims_report
    from hagd.utils import load_json

    rec = {"nodes": [{"vertex": v} for v in (5, 7, 9, 11)], "edges": [[0, 1, 1.0], [1, 2, 1.0], [2, 3, 1.0], [0, 3, 1.0]]}
    sub = subcircuit(rec, [5, 9, 11])
    assert [n["vertex"] for n in sub["nodes"]] == [5, 9, 11] and sub["edges"] == [[1, 2, 1.0], [0, 2, 1.0]]

    _, batches = _batches(lm, cfg)
    g, _ = build_graph(FeatureModel(lm, tc), batches, cfg.attribution, "tiny", "mod_arith")
    hier = build_hierarchy(g.n, g.edge_src, g.edge_dst, g.edge_w, 3, 8, order_hint=g.node_layer)
    keep = np.unique(np.concatenate([g.edge_src[:12], g.edge_dst[:12]]))
    local = {int(v): i for i, v in enumerate(keep)}
    circ = {"nodes": [{"vertex": int(v)} for v in keep],
            "edges": [[local[int(s)], local[int(d)], 1.0] for s, d in zip(g.edge_src[:12], g.edge_dst[:12])]}
    pseudo, anchors = supernode_circuit(circ, g, hier, 1)
    assert anchors.shape == (g.anchors.shape[0], len(pseudo["nodes"]))
    if pseudo["edges"]:  # a circuit compared with itself transfers perfectly at the supernode level too
        assert transfer_coefficient(pseudo, anchors, 3, pseudo, anchors, 3, 0.0)["tau"] == pytest.approx(1.0)

    from hagd.claims_report import _meets

    # the validity checks of the preservation claims
    good = {"chance": 0.0, "metrics": {"preservation": 0.95, "acc_full": 1.0, "acc_circuit": 0.95, "preservation_empty": 0.01}}
    chance_level = {"chance": 0.5, "metrics": {"preservation": 0.96, "acc_full": 0.52, "acc_circuit": 0.50, "preservation_empty": 0.96}}
    free = {"chance": 0.5, "metrics": {"preservation": 0.95, "acc_full": 0.80, "acc_circuit": 0.76, "preservation_empty": 0.94}}
    assert _meets(good, 0.9)
    assert not _meets(chance_level, 0.9)  # raw Eq. 10 met by a coin flip
    assert not _meets(free, 0.9)  # an empty circuit already scores 0.94: the task cannot test the circuit

    ks = key_frequency_stats({"features": [{"fourier_structured": True, "top_frequency": f} for f in (1, 1, 14, 14, 14, 35)]})
    assert ks["structured"] == 6 and ks["share_frequency_ge_2"] == pytest.approx(4 / 6)

    out = build_claims_report(tmp_path, cfg)  # nothing has run: every claim pending, nothing passes
    rows = load_json(out / "claims.json")
    assert {r["#"] for r in rows} >= set(range(1, 16)) - {16, 17}
    assert all(r["Verdict"] != "✅" for r in rows)
    assert sum(r["Verdict"] == PEND for r in rows) >= 12


def test_nodes_to_dict_groups_by_layer():
    d = nodes_to_dict(np.array([0, 0, 1, 2]), np.array([5, 6, 7, 8]), np.array([0, 2, 3]))
    assert {k: v.tolist() for k, v in d.items()} == {0: [5], 1: [7], 2: [8]}


def test_claims_adapter_stamps(cfg, tmp_path):
    """Claims results are tied to the task adapter they were computed with, and the pinned adapter is restored."""
    from types import SimpleNamespace

    from hagd.claims import Claims, file_stamp, stamp_model
    from hagd.config import Cfg, deep_merge
    from hagd.hub import Hub, Stages, content_id

    assert stamp_model("claims/c1/gpt2-small/mod_arith") == "gpt2-small"
    assert stamp_model("claims/c3/orig/gpt2-small/factual_qa") == "gpt2-small"
    assert stamp_model("claims/c5/gpt2-small/pool24") == "gpt2-small"
    assert stamp_model("claims/c4/ablations/mod_arith/full/s0", "pythia-1.4b") == "pythia-1.4b"
    assert stamp_model("claims/c9/gpt2-small/parity/circuit") is None  # trains its own adapter from scratch
    assert stamp_model("claims/c10") is None and stamp_model("gpt2-small/adapter") is None

    rev_dir = tmp_path / "revision"  # the pinned revision's adapter (and an empty transcoder listing)
    rev_dir.mkdir()
    for name, text in (("adapter.json", '{"recipe": 1}'), ("adapter.safetensors", "weights"), ("DONE.json", '{"protocol": 2}')):
        (rev_dir / name).write_text(text)
    main = {"m/adapter/adapter.json": '{"recipe": 2}', "m/adapter/adapter.safetensors": "retrained",
            "m/adapter/DONE.json": '{"protocol": 2}'}  # the Hub's current copy: replaced by a retrain
    pushed, fetched = [], []

    def cid(text, lfs):
        f = tmp_path / "cid.tmp"
        f.write_text(text)
        return content_id(f, "sha256:" if lfs else "git:")

    class FakeHub(Hub):
        def tree(self, rel, revision="main"):
            if not rel.endswith("/adapter"):
                return {}
            if revision == "main":
                return {f: cid(t, f.endswith(".safetensors")) for f, t in main.items()}
            return {f"{rel}/{q.name}": cid(q.read_text(), q.suffix == ".safetensors") for q in rev_dir.iterdir()}

        def fetch_revision(self, rel_file, revision):  # a fresh download (ensure_adapter moves it into place)
            fetched.append(rel_file)
            q = tmp_path / "dl" / rel_file
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text((rev_dir / rel_file.split("/")[-1]).read_text())
            return q

        def push(self, rel, *a, **k):
            pushed.append(rel)
            if rel in main:
                main[rel] = (run / rel).read_text()
            return True

    run = tmp_path / "run"
    hub = FakeHub("x/y", run, "t", enabled=False)
    cl = Claims.__new__(Claims)
    cl.cfg, cl.stages, cl.run_dir = cfg, Stages(run, hub), run
    cl.pipe = SimpleNamespace(hub=hub)
    cl._target, cl._pinned, cl._stale = {}, set(), set()
    ad = run / "m" / "adapter"
    ad.mkdir(parents=True)
    (ad / "adapter.json").write_text('{"recipe": 1}')
    rel = "claims/c1/m/mod_arith"
    cl.save(rel, {"status": "ok"})
    assert cl.done(rel) and cl.stages.result(rel)["adapter_stamp"] == file_stamp(ad / "adapter.json")
    (ad / "adapter.json").write_text('{"recipe": 2}')  # the adapter was replaced: the result is out of date
    assert not cl.done(rel) and cl.load(rel) is None

    # pinned: the local copy is checked by content - here adapter.json was replaced and the weights are missing
    # (a report pulls JSON only) - and fixed from the revision; the Hub's replaced copy is put back
    cl.cfg = Cfg.wrap(deep_merge(cfg.to_dict(), {"claims": {"adapter_revision": "abc123"}}))
    cl.ensure_adapter("m")
    assert (ad / "adapter.json").read_text() == '{"recipe": 1}' and (ad / "adapter.safetensors").read_text() == "weights"
    assert sorted(fetched) == ["m/adapter/DONE.json", "m/adapter/adapter.json", "m/adapter/adapter.safetensors"]
    assert sorted(pushed[-2:]) == ["m/adapter/adapter.json", "m/adapter/adapter.safetensors"] and cl.done(rel)
    assert main["m/adapter/adapter.safetensors"] == "weights"
    n_fetched, n_pushed = len(fetched), len(pushed)
    cl._pinned.clear()
    cl.ensure_adapter("m")  # already the pinned files, locally and on the Hub: nothing to do
    assert len(fetched) == n_fetched and len(pushed) == n_pushed


def test_stage_done_fetches_missing_files_and_c3_redo(cfg, tmp_path):
    """A stage holding DONE.json without its data is completed from the Hub; a 'no circuit' record made while c1
    had failed is redone once c1 exists."""
    from types import SimpleNamespace

    from hagd.claims import Claims
    from hagd.hub import Hub, Stages, content_id

    f = tmp_path / "hello.txt"
    f.write_bytes(b"hello" + bytes([10]))  # "hello" and a newline
    assert content_id(f, "git:") == "git:ce013625030ba8dba906f756967f9e9ca394464a"  # = git hash-object
    assert content_id(f, "sha256:").startswith("sha256:5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03")

    run = tmp_path / "run"
    pulls = []

    class FakeHub(Hub):
        def remote_files(self):
            return {"m/graphs/t/DONE.json", "m/graphs/t/graph.npz"}

        def pull(self, rel):
            pulls.append(rel)
            (run / rel / "graph.npz").write_text("data")
            return True

        def push(self, *a, **k):
            return True

    hub = FakeHub("x/y", run, "t", enabled=False)
    stages = Stages(run, hub)
    (run / "m" / "graphs" / "t").mkdir(parents=True)
    (run / "m" / "graphs" / "t" / "DONE.json").write_text('{"protocol": 2}')  # JSON only, as a report leaves it
    assert stages.done("m/graphs/t") and pulls == ["m/graphs/t"] and (run / "m/graphs/t/graph.npz").exists()
    assert stages.done("m/graphs/t") and pulls == ["m/graphs/t"]  # complete now: nothing more to fetch

    cl = Claims.__new__(Claims)
    cl.cfg, cl.stages, cl.run_dir = cfg, stages, run
    cl.pipe = SimpleNamespace(hub=hub)
    cl._target, cl._pinned, cl._stale = {}, set(), set()
    c3 = "claims/c3/orig/m/mod_arith"
    cl.save(c3, {"status": "no_c1_circuit"}, {"status": "no_c1_circuit"})
    assert cl.done(c3)  # c1 still missing: the record stands
    cl.save("claims/c1/m/mod_arith", {"status": "ok"}, {"status": "ok"})
    assert not cl.done(c3)  # c1 exists now: compare again


def test_grad_accum_matches_full_batch(lm, cfg):
    """Splitting a batch into chunks of whole examples gives the full batch's loss gradient."""
    from hagd.adapt import attach_lora
    from hagd.data.tasks import score_batch

    batch = encode_examples(lm, get_task("ioi", cfg.data).make("train", 6, 0), "multiple_choice", 6, 48)[0]
    parts = batch.split(4)
    assert len(parts) == 4 and sum(p.n_examples for p in parts) == 6
    assert torch.equal(torch.cat([p.labels for p in parts]), batch.labels)
    assert all(p.input_ids.shape[0] == p.n_examples * batch.n_choices for p in parts)
    adapter = attach_lora(lm, 4, 4.0)
    adapter.enabled = True
    assert not any(p.requires_grad for p in adapter.parameters())  # off outside training (attribution memory)
    adapter.trainable(True)
    params = adapter.parameters()
    saved = adapter.state_dict()
    with torch.no_grad():
        for m in adapter.modules.values():
            m.B.normal_(0, 0.02)

    def grads(chunks):
        for p in params:
            p.grad = None
        for part in chunks:
            (score_batch(lm.logits(part.input_ids, part.attention_mask), part)["loss"].sum() / batch.n_examples).backward()
        return [p.grad.detach().clone() for p in params]

    try:
        whole, split = grads([batch]), grads(parts)
        assert all(torch.allclose(a, b, atol=1e-5, rtol=1e-4) for a, b in zip(whole, split))
    finally:
        for p in params:
            p.grad = None
        adapter.load_state_dict(saved)
        adapter.trainable(False)
        adapter.enabled = False


def test_node_attribution_splits_a_batch_that_runs_out_of_memory(lm, tc, cfg, monkeypatch):
    """A batch too large for memory is attributed in halves, with the same result."""
    _, batches = _batches(lm, cfg, "ioi", n=16)  # multiple choice: an example's choices must stay together
    fm = FeatureModel(lm, tc)
    whole = attribute_nodes(fm, batches)
    real_run, sizes = lm.run, []

    def run(input_ids, *a, **k):
        sizes.append(input_ids.shape[0])
        if input_ids.shape[0] > 8:  # "memory" holds 8 sequences = 4 two-choice examples
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
        return real_run(input_ids, *a, **k)

    monkeypatch.setattr(lm, "run", run)
    split = attribute_nodes(fm, batches)
    assert max(sizes) == 16 and any(s <= 8 for s in sizes)  # tried whole batches, then halves
    assert split.n_examples == whole.n_examples == 16
    for a, b in zip(whole.attr_abs + whole.ie, split.attr_abs + split.ie):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


# ------------------------------------------------------------------ HAGD v2: learned gates


def test_soft_intervention_matches_restrict_at_0_1_weights(lm, tc, cfg):
    from hagd.replacement import SoftIntervention

    _, batches = _batches(lm, cfg)
    fm = FeatureModel(lm, tc)
    g, na = build_graph(fm, batches, cfg.attribution, "tiny", "mod_arith")
    b = batches[0].to(lm.device)
    rng = np.random.default_rng(0)
    cand = rng.permutation(g.n)[: max(4, g.n // 2)]
    keep = cand[: len(cand) // 2]
    idx = [torch.as_tensor(g.node_feat[cand[g.node_layer[cand] == li]]) for li in range(fm.n_layers)]
    w = [torch.as_tensor(np.isin(cand[g.node_layer[cand] == li], keep).astype(np.float32)) for li in range(fm.n_layers)]
    with torch.no_grad():
        soft = fm.forward(b, SoftIntervention(fm, na.stats, idx, w))
        hard = fm.forward(b, fm.intervention(na.stats, nodes_to_dict(g.node_layer, g.node_feat, keep), mode="restrict"))
        empty_soft = fm.forward(b, SoftIntervention(fm, na.stats, idx, [torch.zeros_like(x) for x in w]))
        empty = fm.forward(b, fm.intervention(na.stats, {}, mode="restrict"))
    assert torch.allclose(soft, hard, atol=1e-4) and torch.allclose(empty_soft, empty, atol=1e-4)

    # differentiable in the weights
    wg = [x.clone().requires_grad_(True) for x in w]
    from hagd.data.tasks import score_batch

    score_batch(fm.forward(b, SoftIntervention(fm, na.stats, idx, wg)), b)["loss"].mean().backward()
    assert any(x.grad is not None and float(x.grad.abs().sum()) > 0 for x in wg)


def test_gate_helpers():
    from hagd.masks import Gates, combine, size_schedule

    assert size_schedule(100, 8, 0.7) == [70, 49, 34, 23, 16, 11, 8]
    assert size_schedule(6, 8, 0.7) == []
    g = Gates(torch.linspace(3, -3, 50))
    w = g.weights(g.noise())
    assert w.min() >= 0 and w.max() <= 1
    assert 30 < float(g.expected_size()) < 45  # ~73% start open: the stretch shifts P(open) by ~1.6 logits
    # two runs agree on 0 and 1; candidate 2 is in both top-3, candidate 3 only in one
    orders = [np.array([0, 1, 2, 3, 4]), np.array([1, 0, 3, 2, 4]), np.array([0, 1, 2, 4, 3])]
    assert sorted(combine(orders, 3).tolist()) == [0, 1, 2]
    assert combine(orders[:1], 2).tolist() == [0, 1]


def test_mask_prune_end_to_end(lm, tc, cfg):
    from hagd.config import Cfg, deep_merge
    from hagd.extract import TaskData, make_criterion, make_evaluator
    from hagd.masks import mask_prune
    from hagd.search import FlatRanking

    task, batches = _batches(lm, cfg, n=24)
    _, val = _batches(lm, cfg, split="val", n=16)
    _, train = _batches(lm, cfg, split="train", n=16)
    fm = FeatureModel(lm, tc)
    g, na = build_graph(fm, batches, cfg.attribution, "tiny", "mod_arith")
    data = TaskData(task, batches, val, val, train=train)
    data.ensure_refs(fm)
    c = Cfg.wrap(deep_merge(cfg.to_dict(), {"masks": {"steps_per_stage": 3, "bootstrap": 2, "min_candidates": 8,
                                                       "candidate_factor": 2.0, "t_min": 2, "patience": 2}}))
    evaluate = make_evaluator(fm, na.stats, g, val, c.validation)
    crit = make_criterion(data, evaluate, c)
    order = np.asarray(FlatRanking(g.node_attr_abs).take(g.n), dtype=np.int64)
    prefix = min(g.n, 6)
    # every size passes: the smallest schedule point is chosen
    nodes, info = mask_prune(fm, g, na.stats, order, prefix, train, evaluate, crit, -1e9, c.masks, c.validation, 0)
    assert info["source"] == "gates" and len(nodes) == min(info["sizes"]) and set(nodes) <= set(order[:info["candidates"]])
    assert info["bootstrap"] == 2 and len(info["trace"]) == len(info["sizes"])
    assert all(np.isfinite(t["train_kl"]) for t in info["trace"])
    # nothing passes: the best-scoring set seen, and training stops after `patience` misses
    nodes2, info2 = mask_prune(fm, g, na.stats, order, prefix, train, evaluate, crit, 1e9, c.masks, c.validation, 0)
    assert info2["source"] == "best_unreached" and len(info2["trace"]) == 2 and len(nodes2) > 0


# ------------------------------------------------------------------ sparse-to-sparse transcoders (c13)


def test_s2s_correspondence_and_finetune(lm, tc, cfg):
    import copy as _copy

    from hagd.config import Cfg, deep_merge
    from hagd.s2s import _layer_loss, code_consistency, correspondence, s2s_finetune

    cor = correspondence(tc, chunk=7)
    n_pairs = len(tc.layers) - 1
    assert len(cor["top5_ratio"]) == len(cor["effective_rank"]) == n_pairs
    assert all(0 < x <= 1 + 1e-6 for x in cor["top5_ratio"]) and all(1 <= x <= tc.m + 1e-6 for x in cor["effective_rank"])

    def stream():
        g = torch.Generator().manual_seed(0)
        while True:
            ids = torch.randint(3, 120, (4, 16), generator=g)
            ids[:, 0] = 1
            yield ids

    # the S2S loss of layer t reaches layer t's dictionary only
    work = _copy.deepcopy(tc)
    for p in work.parameters():
        p.requires_grad_(False)
    for p in (work.W_enc[0], work.b_enc[0], work.W_dec[0]):
        p.requires_grad_(True)
    loss, st = _layer_loss(lm, work, next(stream()), 0, work.k, 1.0, 1.0)
    loss.backward()
    assert np.isfinite(st["s2s"]) and np.isfinite(st["recon"]) and work.W_dec[0].grad is not None
    assert work.W_dec[1].grad is None

    before = [w.detach().clone() for w in tc.W_dec]
    c = Cfg.wrap(deep_merge(cfg.to_dict(), {"s2s": {"steps_per_layer": 3, "batch_seqs": 4}}))
    done_calls = []
    tc2, state = s2s_finetune(lm, tc, c, 0, None, lambda t, s: done_calls.append(list(s["done"])), ids_stream=stream())
    assert state["complete"] and state["done"] == list(reversed(range(len(tc.layers))))  # last layer first
    assert len(done_calls) == len(tc.layers) and len(state["history"]) == len(tc.layers)
    assert all(torch.equal(a, w.detach()) for a, w in zip(before, tc.W_dec))  # the original is untouched
    assert any(not torch.equal(a, w.detach()) for a, w in zip(before, tc2.W_dec))
    assert all(torch.allclose(w.norm(dim=0), torch.ones(tc2.m), atol=1e-4) for w in tc2.W_dec)  # unit decoder columns
    cc = code_consistency(lm, tc2, c, 0, n_batches=2, ids_stream=stream())
    assert len(cc["code_r2"]) == n_pairs and len(cc["fvu_standardised"]) == len(tc.layers)


# ------------------------------------------------------------------ canonical ACDC (c15)


def test_edge_gpt2_matches_model_and_patches_edges(lm, cfg):
    from hagd.baselines.acdc_canonical import EdgeGPT2

    net = EdgeGPT2(lm)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(3, 120, (3, 12), generator=g)
    ids[:, 0] = 1
    cor = torch.randint(3, 120, (3, 12), generator=g)
    cor[:, 0] = 1
    with torch.no_grad():
        ref, ref_cor = lm.logits(ids), lm.logits(cor)
        assert torch.allclose(net.run(ids), ref, atol=1e-4)
        _, outs = net.run(cor, keep_outputs=True)
        full = net.full_mask()
        assert torch.allclose(net.run(ids, full, outs), ref, atol=1e-4)  # every edge present = the clean model
        none = [torch.zeros_like(m) for m in full]
        assert torch.allclose(net.run(ids, none, outs), ref_cor, atol=1e-4)  # no edge = the corrupted run
        one = [m.clone() for m in full]
        one[-1][0] = False  # embedding -> logits patched: only the direct path changes
        assert not torch.allclose(net.run(ids, one, outs), ref, atol=1e-6)
    assert net.n_up[-1] == net.n_send and len(net.receivers) == net.L * (3 * net.H + 1) + 1


def test_canonical_acdc_extremes_and_pairs(lm, cfg):
    from hagd.baselines.acdc_canonical import EdgeGPT2, _Batches, acdc, pair_batches, resample_pairs

    task = get_task("mod_arith", cfg.data)
    exs = task.make("discover", 16, 0)
    pairs = resample_pairs(lm, exs, 0)
    assert pairs and all(a is not b for a, b in pairs)
    net = EdgeGPT2(lm)
    data = _Batches(net, pair_batches(lm, pairs, task.kind, 8, 48))
    keep_all, info_all = acdc(net, data, -1.0)  # nothing is ever good enough to remove
    assert info_all["edges"] == info_all["edges_total"] and info_all["kl"] == pytest.approx(0.0, abs=1e-6)
    drop_all, info_none = acdc(net, data, 1e9)  # everything goes
    assert info_none["edges"] == 0 and info_none["n_nodes"] == 0
    assert data.accuracy(net, keep_all) == pytest.approx(data.full_accuracy())


def test_mask_prune_with_gradient_checkpointing(cfg):
    """Gate training with gradient checkpointing on a Llama-architecture model with its task adapter on (as Llama-70B
    on modular arithmetic): the blocks are recomputed during backward and must see the same adapter state and hooks.
    The first v2 run switched the adapter off before backward: '35 vs 21 tensors saved' (7 LoRA maps x 2)."""
    from transformers import LlamaConfig, LlamaForCausalLM

    from conftest import _CharTokenizer
    from hagd.config import Cfg, deep_merge
    from hagd.extract import TaskData, make_criterion, make_evaluator
    from hagd.masks import mask_prune
    from hagd.models import LM, transcoder_layers
    from hagd.search import FlatRanking
    from hagd.transcoder import CrossLayerTranscoder

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                                         num_key_value_heads=4, vocab_size=128, max_position_embeddings=96,
                                         bos_token_id=1, eos_token_id=2))
    llm = LM(model, _CharTokenizer(), key="tiny-llama")
    tcl = CrossLayerTranscoder(transcoder_layers(llm.n_layers, 2), llm.d_model, expansion=4, k=8, pred_rank=16)
    ids = torch.randint(3, 120, (16, 24))
    ids[:, 0] = 1
    tcl.fit_normalization([h.reshape(-1, llm.d_model) for h in llm.hidden_states(ids, None, tcl.layers)])
    tcl.eval()
    tcl.requires_grad_(False)
    from hagd.adapt import attach_lora

    attach_lora(llm, 4, 4.0)
    task, batches = _batches(llm, cfg, n=16)
    _, val = _batches(llm, cfg, split="val", n=8)
    _, train = _batches(llm, cfg, split="train", n=8)
    fm = FeatureModel(llm, tcl, adapter_on=True)
    g, na = build_graph(fm, batches, cfg.attribution, "tiny-llama", "mod_arith")
    data = TaskData(task, batches, val, val, train=train)
    data.ensure_refs(fm)
    c = Cfg.wrap(deep_merge(cfg.to_dict(), {"masks": {"steps_per_stage": 2, "bootstrap": 1, "min_candidates": 8, "t_min": 4,
                                                       "gradient_checkpointing": True}}))
    evaluate = make_evaluator(fm, na.stats, g, val, c.validation)
    crit = make_criterion(data, evaluate, c)
    order = np.asarray(FlatRanking(g.node_attr_abs).take(g.n), dtype=np.int64)
    nodes, info = mask_prune(fm, g, na.stats, order, min(g.n, 6), train, evaluate, crit, -1e9, c.masks, c.validation, 0)
    assert len(nodes) > 0 and not llm.model.training


def test_report_fallback_chain(tmp_path):
    """v3 reads its own root, then v2, then v1 (v2 took c5/c6/c8/c10 from v1)."""
    import hagd.claims_report as R

    for root in ("claims", "claims_v2"):
        (tmp_path / root / "c5" / "m").mkdir(parents=True)
    (tmp_path / "claims" / "c5" / "m" / "DONE.json").write_text('{"protocol": 2}')
    (tmp_path / "claims" / "c5" / "m" / "result.json").write_text('{"v": 1}')
    (tmp_path / "claims_v2" / "c1").mkdir(parents=True)
    (tmp_path / "claims_v2" / "c1" / "DONE.json").write_text('{"protocol": 2}')
    (tmp_path / "claims_v2" / "c1" / "result.json").write_text('{"v": 2}')
    R._ROOT, R._FALLBACK, R._FALLBACK_ROOT = "claims_v3", ("c5", "c1"), "claims_v2"
    try:
        assert R._load(tmp_path, "claims/c5/m") == {"v": 1}  # two levels down
        assert R._load(tmp_path, "claims/c1") == {"v": 2}  # one level down
    finally:
        R._ROOT, R._FALLBACK, R._FALLBACK_ROOT = "claims", (), "claims"
