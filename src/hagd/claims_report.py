"""Claim-by-claim verdicts for the claims experiments (``hagd.claims``).

Every rule below was fixed before the experiments ran and is applied mechanically to the stored
results; a claim without the data it needs is reported as "pending", never as passed.  The table
shows, for each of the 19 claims: the paper's value, the main replication's value, the claims
experiments' value and the verdict, with the rule that produced it.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import paper_reference as P
from .config import MODEL_REGISTRY, for_model
from .hub import PROTOCOL
from .utils import load_json, save_json

OK, PART, NO, PEND, NA = "✅", "⚠️", "❌", "⏳ pending", "— not testable"
# the wording of a replication claims table
STATUS = {OK: "Supported", PART: "Partially supported / inconclusive", NO: "Not supported", PEND: "Pending",
          NA: "Not testable"}
TASK_ORDER = ["mod_arith", "factual_qa", "winogrande", "hellaswag", "sorting", "parity"]
LANG = ["winogrande", "hellaswag", "factual_qa"]


# ---------------------------------------------------------------------------- loading
def _done(d: Path) -> bool:
    p = d / "DONE.json"
    return p.exists() and load_json(p).get("protocol") == PROTOCOL


# Set by build_claims_report: rel -> whether a finished claims result is still current (e.g. made with the
# task adapter the main run used).  Results that are not are left out, exactly as if they were missing.
_CURRENT = None
# Set by build_claims_report: the result root ("claims" for v1, e.g. "claims_v2"), and the experiments that root
# does not re-run, whose results come from "claims" (they do not depend on the method version).
_ROOT, _FALLBACK, _FALLBACK_ROOT = "claims", (), "claims"


def _load(run_dir: Path, rel: str, name: str = "result.json"):
    if rel.startswith("claims/") and _ROOT != "claims":
        own = _ROOT + rel[len("claims"):]
        if rel.split("/")[1] in _FALLBACK and not _done(run_dir / own):
            # the fallback root, then v1: v2 itself took some experiments (c5, c6, c8, c10) from v1
            rel = next((r + rel[len("claims"):] for r in (_FALLBACK_ROOT, "claims") if _done(run_dir / (r + rel[len("claims"):]))),
                       _FALLBACK_ROOT + rel[len("claims"):])
        else:
            rel = own
    d = run_dir / rel
    if _CURRENT is not None and rel.startswith("claims") and _done(d) and not _CURRENT(rel):
        return None
    return load_json(d / name) if _done(d) and (d / name).exists() else None


def _models(cfg) -> list[str]:
    return list(cfg.models)


def _tasks(cfg, key: str) -> list[str]:
    own = list(for_model(cfg, key).tasks)
    return [t for t in TASK_ORDER if t in own] + [t for t in own if t not in TASK_ORDER]


def _above(acc, chance) -> bool:
    return acc is not None and acc >= (chance or 0.0) + 0.1 * (1 - (chance or 0.0))


def _phi(rec):
    return None if not rec else rec.get("metrics", {}).get("preservation")


def _phi_cc(rec):
    """Eq. 10 on accuracy above chance (equals Eq. 10 when chance is ~0)."""
    if not rec or "metrics" not in rec:
        return None
    m, ch = rec["metrics"], rec.get("chance", 0.0) or 0.0
    gap = (m.get("acc_full") or 0.0) - ch
    return (m.get("acc_circuit", 0.0) - ch) / gap if gap > 1e-9 else None


def _empty_cc(rec):
    """Above-chance preservation of the EMPTY circuit under the same protocol (what any circuit gets for free)."""
    if not rec or "metrics" not in rec:
        return None
    m, ch = rec["metrics"], rec.get("chance", 0.0) or 0.0
    pe, full = m.get("preservation_empty"), m.get("acc_full") or 0.0
    gap = full - ch
    return (pe * full - ch) / gap if (pe is not None and gap > 1e-9) else None


def _informative(rec, bar: float) -> bool:
    """The task can test a circuit only if an empty circuit fails the bar: on factual QA an empty circuit keeps
    0.71-0.85 of raw Eq. 10 (information reaches the answer through attention and the transcoder residual)."""
    e = _empty_cc(rec)
    return e is not None and e < bar


def _meets(rec, bar: float) -> bool:
    """A circuit meets a preservation bar only if it does so on raw Eq. 10 (the paper's number) AND above chance
    (on 2-/4-way tasks raw Eq. 10 can be met by chance-level accuracy), on a task where an empty circuit fails it."""
    p, pc = _phi(rec), _phi_cc(rec)
    return p is not None and pc is not None and p >= bar and pc >= bar and _informative(rec, bar)


def _f(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def _rng(vals, nd: int = 2, pct: bool = False) -> str:
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return "—"
    if pct:
        return f"{100 * min(vals):.0f}–{100 * max(vals):.0f}%"
    return f"{min(vals):,.{nd}f}–{max(vals):,.{nd}f}" if nd else f"{int(min(vals)):,}–{int(max(vals)):,}"


def _paired_ci(a: np.ndarray, b: np.ndarray, full: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% CI of phi(a) - phi(b) (paired over test examples; phi = acc / full acc)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    fa = np.maximum(full[idx].mean(1), 1e-12)
    d = a[idx].mean(1) / fa - b[idx].mean(1) / fa
    fm = max(full.mean(), 1e-12)
    return float(a.mean() / fm - b.mean() / fm), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ---------------------------------------------------------------------------- collection
def collect(run_dir: Path, cfg) -> dict:
    D: dict = {"c1": {}, "orig": {}, "c3": {}, "c5_probe": {}, "c5_sweep": {}, "c9": {}, "c11": {}, "c12": {}, "c12_fourier": {},
               "orig_fourier": {}, "fvu": {}, "fvu_c8": {}, "ablations": {}, "orig_ablations": {}}
    for key in _models(cfg):
        for task in _tasks(cfg, key):
            D["c1"][(key, task)] = _load(run_dir, f"claims/c1/{key}/{task}")
            for name in ("hierarchical", "attribution_patching", "acdc", "exhaustive", "sparse_probing"):
                D["orig"][(key, task, name)] = _load(run_dir, f"{key}/circuits/{task}/{name}", "circuit.json")
            for tag in ("orig", "loo"):
                D["c3"][(tag, key, task)] = _load(run_dir, f"claims/c3/{tag}/{key}/{task}")
            for exp in ("c9", "c11", "c12"):
                rec = _load(run_dir, f"claims/{exp}/{key}/{task}/circuit")
                if rec is not None:
                    D[exp][(key, task)] = rec
            fr = _load(run_dir, f"claims/c12/{key}/{task}/fourier")
            if fr is not None:
                D["c12_fourier"][key] = fr
        D["c5_probe"][key] = _load(run_dir, f"claims/c5/{key}/probe")
        for p in for_model(cfg, key).claims.acdc_pools:
            r = _load(run_dir, f"claims/c5/{key}/pool{int(p)}")
            if r is not None:
                D["c5_sweep"].setdefault(key, {})[int(p)] = r
        ev = _load(run_dir, f"{key}/transcoder", "eval.json")
        if ev:
            D["fvu"][key] = ev["mean_fvu"]
        ev8 = _load(run_dir, f"claims/c8/{key}/transcoder", "eval.json")
        if ev8:
            D["fvu_c8"][key] = ev8["mean_fvu"]
        fo = _load(run_dir, f"{key}/analysis/fourier", "fourier.json")
        if fo:
            D["orig_fourier"][key] = fo
    D["c6"] = {k: _load(run_dir, f"claims/c6/{k}") for k in _models(cfg)}
    D["c7"] = _load(run_dir, "claims/c7")
    D["c10"] = _load(run_dir, "claims/c10")
    D["orig_complexity"] = _load(run_dir, "analysis/complexity", "complexity.json")
    D["orig_transfer"] = _load(run_dir, "analysis/transfer", "transfer.json")
    c = cfg.claims
    am = c.ablation_model
    for task in c.ablation_tasks:
        for v in for_model(cfg, am).ablations.configs:
            for s in range(int(c.ablation_seeds)):
                r = _load(run_dir, f"claims/c4/ablations/{task}/{v}/s{s}")
                if r is not None:
                    D["ablations"].setdefault((task, v), []).append(r)
            name = "hierarchical" if v == "full" else f"ablation_{v}"
            D["orig_ablations"][(task, v)] = _load(run_dir, f"{am}/circuits/{task}/{name}", "circuit.json")
    # C13 (method extension): sparse-to-sparse transcoders and the circuits built with them
    D["c13_tc"], D["c13"], D["c14"], D["c15"] = {}, {}, {}, {}
    for key in _models(cfg):
        for task in _tasks(cfg, key):
            D["c14"][(key, task)] = _load(run_dir, f"claims/c14/{key}/{task}")
    for key in (cfg.claims.get("acdc_canonical_models") or []):
        for task in ("ioi", "mod_arith"):
            rs = [_load(run_dir, f"claims/c15/{key}/{task}/{name}") for tau in (cfg.claims.get("acdc_canonical_taus") or [])
                  for name in (f"tau{tau}", f"mean_tau{tau}")]
            D["c15"][(key, task)] = [r for r in rs if r and r.get("status") == "ok"]
    D["c16"] = {k: _load(run_dir, f"claims/c16/{k}/mod_arith") for k in _models(cfg)}
    for key in (cfg.claims.get("s2s_models") or []):
        D["c13_tc"][key] = _load(run_dir, f"claims/c13/{key}/transcoder", "eval.json")
        for task in (cfg.claims.get("s2s_tasks") or []):
            D["c13"][(key, task)] = _load(run_dir, f"claims/c13/{key}/{task}")
    return D


# ---------------------------------------------------------------------------- the 19 claims
def verdicts(D: dict, cfg) -> list[dict]:
    rows = []
    add = lambda n, claim, paper, orig, ours, verdict, rule: rows.append(  # noqa: E731
        {"#": n, "Claim": claim, "Paper": paper, "Main run": orig, "Claims run": ours, "Verdict": verdict,
         "Status": STATUS.get(verdict, verdict), "Rule": rule})
    models = _models(cfg)
    params = {k: MODEL_REGISTRY[k].params for k in models}

    c1 = {k: v for k, v in D["c1"].items() if v and v.get("status") == "ok"}
    c1_mod = {k: c1[(k, "mod_arith")] for k in models if (k, "mod_arith") in c1}
    orig_h = {(k, t): D["orig"].get((k, t, "hierarchical")) for k in models for t in _tasks(cfg, k)}
    orig_mod = {k: orig_h[(k, "mod_arith")] for k in models if orig_h.get((k, "mod_arith"))}

    # 1 -- Theorem 1 bound
    c10, oc = D["c10"], D["orig_complexity"]
    if c10:
        v = OK if c10["max_ratio_to_bound"] <= 1.0 else NO
        add(1, "Theorem 1: search cost O(n² log n) (vs O(2ⁿ))", "O(n² log n)",
            f"synthetic: exponent {_f(oc and oc.get('exponent_hierarchical'))}",
            f"{len(c10['rows'])} real graphs: exponent {_f(c10['exponent_hierarchical'])}, decisions {_f(c10['exponent_decisions'])}, "
            f"≤ {_f(c10['max_ratio_to_bound'], 3)} × bound, depth {_f(c10['depth_over_log_b_n'])}·log_b n",
            v, "✅ if counted operations never exceed n² log n on the real attribution graphs")
    else:
        add(1, "Theorem 1: search cost O(n² log n)", "O(n² log n)", "synthetic: exponent 1.93", "—", PEND, "c10")

    # 2 -- the hierarchy makes extraction faster
    abl = D["ablations"]
    def mean_time(task, v):
        rs = abl.get((task, v)) or []
        return float(np.mean([r["wall_seconds"] for r in rs])) if rs else None
    ratios = [mean_time(t, "no_hierarchy") / mean_time(t, "full") for t in cfg.claims.ablation_tasks
              if mean_time(t, "full") and mean_time(t, "no_hierarchy")]
    ex = D["c6"].get("gpt2-small")
    speed = None
    if ex and (("gpt2-small", "mod_arith") in c1):
        speed = ex["seconds"]["total"] / max(c1[("gpt2-small", "mod_arith")]["seconds"]["total"], 1e-9)
    if ratios:
        r = float(np.mean(ratios))
        add(2, "The hierarchy makes extraction faster", "Table V: no-hierarchy 0.3× (text: hierarchy is the efficiency source)",
            "no-hierarchy 0.99×", f"no-hierarchy {r:.2f}× the full time" + (f"; HAGD {speed:.0f}× faster than exhaustive search" if speed else ""),
            OK if r > 1.05 else NO, "✅ if extraction without the hierarchy takes > 1.05× the full framework's time (c4)")
    else:
        add(2, "The hierarchy makes extraction faster", "0.3× (Table V)", "0.99×",
            f"HAGD {speed:.0f}× faster than exhaustive" if speed else "—", PEND, "c4 ablations")

    # 3 -- mod-arith preservation 82-97%
    ph = [_phi(r) for r in c1_mod.values()]
    add(3, "Mod. arithmetic preservation", "82–97%; 91% ± 2.3%", _rng([_phi(r) for r in orig_mod.values()], pct=True),
        _rng(ph, pct=True) + (f"; mean {100 * np.mean(ph):.0f}%" if ph else ""),
        PEND if not ph else (OK if min(ph) >= 0.82 else NO), "✅ if every model's held-out φ ≥ 0.82")

    # 4 -- circuit size 49-347.  With c16 (v3): the best circuit within 347 nodes per model, chosen on validation,
    # judged on test - the claim as stated (49-347 nodes at 82-97% preservation).
    c16 = {k: r for k, r in D.get("c16", {}).items() if r and r.get("status") == "ok"}
    if c16 and len(c16) == len(c1_mod):
        ok16 = {k: r.get("chosen") and r["chosen"]["test_phi"] >= 0.82 and r["chosen"]["test_phi_cc"] >= 0.82
                and r["empty_phi_cc"] < 0.82 for k, r in c16.items()}
        v = OK if all(ok16.values()) else (PART if any(ok16.values()) else NO)
        ours = "; ".join(f"{k}: {r['chosen']['size']} nodes, φ {r['chosen']['test_phi']:.2f}" if r.get("chosen")
                         else f"{k}: none ≤ 347" for k, r in c16.items())
        add(4, "Mod. arithmetic circuit size", "49–347 nodes", "367–3,708", ours, v,
            "v3: ✅ if every model's best circuit with ≤ 347 nodes (chosen on validation) has test φ ≥ 0.82 (raw and above "
            "chance, empty circuit below); ⚠️ if some")
        sizes = []
    else:
        sizes = [r["metrics"]["nodes"] for r in c1_mod.values()]
    working = [r["metrics"]["nodes"] for r in c1_mod.values() if _meets(r, 0.82)]
    if c16 and len(c16) == len(c1_mod):
        pass
    elif sizes:
        if len(working) == len(sizes):
            v = OK if max(sizes) <= 347 else (PART if np.median(sizes) <= 347 else NO)
        else:  # a small circuit that does not preserve the behaviour does not count
            v = PART if working and max(working) <= 347 else NO
        add(4, "Mod. arithmetic circuit size", "49–347 nodes", _rng([len(r["nodes"]) for r in orig_mod.values()], nd=0),
            _rng(sizes, nd=0) + f" (median {int(np.median(sizes))}; {len(working)}/{len(sizes)} circuits with φ ≥ 0.82)", v,
            "✅ if every model's circuit has ≤ 347 nodes and φ ≥ 0.82 (raw and above chance); ⚠️ if only some")
    else:
        add(4, "Mod. arithmetic circuit size", "49–347 nodes", "367–3,708", "—", PEND, "c1")

    # 5 -- circuit size grows sublinearly with model size
    def growth(recs: dict, count):
        ks = [k for k in recs if recs[k]]
        if len(ks) < 3:
            return None
        x, y = np.log([params[k] for k in ks]), np.log([max(count(recs[k]), 1) for k in ks])
        slope = float(np.polyfit(x, y, 1)[0])
        rho = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
        return slope, rho
    g_new = growth(c1_mod, lambda r: r["metrics"]["nodes"])
    g_old = growth(orig_mod, lambda r: len(r["nodes"]))
    if g_new:
        s, rho = g_new
        v = OK if (rho > 0 and s < 1) else (PART if s < 1 else NO)
        add(5, "Circuit size grows sublinearly with model size", "49 → 347 (increasing, sublinear)",
            f"slope {_f(g_old[0])}, ρ {_f(g_old[1])}" if g_old else "—", f"log-log slope {s:.2f}, Spearman ρ {rho:.2f}", v,
            "✅ if size rises with model size (ρ > 0) more slowly than parameters (slope < 1)")
    else:
        add(5, "Circuit size grows sublinearly with model size", "increasing", "no trend", "—", PEND, "c1")

    # 6 -- language-task preservation 74-88%
    lang_recs = [r for (k, t), r in c1.items() if t in LANG and _above(r["metrics"].get("acc_full"), r.get("chance"))]
    lang_recs += [r for (k, t), r in D["c11"].items() if r.get("status") == "ok"]
    lang_new = [_phi(r) for r in lang_recs]
    lang_old = [_phi(r) for (k, t), r in orig_h.items() if r and t in LANG and _above(r["metrics"].get("acc_full"), r.get("chance"))]
    if lang_new:
        met = [_meets(r, 0.74) for r in lang_recs]
        uninf = sum(not _informative(r, 0.74) for r in lang_recs)
        v = OK if all(met) else (PART if np.mean(met) >= 0.5 else NO)
        add(6, "Language-task preservation", "74–88%", _rng(lang_old, pct=True),
            _rng(lang_new, pct=True) + f" raw; above chance {_rng([_phi_cc(r) for r in lang_recs], pct=True)}; "
            f"{sum(met)}/{len(lang_recs)} meet 0.74, {uninf} on tasks an empty circuit already passes",
            v, "✅ if every above-chance language circuit has φ ≥ 0.74 raw and above chance, where an empty circuit "
               "does not; ⚠️ if at least half do")
    else:
        add(6, "Language-task preservation", "74–88%", _rng(lang_old, pct=True), "—", PEND, "c1 / c11")

    # 7 -- GPT-2 Large WinoGrande 0.86, HellaSwag 0.79
    targets = {"winogrande": 0.86, "hellaswag": 0.79}
    parts, verdict7 = [], []
    for task, target in targets.items():
        rec = D["c11"].get(("gpt2-large", task))
        if rec is None:
            verdict7.append(PEND)
            continue
        if rec.get("status") != "ok":  # even the adapted model stays at chance: preservation is undefined
            parts.append(f"{task}: adapted model still at chance ({_f(rec.get('acc_full'))})")
            verdict7.append(NA)
            continue
        acc, phi = rec["metrics"].get("acc_full"), _phi(rec)
        parts.append(f"{task}: model {acc:.2f}, φ {phi:.2f} (above chance {_f(_phi_cc(rec))})")
        verdict7.append(OK if _meets(rec, target) else (PART if _meets(rec, 0.74) else NO))
    if PEND in verdict7:
        v7 = PEND
    elif all(x == OK for x in verdict7):
        v7 = OK
    elif NA in verdict7:
        v7 = NA
    else:
        v7 = PART if all(x in (OK, PART) for x in verdict7) else NO
    add(7, "GPT-2 Large: WinoGrande 0.86, HellaSwag 0.79", "0.86 / 0.79", "model at chance (0.52 / 0.37)",
        "; ".join(parts) if parts else "—", v7,
        "c11: task adapters make the model competent; ✅ if φ ≥ the paper's value on both (⚠️ if ≥ 0.74)")

    # 8 -- sufficiency phi > 0.9
    allc = [r for r in c1.values() if _above(r["metrics"].get("acc_full"), r.get("chance"))]
    allc += [r for d in ("c9", "c11", "c12") for r in D[d].values() if r.get("status") == "ok"]
    old_all = [r for r in orig_h.values() if r and r.get("nodes") and _above(r["metrics"].get("acc_full"), r.get("chance"))]
    if allc:
        frac = float(np.mean([_meets(r, 0.9) for r in allc]))
        old = float(np.mean([_phi(r) > 0.9 for r in old_all])) if old_all else None
        add(8, "Circuits are sufficient (φ > 0.9)", "implied for all", f"{100 * old:.0f}% of circuits" if old is not None else "—",
            f"{100 * frac:.0f}% of {len(allc)} circuits", OK if frac >= 0.8 else (PART if frac >= 0.5 else NO),
            "✅ if ≥ 80% of above-chance circuits have held-out φ ≥ 0.9, raw and above chance, on a task an empty "
            "circuit fails; ⚠️ if ≥ 50%")
    else:
        add(8, "Circuits are sufficient (φ > 0.9)", "implied", "41%", "—", PEND, "c1")

    # 9 -- parity and sorting circuits
    ps = [(k, t, r) for (k, t), r in c1.items() if t in ("parity", "sorting") and _above(r["metrics"].get("acc_full"), r.get("chance"))]
    ps += [(k, "parity", r) for (k, t), r in D["c9"].items() if r.get("status") == "ok"]
    gpt2_parity = [k for (k, t), r in D["c9"].items() if r.get("status") == "ok"]
    if ps:
        vals = [_phi(r) for _, _, r in ps]
        met = [_meets(r, 0.82) for _, _, r in ps]
        v = OK if (all(met) and gpt2_parity) else (PART if np.mean(met) >= 0.5 else NO)
        add(9, "Parity and sorting circuits", "described (no numbers)", "parity at chance on GPT-2; sorting misses θ on GPT-2 M/L",
            f"φ {_rng(vals, pct=True)} over {len(vals)} circuits; GPT-2 parity learned: {', '.join(gpt2_parity) or 'none'}", v,
            "✅ if every parity/sorting circuit has φ ≥ 0.82 (the paper's algorithmic range; raw, above chance, and "
            "where an empty circuit fails) and GPT-2 learns parity; ⚠️ if at least half do")
    else:
        add(9, "Parity and sorting circuits", "described", "partial", "—", PEND, "c1 / c9")

    # 10 -- transfer tau 0.38-0.82
    c7, ot = D["c7"], D["orig_transfer"] or []
    old_tau = [r["tau"] for r in ot if r.get("tau") is not None and not (isinstance(r["tau"], float) and math.isnan(r["tau"]))]
    if c7 and c7["rows"]:
        t11 = [r["tau_eq11"] for r in c7["rows"] if r["tau_eq11"] == r["tau_eq11"]]
        tc = [r["tau_core"] for r in c7["rows"] if r["tau_core"] == r["tau_core"]]
        tsn = [r["tau_supernode"] for r in c7["rows"] if r["tau_supernode"] == r["tau_supernode"]]
        med = float(np.median(t11)) if t11 else float("nan")
        best_variant = max([np.median(x) for x in (tc, tsn) if x] or [float("nan")])
        v = OK if med >= 0.38 else (PART if (t11 and max(t11) >= 0.38) or best_variant >= 0.38 else NO)
        add(10, "Cross-architecture transfer τ (Eq. 11)", "0.38–0.82", _rng(old_tau),
            f"Eq. 11 {_rng(t11)} (median {_f(med)}); variants: core-{c7['rows'][0]['core_k']} {_rng(tc)}, supernode {_rng(tsn)}", v,
            "✅ if the median Eq. 11 τ ≥ 0.38; ⚠️ if any pair, or a labelled variant's median, reaches 0.38")
    else:
        add(10, "Cross-architecture transfer τ (Eq. 11)", "0.38–0.82", _rng(old_tau), "—", PEND, "c7")

    # 11 -- attribution patching 0.08 below HAGD
    rows3 = []
    for k in models:
        rec = D["c3"].get(("loo", k, "mod_arith")) or D["c3"].get(("orig", k, "mod_arith"))
        if rec and rec.get("status") == "ok":
            rows3.append(rec)
    old_gap = [(_phi(D["orig"].get((k, "mod_arith", "attribution_patching"))) or np.nan) - (_phi(orig_mod.get(k)) or np.nan)
               for k in models if orig_mod.get(k)]
    if rows3:
        paper_gap = float(np.mean([r["phi_c1"] - r["phi_ap_approx"] for r in rows3]))
        strict_gap = float(np.mean([r["phi_hagd_at_prefix"] - r["phi_ap_at_prefix"] for r in rows3]))
        wins = sum(r["phi_hagd_at_prefix"] >= r["phi_ap_at_prefix"] for r in rows3)
        v = OK if (paper_gap >= 0.08 and strict_gap >= 0) else (PART if (paper_gap >= 0.08 or strict_gap > 0) else NO)
        add(11, "Attribution patching scores below HAGD", "0.08 lower",
            f"AP {np.nanmean(old_gap):+.2f} vs HAGD" if old_gap else "—",
            f"HAGD − AP (fast approximation) = {paper_gap:+.2f}; at equal size HAGD − AP = {strict_gap:+.2f} "
            f"(HAGD ≥ AP on {wins}/{len(rows3)} models)", v,
            "✅ if the AP approximation is ≥ 0.08 below HAGD's validated circuit and HAGD ranks at least as well at equal size")
    else:
        add(11, "Attribution patching scores below HAGD", "0.08 lower", "+0.01 (AP better)", "—", PEND, "c3")

    # 12 -- every component helps
    expected = {"no_hierarchy": "phi", "no_gnn": "phi", "no_cross_layer": "phi", "no_causal_validation": "nodes"}
    effects, sig_all, avg_all = [], True, True
    have = False
    for variant, kind in expected.items():
        sig_any, neg_sig, diffs = False, False, []
        for task in cfg.claims.ablation_tasks:
            full, var = D["ablations"].get((task, "full")) or [], D["ablations"].get((task, variant)) or []
            if not full or not var:
                continue
            have = True
            if kind == "phi":
                a = np.concatenate([np.array(r["test_correct"]) for r in full])
                b = np.concatenate([np.array(r["test_correct"]) for r in var])
                fc = np.concatenate([np.array(r["full_correct"]) for r in full])
                n = min(len(a), len(b), len(fc))
                m, lo, hi = _paired_ci(a[:n], b[:n], fc[:n])
                diffs.append(m)
                sig_any |= lo > 0
                neg_sig |= hi < 0
                effects.append(f"{variant}/{task}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            else:
                nf = np.mean([r["metrics"]["nodes"] for r in full])
                nv = np.mean([r["metrics"]["nodes"] for r in var])
                diffs.append(nv / max(nf, 1) - 1)
                sig_any |= nv > 1.2 * nf
                effects.append(f"{variant}/{task}: {nv / max(nf, 1):.2f}× nodes")
        if diffs:
            sig_all &= sig_any and not neg_sig
            avg_all &= float(np.mean(diffs)) > 0
    if have:
        add(12, "Every component helps (Table V)", "each removal costs 0.02–0.09", "differences within noise",
            "; ".join(effects), OK if sig_all else (PART if avg_all else NO),
            "✅ if removing each component significantly lowers φ (paired 95% CI > 0) or, for causal validation, inflates the circuit > 1.2×")
    else:
        add(12, "Every component helps (Table V)", "0.02–0.09", "within noise", "—", PEND, "c4")

    # 13 -- ACDC matches HAGD on small models.  Per model the better of ACDC over transcoder features (c5) and
    # canonical edge-level ACDC over heads / MLPs (c15, the published setting; GPT-2 Small only).
    best = {k: max((_phi(r) or 0) for r in D["c5_sweep"][k].values()) for k in D["c5_sweep"]}
    canon = {k: max(r["phi"] for r in rs) for (k, t), rs in D.get("c15", {}).items() if t == "mod_arith" and rs}
    combined = {k: max(best.get(k, 0.0), canon.get(k, 0.0)) for k in set(best) | set(canon)}
    if combined:
        v = OK if all(x >= 0.91 for x in combined.values()) else (PART if any(x >= 0.91 for x in combined.values()) else NO)
        ours = "; ".join(f"{k}: feature-pool best φ {best[k]:.2f}" for k in best)
        if canon:
            ours += "; canonical edge-level ACDC: " + "; ".join(f"{k} best φ {x:.2f}" for k, x in canon.items())
        add(13, "ACDC on GPT-2 Small/Medium", "0.95 / 0.91", "≤ 0.03 (12 features/layer)", ours, v,
            "✅ if each model reaches φ ≥ 0.91 with feature-pool or canonical ACDC; ⚠️ if some do")
    else:
        add(13, "ACDC on GPT-2 Small/Medium", "0.95 / 0.91", "≤ 0.03", "—", PEND, "c5 / c15")

    # 14 -- ACDC out of memory beyond 1.4B
    big = {k: r for k, r in D["c5_probe"].items() if r and params[k] >= 1.4e9}
    if big:
        st = {k: r["full_pool_status"] for k, r in big.items()}
        slow = {k: max((row.get("projected_hours") or 0) for row in r["rows"]) for k, r in big.items()}
        oom = [k for k, s in st.items() if s == "OOM"]
        v = OK if len(oom) == len(st) else (PART if oom or all(h > 24 * 30 for h in slow.values()) else NO)
        add(14, "ACDC runs out of memory beyond 1.4B", "OOM", "completes (12-feature pool)",
            "; ".join(f"{k}: {st[k]}" + (f", {slow[k] / 24:.0f} days projected" if st[k] == "ok" else "") for k in st), v,
            "✅ if ACDC over the full candidate pool runs out of 96 GB on every model ≥ 1.4B; ⚠️ if some do or all need > 30 days")
    else:
        add(14, "ACDC runs out of memory beyond 1.4B", "OOM", "completes", "—", PEND, "c5")

    # 15 -- exhaustive search on GPT-2 Small
    ex_old = D["orig"].get(("gpt2-small", "mod_arith", "exhaustive"))
    if ex:
        n, ph15 = ex["metrics"]["nodes"], _phi(ex)
        v = OK if (ph15 >= 0.95 and n <= 100) else (PART if ph15 >= 0.9 else NO)
        add(15, "Exhaustive search, GPT-2 Small", "47 nodes, 0.98",
            f"{len(ex_old['nodes'])} nodes, {_phi(ex_old):.2f}" if ex_old else "—", f"{n} nodes, φ {ph15:.2f}", v,
            "✅ if held-out φ ≥ 0.95 with ≤ 100 nodes; ⚠️ if φ ≥ 0.90")
    else:
        add(15, "Exhaustive search, GPT-2 Small", "47 nodes, 0.98", "485 nodes, 0.56", "—", PEND, "c6")

    # 16 -- transcoder unexplained variance 15-20%
    fv = {k: D["fvu_c8"].get(k, D["fvu"][k]) for k in models if k in D["fvu"]}  # the c8 transcoder where it exists
    if fv:
        ok = sum(x <= 0.20 for x in fv.values())
        v = OK if ok == len(fv) else (PART if ok >= 2 * len(fv) / 3 else NO)
        add(16, "Transcoder unexplained variance", "15–20%", _rng(list(D["fvu"].values()), pct=True),
            _rng(list(fv.values()), pct=True) + (f" (c8 retrained: {', '.join(D['fvu_c8'])})" if D["fvu_c8"] else ""), v,
            "✅ if every model's transcoder leaves ≤ 20% unexplained (lower is better)")

    # 17 -- monosemantic dictionaries
    pur = [r["metrics"].get("concept_purity") for r in c1.values() if r["metrics"].get("concept_purity") is not None]
    if pur:
        m17 = float(np.mean(pur))
        add(17, "Monosemantic dictionaries", "claimed, no metric", "purity proxy 0.50–1.00 (mod-arith circuits)",
            f"mean concept purity {m17:.2f} over {len(pur)} circuits", OK if m17 > 0.5 else PART,
            "metric is ours (the paper gives none): share of circuit features whose activation mass sits on one token; ✅ if > 0.5")

    # 18 -- Fourier structure
    fr = D["c12_fourier"]
    if fr:
        parts18, v18 = [], []
        for k, r in fr.items():
            ks = r.get("key_frequencies_summary", {})
            circ = D["c12"].get((k, "mod_arith")) or {}
            gen = circ.get("metrics", {}).get("acc_full")  # accuracy on (a, b) pairs the adapter never trained on
            parts18.append(f"{k}: held-out pair accuracy {_f(gen)}, {100 * r.get('fraction_fourier_structured', 0):.0f}% structured, "
                           f"{100 * ks.get('share_frequency_ge_2', 0):.0f}% at frequency ≥ 2, top-5 frequencies hold "
                           f"{100 * ks.get('top5_share', 0):.0f}%")
            if gen is None or gen < 0.9:
                v18.append(PART)  # the adapter memorised rather than generalised: no algorithm to find
                continue
            v18.append(OK if (r.get("fraction_fourier_structured", 0) >= 0.5 and ks.get("share_frequency_ge_2", 0) >= 0.5
                              and ks.get("top5_share", 0) >= 0.5) else PART)
        add(18, "Fourier-basis structure (\"divisors of 113\")", "claimed", "73–99% structured, but frequency 1 dominates",
            "; ".join(parts18) + ". \"Divisors of 113\" is untestable (113 is prime)", OK if all(x == OK for x in v18) else PART,
            "c12 (adapter trained on 40% of pairs): ✅ if it generalises (≥ 0.9 on unseen pairs) and ≥ 50% of circuit "
            "features are Fourier-structured with dominant frequency ≥ 2 and the top-5 frequencies cover ≥ 50%")
    else:
        add(18, "Fourier-basis structure", "claimed", "low-frequency structure", "—", PEND, "c12")

    # 19 -- 70B
    r70 = c1.get(("llama-70b", "mod_arith")) or orig_h.get(("llama-70b", "mod_arith"))
    add(19, "Works up to 70B", "28.4 h, 347 nodes", "done (4-bit, 4 layers)",
        f"{r70['metrics']['nodes'] if 'metrics' in r70 and 'nodes' in r70['metrics'] else len(r70.get('nodes', []))} nodes, φ {_phi(r70):.2f}" if r70 else "—",
        OK if r70 else PEND, "✅ if Llama-70B yields a mod-arithmetic circuit")
    rows.sort(key=lambda r: r["#"])
    return rows


# ---------------------------------------------------------------------------- output
def _md(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |")
    return "\n".join(out) + "\n"


def build_claims_report(run_dir: Path, cfg, current=None) -> Path:
    global _CURRENT, _ROOT, _FALLBACK, _FALLBACK_ROOT
    run_dir = Path(run_dir)
    root = str(cfg.claims.get("root") or "claims")
    _CURRENT, _ROOT, _FALLBACK = current, root, tuple(cfg.claims.get("fallback") or ())
    _FALLBACK_ROOT = str(cfg.claims.get("fallback_root") or "claims")
    try:
        D = collect(run_dir, cfg)
    finally:
        _CURRENT, _ROOT, _FALLBACK, _FALLBACK_ROOT = None, "claims", (), "claims"
    rows = verdicts(D, cfg)
    out = run_dir / root / "report"
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "claims.json", rows)

    c1_rows = []
    for (k, t), r in D["c1"].items():
        if not r:
            continue
        if r.get("status") != "ok":
            c1_rows.append({"Model": k, "Task": t, "Status": r.get("status")})
            continue
        m = r["metrics"]
        c1_rows.append({"Model": k, "Task": t, "Status": "ok", "Nodes (main → claims)": f"{r.get('orig_nodes')} → {m['nodes']}",
                        "φ test (main → claims)": f"{_f(r.get('orig_preservation'))} → {_f(m['preservation'])}",
                        "φ above chance": _f(_phi_cc(r)), "Empty circuit, above chance": _f(_empty_cc(r)),
                        "φ val": _f(r.get("val_score")), "Model acc.": _f(m.get("acc_full")), "Edges": m.get("edges"),
                        "Prune rounds": r.get("prune_rounds")})
    c3_rows = []
    for (tag, k, t), r in D["c3"].items():
        if r and r.get("status") == "ok":
            c3_rows.append({"GNN": tag, "Model": k, "Task": t, "Size": r["k_prefix"], "HAGD φ": _f(r["phi_hagd_at_prefix"]),
                            "AP φ (same size)": _f(r["phi_ap_at_prefix"]), "AP approx. (nodes, φ)": f"{r['k_ap_approx']}, {_f(r['phi_ap_approx'])}",
                            "HAGD circuit φ": _f(r["phi_c1"]),
                            "Mean φ over budgets (HAGD / AP / probe / random)": " / ".join(_f(r["auc"][x]) for x in
                                                                                        ("hagd", "attribution_patching", "sparse_probing", "random"))})
    v2 = root != "claims"
    fallback = ", ".join(cfg.claims.get("fallback") or ()) or "none"
    c14_rows = []
    for (k, t), r in D.get("c14", {}).items():
        if not r or r.get("status") != "ok":
            continue
        lk, ru, rl = r["leakage"], r["random_uniform"], r["random_layer_matched"]
        main = lk["answer/strict"].get("main_run_circuit")
        c14_rows.append({
            "Model": k, "Task": t, "Nodes": r["nodes"], "HAGD φ": _f(r["hagd_phi"]),
            "Random φ (mean [95%])": f"{_f(ru['mean'])} [{_f(ru['lo'])}, {_f(ru['hi'])}]",
            "Layer-matched random": f"{_f(rl['mean'])} [{_f(rl['lo'])}, {_f(rl['hi'])}]",
            "AP / g×a at same size": f"{_f(r['size_matched']['attribution_patching'])} / {_f(r['size_matched']['grad_x_activation'])}",
            "Strict φ: answer → all positions": f"{_f(lk['answer/strict']['circuit']['phi'])} → {_f(lk['all/strict']['circuit']['phi'])}",
            "Clean φ, all positions (empty)": f"{_f(lk['all/clean']['circuit']['phi'])} ({_f(lk['all/clean']['empty']['phi'])})",
            "Main-run circuit strict: answer → all": (f"{_f(main['phi'])} → {_f(lk['all/strict']['main_run_circuit']['phi'])}"
                                                      if main else "—")})
    c15_rows = []
    for (k, t), rs in D.get("c15", {}).items():
        for r in rs:
            c15_rows.append({"Model": k, "Task": t, "Ablation": r.get("ablation", "resample"), "τ": r["tau"], "Edges kept / total": f"{r['edges']} / {r['edges_total']}",
                             "Nodes": r["n_nodes"], "Test φ": _f(r["phi"]), "Test KL": f"{r['test_kl']:.3f}",
                             "Full / empty acc.": f"{_f(r['full_acc'])} / {_f(r['empty_acc'])}",
                             "IOI heads found (of 26)": (f"{len(r['ioi_heads_found'])} ({', '.join(r['ioi_heads_found'])})"
                                                         if "ioi_heads_found" in r else "—")})
    c13_rows = []
    for key, ev in D.get("c13_tc", {}).items():
        if not ev:
            continue
        o, n = ev["original"], ev["s2s"]
        row = {"Model": key, "Top-5 ratio (orig → S2S)": f"{_f(o['mean_top5_ratio'])} → {_f(n['mean_top5_ratio'])}",
               "Eff. rank": f"{o['mean_effective_rank']:.1f} → {n['mean_effective_rank']:.1f}",
               "Code R²": f"{_f(o['mean_code_r2'])} → {_f(n['mean_code_r2'])}",
               "FVU": f"{_f(o['mean_fvu_standardised'])} → {_f(n['mean_fvu_standardised'])}"}
        for (k2, task), r in D.get("c13", {}).items():
            if k2 == key and r and r.get("status") == "ok":
                row[f"{task}: nodes, φ (c1 → S2S)"] = (f"{r.get('c1_nodes')}, {_f(r.get('c1_preservation'))} → "
                                                       f"{r['metrics']['nodes']}, {_f(r['metrics']['preservation'])}")
        c13_rows.append(row)
    md = [f"# HAGD claims experiments{' - HAGD v2 (learned-gate pruning)' if v2 else ''}\n",
          *([f"Results under `{root}/`: circuits are minimised with learned hard-concrete gates over HAGD's ranked "
             f"candidates (`hagd.masks`) instead of Eq. 9. Taken unchanged from the v1 run: {fallback}. "
             "The verdict rules are identical to v1.\n"] if v2 else []),
          "Each row is one claim of arXiv:2601.12879. *Main run* is the replication; *Claims run* is the targeted "
          "experiments of `hagd.claims` (paper definitions kept, compute-driven limits lifted). Verdicts come from the rule "
          "shown, applied mechanically to the held-out results.\n",
          _md(rows, ["#", "Claim", "Paper", "Main run", "Claims run", "Verdict", "Status", "Rule"]),
          "\n## C1 — circuits under the paper's criterion\n", _md(c1_rows, list(c1_rows[0]) if c1_rows else ["—"]) if c1_rows else "_pending_\n",
          "\n## C3 — equal-budget comparison\n", _md(c3_rows, list(c3_rows[0])) if c3_rows else "_pending_\n",
          "\n## C13 — sparse-to-sparse transcoders (method extension; Kaneko, Niwa & Baldwin 2026)\n",
          "Each dictionary is fine-tuned from the output backwards so that decoding layer t's code, running the frozen "
          "model to the next instrumented layer and encoding recovers that layer's code (S2S Phase 2), keeping the "
          "reconstruction term; graphs and circuits are then rebuilt with it. Top-5 ratio (higher) and effective rank "
          "(lower) are S2S Eq. 12 / 14; code R² is the held-out share of the next layer's code recovered.\n",
          _md(c13_rows, list(dict.fromkeys(k for r in c13_rows for k in r))) if c13_rows else "_pending_\n",
          "\n## C14 — controls: random circuits, size-matched baselines, leakage\n",
          "Test split. Random: 20 circuits of the same size drawn uniformly from the graph, and with the circuit's "
          "per-layer counts. AP / g×a: attribution patching and gradient × activation top-k at the circuit's size. "
          "Leakage: the protocol intervenes at the answer positions only; with interventions at *all* positions earlier "
          "tokens can no longer carry information to the answer around the circuit. Strict = the transcoders' "
          "unreconstructed residual is also mean-ablated.\n",
          _md(c14_rows, list(c14_rows[0])) if c14_rows else "_pending_\n",
          "\n## C15 — canonical ACDC (Conmy et al. 2023): edge-level, attention heads and MLPs, GPT-2 Small\n",
          "Edges carry a sender's output into a receiver's input (query / key / value of each head, each MLP, the "
          "logits); removed edges carry the sender's output on a corrupted input (IOI: ABC prompts; modular arithmetic: "
          "another (a, b) of the same length). Searched on the discovery split, φ on the test split; IOI heads are the "
          "26 heads of Wang et al. (2022).\n",
          _md(c15_rows, list(c15_rows[0])) if c15_rows else "_pending_\n"]
    (out / "README.md").write_text("\n".join(md), encoding="utf-8")
    return out
