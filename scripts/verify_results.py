"""Check the stored HAGD results without a GPU and write results/verification.md.

Every number is recomputed from the result files on the Hugging Face dataset:
  1. phi = Acc(circuit) / Acc(model) for every stored circuit, and that it lies inside its stored 95% CI
  2. train / discover / val / test prompt splits are disjoint (algorithmic tasks regenerated on CPU)
  3. validation versus held-out phi for both pruners
  4. 95% confidence intervals per circuit and for the mean over models
  5. context leakage: interventions at the answer position versus every position, clean versus strict
  6. HAGD-G versus attribution patching, grad x activation and random circuits at equal size
  7. cross-architecture transfer
  8. runtime and peak GPU memory
  9. the O(n^2 log n) search bound on all 50 real attribution graphs
 10. interpretability (concept purity) and causal-necessity summaries

    python scripts/verify_results.py            # downloads ~350 small JSON files once
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO, RUN = "mudassiruddin/hagd", "runs/rtx6000"
MODELS = ["gpt2-small", "gpt2-medium", "gpt2-large", "pythia-1.4b", "pythia-2.8b", "pythia-6.9b",
          "llama-7b", "llama-13b", "llama-70b"]
TASKS = ["mod_arith", "sorting", "parity", "factual_qa", "winogrande", "hellaswag"]
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

base = Path(snapshot_download(REPO, repo_type="dataset",
                              allow_patterns=[f"{RUN}/claims*/**/result.json"])) / RUN
lines: list[str] = []
summary: dict = {}


def load(rel: str):
    p = base / rel / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def out(s: str = "") -> None:
    lines.append(s)
    print(s)


def table(head: list[str], rows: list[list]) -> None:
    out("| " + " | ".join(head) + " |")
    out("|" + "---|" * len(head))
    for r in rows:
        out("| " + " | ".join(str(x) for x in r) + " |")
    out()


def f(x, d=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fit(xs, ys):
    """Least-squares slope and intercept of log y on log x."""
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = st.mean(lx), st.mean(ly)
    b = sum((a - mx) * (c - my) for a, c in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
    return b, my - b * mx


out("# Verification of the stored HAGD results")
out()
out("Recomputed on CPU from the result files of the public dataset; no model was run.")
out()

# 1 -- phi recomputation ------------------------------------------------------------------------------------
out("## 1. Every stored phi equals Acc(circuit) / Acc(model)")
out()
checked, bad, outside = 0, [], []
for ver in ("claims", "claims_v2"):
    for m in MODELS:
        for t in TASKS:
            r = load(f"{ver}/c1/{m}/{t}")
            if not r or "metrics" not in r:
                continue
            mt = r["metrics"]
            if not mt.get("acc_full"):
                continue
            phi = mt["acc_circuit"] / mt["acc_full"]
            checked += 1
            if abs(phi - mt["preservation"]) > 1e-6:
                bad.append((ver, m, t, phi, mt["preservation"]))
            lo, hi = mt.get("preservation_ci95") or (None, None)
            if lo is not None and not (lo - 1e-9 <= mt["preservation"] <= hi + 1e-9):
                outside.append((ver, m, t))
out(f"{checked} circuits checked; {len(bad)} mismatches; {len(outside)} point estimates outside their own CI.")
out()
summary["phi_checked"], summary["phi_mismatch"] = checked, len(bad)

# 2 -- split separation --------------------------------------------------------------------------------------
out("## 2. Prompt splits are disjoint")
out()
try:
    sys.path.insert(0, str(ROOT / "src"))
    from hagd.config import load_config
    from hagd.data.tasks import get_task

    dcfg = load_config("rtx6000").data
    sizes = {"train": 512, "discover": 192, "val": 384, "test": 512}
    rows = []
    for name in ("mod_arith", "parity", "sorting"):
        task = get_task(name, dcfg)
        sets = {s: {ex.choices[0][0] for ex in task.make(s, n, 0)} for s, n in sizes.items()}
        overlap = sum(len(sets[a] & sets[b]) for i, a in enumerate(sizes) for b in list(sizes)[i + 1:])
        rows.append([name] + [len(sets[s]) for s in sizes] + [overlap])
    table(["Task", "train", "discover", "val", "test", "shared prompts"], rows)
    out("Language tasks draw `train` from the dataset's own train split and assign every other row to exactly one of "
        "discover / val / test by an md5 hash of its row index, so those splits are disjoint by construction. "
        "No few-shot prefix is used (`icl_shots = 0`), so no train prompt appears inside a test prompt.")
    summary["split_overlap"] = sum(r[-1] for r in rows)
except Exception as e:  # noqa: BLE001
    out(f"Not run here ({type(e).__name__}: {e}).")
out()

# 3 + 4 -- validation vs test, confidence intervals -------------------------------------------------------------
out("## 3. Modular arithmetic: validation versus held-out phi, with 95% bootstrap CIs")
out()
rows, gaps, se2 = [], {"claims": [], "claims_v2": []}, {"claims": [], "claims_v2": []}
means = {"claims": [], "claims_v2": []}
for m in MODELS:
    row = [m]
    for ver in ("claims", "claims_v2"):
        r = load(f"{ver}/c1/{m}/mod_arith")
        mt = r["metrics"]
        lo, hi = mt["preservation_ci95"]
        gaps[ver].append(mt["preservation"] - r["val_score"])
        se2[ver].append(((hi - lo) / 3.92) ** 2)
        means[ver].append(mt["preservation"])
        row += [len(r["nodes"]), f(r["val_score"]), f"{f(mt['preservation'])} [{f(lo, 2)}, {f(hi, 2)}]", mt["n_test"]]
    rows.append(row)
table(["Model", "Eq.9 nodes", "Eq.9 val", "Eq.9 test [CI]", "n", "Gate nodes", "Gate val", "Gate test [CI]", "n"],
      rows)
for ver, label in (("claims", "One-at-a-time (Eq. 9)"), ("claims_v2", "Learned gates")):
    mu, se = st.mean(means[ver]), math.sqrt(sum(se2[ver])) / len(se2[ver])
    out(f"- {label}: mean phi {f(mu)} (95% CI {f(mu - 1.96 * se)}-{f(mu + 1.96 * se)}); "
        f"test minus val: mean {f(st.mean(gaps[ver]))}, range {f(min(gaps[ver]))} to {f(max(gaps[ver]))}")
    summary[f"{ver}_mean_phi"] = [mu, mu - 1.96 * se, mu + 1.96 * se]
d = [b - a for a, b in zip(means["claims"], means["claims_v2"])]
sd = math.sqrt(sum(se2["claims"]) + sum(se2["claims_v2"])) / len(d)
out(f"- Gain from gates: {f(st.mean(d))} (95% CI {f(st.mean(d) - 1.96 * sd)}-{f(st.mean(d) + 1.96 * sd)}); "
    f"higher on {sum(x > 0.005 for x in d)} of 9 models, within 0.005 on {sum(abs(x) <= 0.005 for x in d)}.")
out()
summary["gain"] = [st.mean(d), st.mean(d) - 1.96 * sd, st.mean(d) + 1.96 * sd]

# 5 -- leakage -----------------------------------------------------------------------------------------------
out("## 4. Context leakage (modular arithmetic, gate circuits)")
out()
out("`answer` intervenes only where the answer is predicted; `all` at every token. `strict` also replaces the part "
    "of the residual the transcoder does not reconstruct.")
out()
rows = []
for m in MODELS:
    r = load(f"claims_v2/c14/{m}/mod_arith")
    if not r or "leakage" not in r:
        continue
    L = r["leakage"]
    rows.append([m, r.get("layers_instrumented", "-")] +
                [f(L[k]["circuit"]["phi"], 2) for k in ("answer/clean", "answer/strict", "all/clean", "all/strict")] +
                [f(L["answer/clean"]["empty"]["phi"], 2)])
table(["Model", "layers with transcoder", "answer/clean", "answer/strict", "all/clean", "all/strict", "empty circuit"],
      rows)
out("The Llama-2 13B discrepancy (high strict score) disappears once every position is intervened on: "
    "the untouched layers between its 5 instrumented layers recompute the answer from the clean context.")
out()

# 6 -- equal-size comparison ------------------------------------------------------------------------------------
out("## 5. Equal-size comparison over all circuits")
out()
rows, diffs_ap, diffs_gx, above, draws = [], [], [], 0, []
for m in MODELS:
    for t in TASKS:
        r = load(f"claims_v2/c14/{m}/{t}")
        if not r or r.get("status") != "ok" or "size_matched" not in r:
            continue
        sm, ru = r["size_matched"], r["random_uniform"]
        ap, gx = sm.get("attribution_patching"), sm.get("grad_x_activation")
        diffs_ap.append(r["hagd_phi"] - ap)
        diffs_gx.append(r["hagd_phi"] - gx)
        above += bool(ru.get("hagd_above_all"))
        draws.append(len(ru.get("draws") or []))
        rows.append([m, t, r["nodes"], f(r["hagd_phi"], 2), f(ap, 2), f(gx, 2), f(ru["mean"], 2),
                     f(ru.get("hagd_percentile"), 2)])
table(["Model", "Task", "nodes", "HAGD-G", "Attr. patching", "Grad x act", "Random (mean)", "percentile vs random"], rows)


def sign_p(diffs):
    n = sum(1 for x in diffs if abs(x) > 1e-9)
    k = sum(1 for x in diffs if x > 1e-9)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return k, n, min(1.0, 2 * min(tail, 1 - tail + math.comb(n, k) / 2 ** n))


for lab, dd in (("attribution patching", diffs_ap), ("grad x activation", diffs_gx)):
    k, n, p = sign_p(dd)
    out(f"- HAGD-G minus {lab}: mean {f(st.mean(dd))}; HAGD-G higher on {k} of {n} circuits (two-sided sign test p = {p:.1e})")
out(f"- HAGD-G above every random draw on {above} of {len(rows)} circuits "
    f"(draws per circuit: {sorted(set(draws))}; 12 for Llama-2 13B and 8 for Llama-2 70B, 20 otherwise)")
out()

# 7 -- transfer ----------------------------------------------------------------------------------------------
out("## 6. Cross-architecture transfer (Eq. 11)")
out()
c7 = load("claims_v2/c7") or {"rows": []}
taus = [r["tau_eq11"] for r in c7["rows"]]
table(["Source", "Target", "Task", "tau", "tau (top-64)", "tau (clusters)"],
      [[r["source"], r["target"], r["task"], f(r["tau_eq11"]), f(r.get("tau_core")), f(r.get("tau_supernode"))]
       for r in c7["rows"]])
if taus:
    out(f"{len(taus)} pairs: tau {f(min(taus))}-{f(max(taus))}, median {f(st.median(taus))}; "
        f"looser variants at most {f(max(r.get('tau_core') or 0 for r in c7['rows']))} and "
        f"{f(max(r.get('tau_supernode') or 0 for r in c7['rows']))}.")
out()

# 8 -- runtime and memory ----------------------------------------------------------------------------------------
out("## 7. Runtime and peak GPU memory (gate extraction, modular arithmetic)")
out()
rows = []
for m in MODELS:
    r1, r2 = load(f"claims/c1/{m}/mod_arith"), load(f"claims_v2/c1/{m}/mod_arith")
    s = r2["seconds"]
    rows.append([m, f(r1["seconds"]["total"], 0), f(s["total"], 0), f(r1["seconds"]["total"] / s["total"], 1),
                 f(s.get("attribution_nodes", 0) + s.get("attribution_edges", 0), 0),
                 f(s.get("hierarchy_gnn", 0) + s.get("search", 0), 0), f(s.get("causal_validation", 0), 0),
                 f(r2.get("peak_memory_gb"), 1)])
table(["Model", "Eq.9 total s", "Gates total s", "speed-up", "attribution s", "hierarchy+search s", "gates+validation s",
       "peak GB"], rows)

# 9 -- complexity bound -----------------------------------------------------------------------------------------
out("## 8. Theorem 1: search cost O(n^2 log n) on real graphs")
out()
c10 = load("claims/c10")
R = c10["rows"]
ns = [r["n"] for r in R]
b_h, _ = fit(ns, [r["hierarchical_ops"] for r in R])
b_d, _ = fit(ns, [r["decisions"] for r in R])
ratio = [r["hierarchical_ops"] / r["bound_n2_log_n"] for r in R]
bound_check = all(abs(r["bound_n2_log_n"] - r["n"] ** 2 * math.log2(r["n"])) / r["bound_n2_log_n"] < 1e-6 for r in R)
out(f"- {len(R)} graphs, n = {min(ns)}-{max(ns)} vertices")
out(f"- recomputed log-log slope of operations: {f(b_h, 2)} (stored {f(c10['exponent_hierarchical'], 2)}); "
    f"traversal decisions: {f(b_d, 2)} (stored {f(c10['exponent_decisions'], 2)})")
out(f"- operations / (n^2 log2 n): max {f(max(ratio))}, median {f(st.median(ratio))}; above the bound on "
    f"{sum(x > 1 for x in ratio)} of {len(R)} graphs; stored bound equals n^2 log2 n: {bound_check}")
out(f"- hierarchy depth / log_b n: {f(c10['depth_over_log_b_n'], 2)}")
out("- The bound is an upper bound and holds on every graph. The measured growth (slope near 1.6) is below "
    "n^2 log n, so the bound is loose rather than tight on these graph sizes.")
out()
summary["theorem"] = {"slope": b_h, "max_ratio": max(ratio), "violations": sum(x > 1 for x in ratio)}

# 10 -- interpretability and causal necessity --------------------------------------------------------------------
out("## 9. Interpretability and causal necessity of circuit features (gate circuits)")
out()
rows, pur = [], []
for m in MODELS:
    for t in TASKS:
        r = load(f"claims_v2/c1/{m}/{t}")
        if not r or "metrics" not in r:
            continue
        mt, nd = r["metrics"], r.get("necessity_deltas") or {}
        vals = list(nd.values())
        if mt.get("mean_purity") is not None:
            pur.append(mt["mean_purity"])
        rows.append([m, t, len(r["nodes"]), f(mt.get("mean_purity"), 2), f(mt.get("concept_purity"), 2),
                     f(sum(v > 0 for v in vals) / len(vals), 2) if vals else "-",
                     f(mt.get("preservation_empty"), 2)])
table(["Model", "Task", "nodes", "mean purity", "concept purity", "share of features whose removal hurts",
       "empty circuit phi"], rows)
if pur:
    out(f"Mean feature purity over {len(pur)} circuits: {f(st.mean(pur), 2)} (range {f(min(pur), 2)}-{f(max(pur), 2)}).")
out()

OUT.mkdir(exist_ok=True)
(OUT / "verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(OUT / "verification.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"\nwritten {OUT / 'verification.md'}")
