# HAGD — Hierarchical Attribution Graph Decomposition

Open implementation of **"Hierarchical Sparse Circuit Extraction from Billion-Parameter Language Models
through Scalable Attribution Graph Decomposition"** ([arXiv:2601.12879](https://arxiv.org/abs/2601.12879)).

The code implements every stage, task, metric, baseline and analysis described in the paper and
regenerates each of its tables and figures from measured results. Models and datasets come from the
Hugging Face Hub; run artifacts and results are stored in the dataset repo
[`mudassiruddin/hagd`](https://huggingface.co/datasets/mudassiruddin/hagd).

> **Reading the results.** Nothing in this repository hard-codes an outcome. The numbers the paper
> reports live in `src/hagd/paper_reference.py` and are only printed in columns labelled **Paper …**
> next to the values a run actually measures. Where a run differs from the paper, the report shows it.

## Paper → code

| Paper | What it is | Code |
|---|---|---|
| §III-A/B, Eq. 1, 3, 4, Algorithm 1 | Cross-layer transcoders: TopK encoder, decoder, sigmoid prediction head, joint loss, AdamW | `transcoder.py`, `train_transcoder.py` |
| §III-C, Eq. 5 | Attribution graph, `A_{i→j} = ∂f_j/∂f_i · f_i`, built layer pair by layer pair | `attribution.py` |
| §III-D, Def. 1, Eq. 6, Thm. 1 | Multi-resolution hierarchy by normalised-Laplacian spectral clustering | `hierarchy.py`, `complexity.py` |
| §III-E, Eq. 7, 8 | Attention GNN that scores circuit membership at every level; meta-trained on exhaustive-search labels | `gnn.py` |
| §III-D/E | Priority-queue traversal of the hierarchy; smallest circuit with φ ≥ θ (Eq. 2) | `search.py`, `extract.py` |
| §III-F, Eq. 9, 10 | Causal validation: necessity pruning, sufficiency, edge verification | `validation.py`, `replacement.py` |
| §IV-A, Table I | GPT-2 S/M/L, Pythia 1.4B/2.8B/6.9B, Llama 7B/13B/70B | `config.py` |
| §IV-B | Modular arithmetic, parity, sorting, WinoGrande, HellaSwag, factual recall | `data/tasks.py` |
| §IV-C | Sparsity, faithfulness and interpretability metrics | `metrics.py`, `validation.py` |
| §IV-D | Baselines: ACDC, attribution patching, sparse probing, exhaustive search | `baselines/` |
| §V-A, Table II, Fourier structure | Algorithmic-task circuits; Fourier analysis of features | `pipeline.py`, `fourier.py` |
| §V-B, Table III, Fig. 2 | Language-task circuits | `pipeline.py`, `report.py` |
| §V-C, Eq. 11, Table IV, Fig. 3 | Cross-architecture transfer coefficient | `transfer.py` |
| §V-D, Table V | Ablations: no hierarchy / GNN / cross-layer / causal validation | `extract.py` |
| §V-E, Table VI, Fig. 4 | Memory, time, throughput; complexity comparison | `pipeline.py`, `complexity.py` |
| §VI-C | Reconstruction "dark matter" per layer and task | `pipeline.py`, `report.py` |

## Running it

### On molab (RTX PRO 6000, 96 GB)

1. Open <https://molab.marimo.io>, choose *new notebook → from GitHub URL* and paste
   `https://github.com/Mudassiruddin7/hagdcodebase/blob/main/notebooks/hagd_molab.py`.
2. Attach the GPU from the notebook-specs button.
3. Add a secret `HF_TOKEN` with **write** access to `mudassiruddin/hagd` (and accepted access to
   `meta-llama/Llama-2-*`; ungated mirrors are used as a fallback).
4. Pick the `molab` profile and press **Start / resume**.

The notebook starts the pipeline as a background process and shows live progress and results.
molab sandboxes are not persistent and can end before the 12-hour limit, so the run is built to be
interrupted:

- Every finished stage is pushed to the Hub, and transcoder checkpoints every 15 minutes, uploaded
  in the background so training does not wait. A push that fails is queued and retried.
- Opening the notebook in a new session resumes automatically when a GPU is attached (untick
  *Resume automatically* to prevent that). **Start / resume** does the same by hand.
- A resumed session skips finished models without downloading their weights, and the report pulls
  every earlier session's results from the Hub before it is built.
- The pipeline log is uploaded every 10 minutes to `runs/<run>/logs/` on the Hub, so progress can be
  followed without the notebook.
- Tasks on which a model is at chance (accuracy below chance + 10% of the remaining range) are
  recorded as `at_chance` and get no circuit search: Eq. 10 is meaningless there.

### From a terminal

```bash
pip install -e ".[quant,zstd]"          # quant: 4-bit loading for Llama-70B, zstd: common_crawl shards
export HF_TOKEN=hf_...

hagd run --profile smoke --no-hub        # ~10 min on a CPU; checks every stage, numbers are not meaningful
hagd run --profile laptop                # GPT-2 Small end to end
hagd run --profile molab                 # eight models, sized for one 96 GB GPU
hagd run --profile molab --models llama-70b --phases circuits transfer report
hagd report --profile molab              # rebuild tables and figures from stored results
pytest                                   # unit tests of every equation-level component
```

Any config value can be overridden: `--set transcoder.num_tokens=5e7 search.seeds=3`.

| Profile | Models | Transcoder tokens | Purpose |
|---|---|---|---|
| `smoke` | Pythia-70M | 0.15M | Pipeline check on a CPU |
| `laptop` | GPT-2 Small | 3M | One model on a consumer GPU |
| `molab` | GPT-2 S/M/L, Pythia 1.4B/2.8B/6.9B, Llama 7B/13B (70B opt-in) | 4M–20M | Single 96 GB GPU, resumable |
| `paper` | all nine | 100M, every layer, m/d = 8 | The paper's stated protocol; needs a multi-GPU machine and weeks |

## Where results go

```
mudassiruddin/hagd
├── README.md                      latest report (tables with measured and paper values)
└── runs/<run_name>/
    ├── config.json
    ├── <model>/adapter/           LoRA weights and accuracy of the adapted model
    ├── <model>/transcoder/        transcoder weights, held-out reconstruction quality
    ├── <model>/graphs/<task>/     attribution graph (vertices, edges, attributions)
    ├── <model>/circuits/<task>/<method>/circuit.json   nodes, edges, every metric, timings
    ├── <model>/labels/<task>/     exhaustive-search circuits used as GNN labels
    ├── gnn/                       GNN weights and held-out AUROC
    ├── analysis/                  transfer coefficients, complexity study
    ├── report/                    Table II–VI as CSV, Fig. 2–4 as PNG, summary.json
    └── claims/                    the claims experiments below; claims/report/ holds the verdict table
```

## Claims experiments

`hagd claims` (notebook: `notebooks/hagd_claims.py`) runs targeted experiments for each paper claim
the main replication did not reproduce. They reuse the main run's stored adapters, transcoders and
attribution graphs, keep the paper's definitions, and lift limits the main run imposed for compute
reasons. Every verdict comes from a rule written in `src/hagd/claims_report.py` before the results
existed, applied to held-out examples the searches never saw.

| Experiment | Claim (row) | What changes vs. the main run |
|---|---|---|
| c10 | Theorem 1 (1, 2) | operation counts and search-only time on the real attribution graphs |
| c1 | preservation, size, sufficiency (3–6, 8, 9) | the paper's Eq. 10 at θ = 0.9 (on accuracy above chance), then Eq. 2 minimised with Eq. 9 until no feature can go; 4× larger validation splits |
| c3 | attribution patching vs. HAGD (11) | equal node budgets, and AP as a fast approximation without causal validation |
| c4 | ablations (11, 12) | GNN retrained leave-one-model-out on the validated c1 circuits; Table V with paired 95% CIs |
| c5 | ACDC (13, 14) | 2–8× larger candidate pools; memory and time of ACDC at the full pool |
| c6 | exhaustive search (15) | 512 validation examples (it overfit 96), paper criterion |
| c7 | transfer (10) | Eq. 11 on the smaller c1 circuits, plus two labelled variants |
| c8 | unexplained variance (16) | 4× transcoder tokens for the three weakest models |
| c9 | parity (9) | parity-only adapters for GPT-2 |
| c11 | GPT-2 Large language rows (7) | task adapters so the model is no longer at chance |
| c12 | Fourier structure (18) | adapter trained on 40% of the (a, b) pairs, so it must generalise |

```bash
hagd claims --profile molab                    # everything, resumable
hagd claims --profile molab --experiments c1 c3
hagd claims --profile molab --report-only       # rebuild the verdict table
```

### HAGD v2: learned-gate pruning

`hagd claims --v2` (notebook: `notebooks/hagd_claims_v2.py`) re-runs every experiment that extracts a
circuit with one change to the method. After HAGD's hierarchical, GNN-guided search (Eq. 2 size search),
the ranked prefix is minimised with **learned hard-concrete gates** (`src/hagd/masks.py`) instead of
Eq. 9's one-feature-at-a-time pruning:

- one stochastic gate per candidate feature (the top 2× prefix of HAGD's ranking, initialised in rank
  order), trained through the frozen model to keep its output distribution (KL to the full model) while
  an expected-size penalty walks the circuit down a geometric size schedule
  (Louizos et al. 2018; edge pruning, Bhaskar et al. 2024; multi-granular node pruning, Haider et al. 2026;
  "attribute, then prune", Gu et al. 2025);
- several runs on bootstrap resamples combined by selection frequency (stability selection; MIB shared
  task, Nikankin et al. 2025);
- trained on a separate **train** split, the circuit is the smallest size whose **validation** score
  reaches θ, and every number is reported on the **test** split.

Results go to `claims_v2/`; c10, c5, c6 and c8 do not depend on the pruning and are taken from the v1
run. The verdict rules are the same code as v1. Settings: `masks:` in the config (per model in
`configs/molab.yaml`).

```bash
hagd claims --profile molab --v2                # HAGD v2, resumable
hagd claims --profile molab --v2 --report-only  # v2 verdict table -> claims_v2/report/README.md
```

## Choices the paper leaves open

The paper does not specify the points below. Each is a config option; the default is what the
implementation needed to be runnable and well defined.

- **How models perform the algorithmic tasks.** Pretrained GPT-2, Pythia and Llama score at or near
  chance on `(a+b) mod 113`, 20-bit parity and sorting, which leaves the accuracy ratio of Eq. 10
  undefined. The three tasks are taught with a LoRA adapter that is active only while those tasks run
  (`adapt.mode: lora`); language tasks always use the untouched weights. Transcoder training mixes in
  10% task prompts so the dictionaries cover the adapted activations. `adapt.mode: none` runs the raw
  checkpoints (optionally few-shot via `data.icl_shots`).
- **Where transcoders read.** `h_ℓ` is the residual stream after block ℓ, as in §II-A. Activations are
  standardised with fixed statistics so the sigmoid head of Eq. 3 can represent feature values.
- **Prediction head size.** `W^P` is factorised with rank 512. A dense `m × m` matrix per layer is
  4.3B parameters at Llama-70B's dictionary size.
- **The circuit-restricted model `M_C`** (protocol 2; each choice was measured on molab with
  Pythia-70M before it was made):
  - *Where to intervene.* Features outside the circuit are mean-ablated at the **answer positions**
    (`validation.positions: answer`), the tokens whose next-token prediction is scored. The paper
    models MLP features only and leaves attention intact (§VI-C), so earlier tokens stay as context
    that attention carries in. Ablating at every token removes the identity of the prompt's
    numbers: modular arithmetic then needed ~2,000 features per layer to reach θ.
  - *The unreconstructed residual.* It is kept (`validation.error_mode: clean`), like the always-on
    error nodes of sparse feature circuits [10]. Mean-ablating it too (`mean`) kept only 2–28% of
    accuracy **with every feature in the circuit**, so θ was unreachable for any circuit. Reports
    still show it as `Pres. (strict)`.
  - *The criterion.* Eq. 10 is an accuracy ratio, so an empty circuit scores ~1.0 on tasks where the
    model is near chance (Pythia-70M on factual QA: 0.91). The search therefore requires both
    `Pres.` ≥ θ and that the circuit recovers θ of the loss gap between the empty circuit and the
    full model (`search.criterion: combined`). `ratio` gives Eq. 10 alone.
- **Task scoring.** WinoGrande uses partial scoring, HellaSwag picks the highest-likelihood ending,
  factual recall is CounterFact's true object against its counterfactual object.
- **Exhaustive search.** All 2ⁿ subsets cannot be enumerated beyond ~20 vertices. The baseline
  grows a pool of top-attributed features until it meets the criterion, eliminates features by
  measured leave-one-out effect, and enumerates every subset of the last few. If no pool reaches
  θ the task is reported as unreachable rather than shrunk to a trivial circuit.
- **Necessity testing (Eq. 9)** costs one model run per feature, so it is applied to the 256
  lowest-ranked features of a circuit (`validation.max_tests`).
- **Finished stages are versioned.** Results produced under an older protocol are recomputed on the
  next run; task adapters and transcoders are reused.
- **ACDC on features.** ACDC prunes edges of the feature graph with exact per-edge interventions and
  the KL criterion of the original algorithm, over a pool of candidate features per layer.
- **GNN training tasks.** Labels come from exhaustive search on Pythia-70M/160M and GPT-2 Small over
  the six benchmarks plus IOI, greater-than and induction. The GNN used for GPT-2 Small is trained
  without GPT-2 Small's graphs, so no benchmark model is guided by its own labels. (The `smoke`
  profile has a single label model and cannot hold it out; circuit records flag this as
  `gnn_saw_target_model`.)
- **Concept purity and modularity** are defined informally in the paper; `metrics.py` states the
  operational definitions used.
- **Transfer across depths.** Models with different layer counts have no shared notion of adjacent
  layers; `transfer.py` documents the path-based edge correspondence used for Eq. 11.
- **Validation circularity** (§VI-C). Discovery, pruning and reporting use three disjoint splits, and
  preservation is reported with a bootstrap 95% confidence interval.

## Repository layout

```
src/hagd/            the package (see the table above)
src/hagd/configs/    smoke / laptop / molab / paper profiles
notebooks/           marimo notebook for molab
tests/               unit tests (tiny random model, no downloads)
```
