# HAGD: Hierarchical Sparse Circuit Extraction

Code for *Hierarchical Sparse Circuit Extraction from Billion-Parameter Language Models through
Scalable Attribution Graph Decomposition* ([arXiv:2601.12879](https://arxiv.org/abs/2601.12879)).
It finds small sets of transcoder features (circuits) that reproduce a model's behaviour on a task,
from GPT-2 Small (124M) to Llama-2 70B, and evaluates every circuit on held-out prompts.

```mermaid
flowchart LR
    A[Language model<br/>+ task prompts] --> B[Cross-layer<br/>transcoders]
    B --> C[Attribution graph<br/>grad x activation]
    C --> D[Spectral hierarchy<br/>+ GNN ranking]
    D --> E[Learned gates<br/>prune to the minimal set]
    E --> F[Causal test<br/>on held-out prompts]
```

## Results at a glance

Modular arithmetic, held-out test prompts. φ = circuit accuracy / full-model accuracy.

| Model | Params | Circuit nodes | φ (circuit) | φ (random circuit, same size) |
|---|---:|---:|---:|---:|
| GPT-2 Small | 124M | 681 | **0.93** | 0.02 |
| GPT-2 Medium | 355M | 2,438 | **0.96** | 0.02 |
| GPT-2 Large | 774M | 1,043 | **0.97** | 0.04 |
| Pythia 1.4B | 1.4B | 699 | **0.96** | 0.02 |
| Pythia 2.8B | 2.8B | 468 | **0.92** | 0.01 |
| Pythia 6.9B | 6.9B | 510 | **0.90** | 0.02 |
| Llama-2 7B | 7B | 536 | **0.92** | 0.00 |
| Llama-2 13B | 13B | 280 | **0.97** | 0.00 |
| Llama-2 70B (4-bit) | 70B | 114 | **0.88** | 0.02 |

## Run it

Hardware used for every result: one **NVIDIA RTX PRO 6000 Blackwell (96 GB)**.

```bash
pip install -e .
export HF_TOKEN=...                      # write access to the results dataset

hagd run    --profile smoke              # 10-minute check on a 70M model (CPU is fine)
hagd run    --profile rtx6000            # full replication, 9 models, resumable
hagd claims --profile rtx6000 --v2       # experiments with learned-gate pruning
hagd claims --profile rtx6000 --v3       # size-budget and canonical-ACDC experiments
```

Every stage is saved to the Hugging Face dataset as it finishes, so a run that stops resumes
where it left off.

| Notebook (marimo) | What it runs |
|---|---|
| `notebooks/01_replication.py` | transcoders, graphs, circuits, baselines, report |
| `notebooks/02_claim_tests.py` | evaluation experiments with Eq. 9 pruning |
| `notebooks/03_claim_tests_learned_gates.py` | learned-gate pruning, random and leakage controls |
| `notebooks/04_claim_tests_size_budget.py` | circuits within 347 nodes; canonical ACDC |

Check every stored number on CPU, no GPU needed: `python scripts/verify_results.py` writes
[`results/verification.md`](results/verification.md) (phi recomputation, split overlap, 95% CIs, equal-size
baselines, leakage, transfer, runtime and VRAM, the O(n² log n) bound).

## Results data

[huggingface.co/datasets/mudassiruddin/hagd](https://huggingface.co/datasets/mudassiruddin/hagd)

```
runs/rtx6000/
  <model>/adapter, transcoder, graphs/<task>, circuits/<task>/<method>
  claims/      evaluation experiments, Eq. 9 pruning
  claims_v2/   evaluation experiments, learned gates
  claims_v3/   size-budget and canonical-ACDC experiments
  report/      replication tables and figures
```

## Code layout

```
src/hagd/
  transcoder.py, train_transcoder.py   sparse feature dictionaries (Eq. 1, 3, 4)
  attribution.py                       attribution graphs (Eq. 5)
  hierarchy.py, gnn.py, search.py      spectral hierarchy, GNN ranking, traversal (Eq. 6-8)
  masks.py                             learned-gate pruning
  validation.py, replacement.py        necessity / sufficiency tests (Eq. 9, 10)
  baselines/                           attribution patching, ACDC (feature and canonical), exhaustive
  claims.py, claims_report.py          evaluation experiments and report
  configs/                             smoke, laptop, rtx6000, paper
```

## Citation

```bibtex
@article{uddin2026hagd,
  title   = {Hierarchical Sparse Circuit Extraction from Billion-Parameter Language Models
             through Scalable Attribution Graph Decomposition},
  author  = {Uddin, Mohammed Mudassir and Alam, Shahnawaz and Pasha, Mohammed Kaif},
  journal = {arXiv preprint arXiv:2601.12879},
  year    = {2026}
}
```
