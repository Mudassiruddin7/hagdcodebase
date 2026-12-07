---
license: mit
pretty_name: HAGD circuit-extraction results
tags:
  - mechanistic-interpretability
  - circuits
  - sparse-autoencoders
  - transcoders
---

# HAGD circuit-extraction results

Every artifact behind the HAGD paper
([arXiv:2601.12879](https://arxiv.org/abs/2601.12879), code:
[github.com/Mudassiruddin7/hagdcodebase](https://github.com/Mudassiruddin7/hagdcodebase)):
task adapters, transcoders, attribution graphs, circuits, claim tests and reports for nine models,
GPT-2 Small to Llama-2 70B. All runs used one NVIDIA RTX PRO 6000 Blackwell (96 GB).

## Layout

| Folder | Contents |
|---|---|
| `runs/rtx6000/<model>/adapter` | LoRA task adapter (safetensors) |
| `runs/rtx6000/<model>/transcoder` | cross-layer transcoders and their held-out evaluation |
| `runs/rtx6000/<model>/graphs/<task>` | attribution graph (`graph.npz`) and feature statistics |
| `runs/rtx6000/<model>/circuits/<task>/<method>` | circuit and its test-split metrics (`circuit.json`) |
| `runs/rtx6000/claims_v2/` | claim tests with learned-gate pruning; `report/README.md` is the verdict table |
| `runs/rtx6000/claims_v3/` | circuits within 347 nodes; canonical ACDC |
| `runs/rtx6000/report/` | replication tables and figures |

## Headline numbers (modular arithmetic, held-out prompts)

| Model | Circuit nodes | φ | φ of a random circuit of the same size |
|---|---:|---:|---:|
| GPT-2 Small | 681 | 0.93 | 0.02 |
| Pythia 1.4B | 699 | 0.96 | 0.02 |
| Llama-2 7B | 536 | 0.92 | 0.00 |
| Llama-2 13B | 280 | 0.97 | 0.00 |
| Llama-2 70B | 114 | 0.88 | 0.02 |

φ = accuracy of the model restricted to the circuit / accuracy of the full model.
Each stage folder holds a `DONE.json` with its summary; `result.json` or `circuit.json` holds the details.
