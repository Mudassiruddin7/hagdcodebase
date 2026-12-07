# Verification of the stored HAGD results

Recomputed on CPU from the result files of the public dataset; no model was run.

## 1. Every stored phi equals Acc(circuit) / Acc(model)

82 circuits checked; 0 mismatches; 0 point estimates outside their own CI.

## 2. Prompt splits are disjoint

| Task | train | discover | val | test | shared prompts |
|---|---|---|---|---|---|
| mod_arith | 512 | 192 | 384 | 512 | 0 |
| parity | 512 | 192 | 384 | 512 | 0 |
| sorting | 512 | 192 | 384 | 512 | 0 |

Language tasks draw `train` from the dataset's own train split and assign every other row to exactly one of discover / val / test by an md5 hash of its row index, so those splits are disjoint by construction. No few-shot prefix is used (`icl_shots = 0`), so no train prompt appears inside a test prompt.

## 3. Modular arithmetic: validation versus held-out phi, with 95% bootstrap CIs

| Model | Eq.9 nodes | Eq.9 val | Eq.9 test [CI] | n | Gate nodes | Gate val | Gate test [CI] | n |
|---|---|---|---|---|---|---|---|---|
| gpt2-small | 2452 | 0.907 | 0.809 [0.78, 0.84] | 512 | 681 | 0.952 | 0.932 [0.91, 0.95] | 512 |
| gpt2-medium | 3628 | 0.900 | 0.859 [0.83, 0.89] | 512 | 2438 | 0.932 | 0.955 [0.94, 0.97] | 512 |
| gpt2-large | 872 | 0.905 | 0.814 [0.78, 0.85] | 512 | 1043 | 0.966 | 0.969 [0.95, 0.98] | 512 |
| pythia-1.4b | 831 | 0.900 | 0.818 [0.79, 0.85] | 512 | 699 | 0.961 | 0.957 [0.94, 0.97] | 512 |
| pythia-2.8b | 594 | 0.908 | 0.811 [0.78, 0.85] | 512 | 468 | 0.937 | 0.918 [0.89, 0.94] | 512 |
| pythia-6.9b | 744 | 0.916 | 0.750 [0.71, 0.79] | 384 | 510 | 0.937 | 0.901 [0.87, 0.93] | 384 |
| llama-7b | 1422 | 0.915 | 0.839 [0.80, 0.88] | 384 | 536 | 0.910 | 0.922 [0.90, 0.95] | 384 |
| llama-13b | 1128 | 0.905 | 0.891 [0.86, 0.93] | 320 | 280 | 0.943 | 0.969 [0.95, 0.98] | 320 |
| llama-70b | 109 | 0.916 | 0.880 [0.80, 0.97] | 192 | 114 | 0.928 | 0.880 [0.80, 0.96] | 192 |

- One-at-a-time (Eq. 9): mean phi 0.830 (95% CI 0.816-0.844); test minus val: mean -0.078, range -0.166 to -0.015
- Learned gates: mean phi 0.934 (95% CI 0.923-0.945); test minus val: mean -0.007, range -0.048 to 0.026
- Gain from gates: 0.104 (95% CI 0.086-0.121); higher on 8 of 9 models, within 0.005 on 1.

## 4. Context leakage (modular arithmetic, gate circuits)

`answer` intervenes only where the answer is predicted; `all` at every token. `strict` also replaces the part of the residual the transcoder does not reconstruct.

| Model | layers with transcoder | answer/clean | answer/strict | all/clean | all/strict | empty circuit |
|---|---|---|---|---|---|---|
| gpt2-small | 12 | 0.93 | 0.11 | 0.01 | 0.01 | 0.01 |
| gpt2-medium | 24 | 0.96 | 0.04 | 0.01 | 0.00 | 0.01 |
| gpt2-large | 18 | 0.97 | 0.33 | 0.01 | 0.00 | 0.03 |
| pythia-1.4b | 12 | 0.96 | 0.35 | 0.00 | 0.01 | 0.01 |
| pythia-2.8b | 8 | 0.92 | 0.04 | 0.01 | 0.01 | 0.01 |
| pythia-6.9b | 8 | 0.90 | 0.01 | 0.01 | 0.02 | 0.02 |
| llama-7b | 8 | 0.92 | 0.02 | 0.11 | 0.00 | 0.00 |
| llama-13b | 5 | 0.97 | 0.69 | 0.03 | 0.04 | 0.00 |
| llama-70b | 4 | 0.88 | 0.21 | 0.05 | 0.04 | 0.01 |

The Llama-2 13B discrepancy (high strict score) disappears once every position is intervened on: the untouched layers between its 5 instrumented layers recompute the answer from the clean context.

## 5. Equal-size comparison over all circuits

| Model | Task | nodes | HAGD-G | Attr. patching | Grad x act | Random (mean) | percentile vs random |
|---|---|---|---|---|---|---|---|
| gpt2-small | mod_arith | 681 | 0.93 | 0.79 | 0.80 | 0.02 | 1.00 |
| gpt2-small | sorting | 3053 | 0.92 | 0.69 | 0.86 | 0.00 | 1.00 |
| gpt2-small | factual_qa | 732 | 0.95 | 0.95 | 0.97 | 0.88 | 1.00 |
| gpt2-medium | mod_arith | 2438 | 0.96 | 0.78 | 0.81 | 0.01 | 1.00 |
| gpt2-medium | sorting | 8091 | 0.43 | 0.42 | 0.41 | 0.18 | 1.00 |
| gpt2-medium | factual_qa | 2869 | 0.98 | 0.95 | 0.97 | 0.84 | 1.00 |
| gpt2-large | mod_arith | 1043 | 0.97 | 0.66 | 0.94 | 0.04 | 1.00 |
| gpt2-large | sorting | 4079 | 0.61 | 0.00 | 0.00 | 0.00 | 1.00 |
| gpt2-large | factual_qa | 1998 | 0.97 | 0.94 | 0.98 | 0.86 | 1.00 |
| gpt2-large | hellaswag | 8192 | 0.70 | 0.71 | 0.73 | 0.71 | 0.20 |
| pythia-1.4b | mod_arith | 699 | 0.96 | 0.65 | 0.88 | 0.02 | 1.00 |
| pythia-1.4b | sorting | 3053 | 0.94 | 0.43 | 0.17 | 0.00 | 1.00 |
| pythia-1.4b | parity | 197 | 0.98 | 0.71 | 0.67 | 0.62 | 1.00 |
| pythia-1.4b | factual_qa | 5394 | 0.93 | 0.92 | 0.92 | 0.89 | 1.00 |
| pythia-1.4b | hellaswag | 6232 | 0.61 | 0.61 | 0.61 | 0.61 | 0.00 |
| pythia-2.8b | mod_arith | 468 | 0.92 | 0.58 | 0.71 | 0.01 | 1.00 |
| pythia-2.8b | sorting | 1423 | 0.96 | 0.09 | 0.01 | 0.00 | 1.00 |
| pythia-2.8b | parity | 89 | 0.98 | 1.00 | 0.49 | 0.49 | 1.00 |
| pythia-2.8b | factual_qa | 3596 | 0.90 | 0.90 | 0.89 | 0.89 | 0.60 |
| pythia-2.8b | winogrande | 18 | 0.84 | 0.82 | 0.80 | 0.83 | 0.60 |
| pythia-2.8b | hellaswag | 4152 | 0.56 | 0.56 | 0.56 | 0.56 | 0.00 |
| pythia-6.9b | mod_arith | 510 | 0.90 | 0.60 | 0.72 | 0.02 | 1.00 |
| pythia-6.9b | sorting | 1423 | 0.95 | 0.17 | 0.26 | 0.00 | 1.00 |
| pythia-6.9b | parity | 130 | 0.99 | 0.66 | 0.49 | 0.48 | 1.00 |
| pythia-6.9b | factual_qa | 3596 | 0.89 | 0.87 | 0.88 | 0.87 | 0.85 |
| pythia-6.9b | winogrande | 3596 | 0.82 | 0.84 | 0.88 | 0.87 | 0.05 |
| pythia-6.9b | hellaswag | 4152 | 0.59 | 0.59 | 0.59 | 0.59 | 0.00 |
| llama-7b | mod_arith | 536 | 0.92 | 0.27 | 0.18 | 0.00 | 1.00 |
| llama-7b | sorting | 553 | 0.97 | 0.00 | 0.00 | 0.00 | 1.00 |
| llama-7b | parity | 1 | 0.98 | 1.00 | 0.98 | 0.93 | 0.95 |
| llama-7b | factual_qa | 2034 | 0.88 | 0.77 | 0.78 | 0.75 | 1.00 |
| llama-7b | winogrande | 1331 | 0.81 | 0.84 | 0.89 | 0.78 | 0.85 |
| llama-7b | hellaswag | 3596 | 0.61 | 0.62 | 0.62 | 0.61 | 0.55 |
| llama-13b | mod_arith | 280 | 0.97 | 0.01 | 0.03 | 0.00 | 1.00 |
| llama-13b | sorting | 303 | 0.91 | 0.00 | 0.00 | 0.00 | 1.00 |
| llama-13b | factual_qa | 1269 | 0.82 | 0.74 | 0.74 | 0.73 | 1.00 |
| llama-13b | winogrande | 1598 | 0.72 | 0.74 | 0.73 | 0.76 | 0.08 |
| llama-13b | hellaswag | 2592 | 0.50 | 0.50 | 0.50 | 0.50 | 0.00 |
| llama-70b | mod_arith | 114 | 0.88 | 0.25 | 0.01 | 0.02 | 1.00 |
| llama-70b | factual_qa | 733 | 0.90 | 0.87 | 0.88 | 0.85 | 1.00 |
| llama-70b | winogrande | 733 | 0.71 | 0.68 | 0.65 | 0.67 | 0.88 |

- HAGD-G minus attribution patching: mean 0.233; HAGD-G higher on 29 of 37 circuits (two-sided sign test p = 7.5e-04)
- HAGD-G minus grad x activation: mean 0.237; HAGD-G higher on 29 of 36 circuits (two-sided sign test p = 3.1e-04)
- HAGD-G above every random draw on 27 of 41 circuits (draws per circuit: [8, 12, 20]; 12 for Llama-2 13B and 8 for Llama-2 70B, 20 otherwise)

## 6. Cross-architecture transfer (Eq. 11)

| Source | Target | Task | tau | tau (top-64) | tau (clusters) |
|---|---|---|---|---|---|
| gpt2-large | pythia-2.8b | mod_arith | 0.050 | 0.028 | 0.145 |
| gpt2-large | pythia-2.8b | factual_qa | 0.027 | 0.000 | 0.188 |
| gpt2-large | llama-7b | mod_arith | 0.029 | 0.008 | 0.056 |
| gpt2-large | llama-7b | factual_qa | 0.013 | 0.000 | 0.078 |
| pythia-2.8b | llama-7b | mod_arith | 0.016 | 0.005 | 0.026 |
| pythia-2.8b | llama-7b | factual_qa | 0.010 | 0.019 | 0.016 |
| pythia-2.8b | llama-7b | winogrande | 0.000 | 0.036 | 0.000 |
| llama-7b | llama-13b | mod_arith | 0.060 | 0.081 | 0.077 |
| llama-7b | llama-13b | factual_qa | 0.034 | 0.000 | 0.088 |
| llama-7b | llama-13b | winogrande | 0.046 | 0.000 | 0.229 |
| llama-7b | llama-70b | mod_arith | 0.025 | 0.117 | 0.040 |
| llama-7b | llama-70b | factual_qa | 0.045 | 0.017 | 0.047 |
| llama-7b | llama-70b | winogrande | 0.057 | 0.011 | 0.133 |

13 pairs: tau 0.000-0.060, median 0.029; looser variants at most 0.117 and 0.229.

## 7. Runtime and peak GPU memory (gate extraction, modular arithmetic)

| Model | Eq.9 total s | Gates total s | speed-up | attribution s | hierarchy+search s | gates+validation s | peak GB |
|---|---|---|---|---|---|---|---|
| gpt2-small | 1297 | 63 | 20.7 | 6 | 5 | 52 | 1.8 |
| gpt2-medium | 2212 | 98 | 22.6 | 16 | 4 | 78 | 7.5 |
| gpt2-large | 964 | 115 | 8.4 | 35 | 5 | 75 | 14.7 |
| pythia-1.4b | 979 | 107 | 9.1 | 20 | 5 | 81 | 91.1 |
| pythia-2.8b | 1780 | 154 | 11.6 | 28 | 11 | 115 | 91.1 |
| pythia-6.9b | 1533 | 148 | 10.4 | 54 | 8 | 86 | 27.8 |
| llama-7b | 3829 | 321 | 11.9 | 135 | 17 | 170 | 25.5 |
| llama-13b | 4007 | 484 | 8.3 | 225 | 25 | 234 | 50.5 |
| llama-70b | 4695 | 1000 | 4.7 | 417 | 72 | 511 | 48.0 |

## 8. Theorem 1: search cost O(n^2 log n) on real graphs

- 50 graphs, n = 751-8368 vertices
- recomputed log-log slope of operations: 1.60 (stored 1.60); traversal decisions: 0.99 (stored 0.99)
- operations / (n^2 log2 n): max 0.191, median 0.110; above the bound on 0 of 50 graphs; stored bound equals n^2 log2 n: True
- hierarchy depth / log_b n: 0.95
- The bound is an upper bound and holds on every graph. The measured growth (slope near 1.6) is below n^2 log n, so the bound is loose rather than tight on these graph sizes.

## 9. Interpretability and causal necessity of circuit features (gate circuits)

| Model | Task | nodes | mean purity | concept purity | share of features whose removal hurts | empty circuit phi |
|---|---|---|---|---|---|---|
| gpt2-small | mod_arith | 681 | 1.00 | 1.00 | 0.82 | 0.01 |
| gpt2-small | sorting | 3053 | 0.39 | 0.30 | 0.61 | 0.00 |
| gpt2-small | factual_qa | 732 | 0.60 | 0.54 | 0.81 | 0.87 |
| gpt2-medium | mod_arith | 2438 | 1.00 | 1.00 | 0.71 | 0.01 |
| gpt2-medium | sorting | 8091 | 0.40 | 0.30 | 0.54 | 0.00 |
| gpt2-medium | factual_qa | 2869 | 0.59 | 0.54 | 0.51 | 0.79 |
| gpt2-large | mod_arith | 1043 | 1.00 | 1.00 | 0.69 | 0.03 |
| gpt2-large | sorting | 4079 | 0.33 | 0.20 | 0.99 | 0.00 |
| gpt2-large | factual_qa | 1998 | 0.57 | 0.52 | 0.66 | 0.84 |
| gpt2-large | hellaswag | 8192 | 0.29 | 0.21 | 0.40 | 0.72 |
| pythia-1.4b | mod_arith | 699 | 1.00 | 1.00 | 0.84 | 0.01 |
| pythia-1.4b | sorting | 3053 | 0.33 | 0.23 | 0.67 | 0.00 |
| pythia-1.4b | parity | 197 | 1.00 | 1.00 | 0.99 | 0.61 |
| pythia-1.4b | factual_qa | 5394 | 0.61 | 0.60 | 0.49 | 0.80 |
| pythia-1.4b | hellaswag | 6232 | 0.29 | 0.20 | 0.45 | 0.61 |
| pythia-2.8b | mod_arith | 468 | 1.00 | 1.00 | 0.88 | 0.01 |
| pythia-2.8b | sorting | 1423 | 0.31 | 0.21 | 0.68 | 0.00 |
| pythia-2.8b | parity | 89 | 1.00 | 1.00 | 0.99 | 0.49 |
| pythia-2.8b | factual_qa | 3596 | 0.58 | 0.56 | 0.49 | 0.79 |
| pythia-2.8b | winogrande | 18 | 0.29 | 0.22 | 0.83 | 0.82 |
| pythia-2.8b | hellaswag | 4152 | 0.27 | 0.18 | 0.43 | 0.54 |
| pythia-6.9b | mod_arith | 510 | 1.00 | 1.00 | 0.83 | 0.02 |
| pythia-6.9b | sorting | 1423 | 0.29 | 0.17 | 0.63 | 0.00 |
| pythia-6.9b | parity | 130 | 1.00 | 1.00 | 0.92 | 0.48 |
| pythia-6.9b | factual_qa | 3596 | 0.59 | 0.58 | 0.46 | 0.79 |
| pythia-6.9b | winogrande | 3596 | 0.32 | 0.18 | 0.38 | 0.86 |
| pythia-6.9b | hellaswag | 4152 | 0.28 | 0.19 | 0.40 | 0.56 |
| llama-7b | mod_arith | 536 | 0.67 | 0.65 | 0.85 | 0.00 |
| llama-7b | sorting | 553 | 0.69 | 0.76 | 0.77 | 0.00 |
| llama-7b | parity | 1 | 1.00 | 1.00 | 1.00 | 0.92 |
| llama-7b | factual_qa | 2034 | 0.43 | 0.32 | 0.86 | 0.75 |
| llama-7b | winogrande | 1331 | 0.26 | 0.14 | 0.67 | 0.75 |
| llama-7b | hellaswag | 3596 | 0.20 | 0.09 | 0.59 | 0.53 |
| llama-13b | mod_arith | 280 | 0.68 | 0.69 | 0.75 | 0.00 |
| llama-13b | sorting | 303 | 0.74 | 0.83 | 0.74 | 0.00 |
| llama-13b | factual_qa | 1269 | 0.48 | 0.41 | 0.84 | 0.70 |
| llama-13b | winogrande | 1598 | 0.27 | 0.13 | 0.54 | 0.76 |
| llama-13b | hellaswag | 2592 | 0.22 | 0.11 | 0.48 | 0.49 |
| llama-70b | mod_arith | 114 | 0.55 | 0.51 | 0.95 | 0.01 |
| llama-70b | factual_qa | 733 | 0.40 | 0.26 | 0.57 | 0.82 |
| llama-70b | winogrande | 733 | 0.36 | 0.24 | 0.52 | 0.69 |

Mean feature purity over 41 circuits: 0.57 (range 0.20-1.00).

