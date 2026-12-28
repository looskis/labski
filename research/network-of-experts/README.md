# Cross-Family Network of Experts & 32 KB Latent-Space Bridges on Four DGX Sparks

This study measures **when** and **how efficiently** small, heterogeneous open-weight model families multiply intelligence across multiple local nodes — targeting resource-constrained edge clusters where running a single monolithic frontier checkpoint is infeasible.

Across five controlled experiments on **four NVIDIA DGX Sparks (Grace Blackwell GB10, 121 GiB unified RAM each)**, we evaluate:
1. **100% Official GPQA Diamond (`198/198`) & AIME 2025 (`30/30`)** with blinded, anonymized, SHA-256 shuffled cross-family judging.
2. **Direction A — Unsupervised Uncertainty-Gated Cascade:** using live token-level Shannon entropy (`top_logprobs=5`) to cut multi-node compute by `2.4×` without losing accuracy.
3. **Direction B — Mid-Stream "Interrupt & Steer" Co-Solving:** compact mid-derivation peer critiques (`-76%` tokens vs late debate) and emergent solves.
4. **Direction C — Trainable `32 KB` BF16 Cross-Family Latent Bridges:** both **silent continuous latent looping (`K = 0 → 3`)** and **CoT-capable KV-prefix decoding** between frozen `Qwen/Qwen3-4B` (`d=2560`) and frozen `microsoft/Phi-4-mini-reasoning` (`3.8B`, `d=3072`) with **zero English tokens exchanged**.
5. **Direction D — Peer-Matched 3-Family Swarm on Unsaturated Olympiad Math (`HMMT Feb 2025`, `Omni-MATH Hard ≥ 7.0`, and `AIME 2025` Intervention):** replacing weak `Gemma 4` with Thinking Machines `Inkling 2 Mini`.

All raw per-item predictions, token counts, confidence intervals, and exact two-sided McNemar $p$-values are stored in [`results/`](results/).

---

## Executive Summary of Findings

| Experiment | Benchmark (`n`) | Best Solo | Multi-Node Result | Lift & Exact McNemar $p$ | Communication Cost |
|---|---:|---:|---:|---:|---|
| **Baseline Blinded 3-Fam** | GPQA Diamond (`198/198`) | `82.32%` (`163/198` tie) | **`87.88%`** (`174/198`) | **`+5.56 pp`** (`p=0.0127` vs Muse, `p=0.0266` vs Qwen4) | `~11,307` text tok/q (`100%`) |
| **Dir A · Uncertainty Cascade** | GPQA (`198`) / AIME (`30`) | `82.3%` / `63.3%` | **`87.88%` / `80.00%`** | Same `174/198` at **`42%` compute** (`AUROC 0.82 / 0.89`) | `~5,364` tok/q (`2.4×` cheaper) |
| **Dir B · Mid-Stream Steer** | 50 Hardest GPQA (`50`) | `32.0%` (`16/50` tie) | **`44.0%`** (`22/50`) · `3` emerg | `+12.0 pp` over solos (`54%` late debate ceiling) | `3,988` tok/q (`−75.7%` vs late) |
| **Dir C · Latent Loops (`K=3`)** | MMLU-Pro (`200`) + OOD GPQA (`198`) | `38.19%` (`36.43%` K=0 ens) | **`41.46%`** (`165/398`) · `33` emerg | **`+5.03 pp`** vs `K=0` ens (`p=0.059`); Phi-4 **`+7.29 pp`** | **`32–96 KB` BF16 (`0` text tok!)** |
| **Dir C · CoT KV-Prefix Bridge** | MATH-500 L4–5 (`50`) / OOD GPQA (`50`) | `2.0%` Phi-4 / `18.0%` Qwen3 | **`18.0%` Phi-4 (`9×`)** / `24.0%` GPQA | **`+16.0 pp`** (`+8/−0`, **`p=0.0078`**); Qwen3 `−42%` CoT tok | **`32 KB` BF16** (`0%` decode overhead) |
| **Dir D · Peer-Matched Swarm** | HMMT Feb 2025 (`30/30`) | `53.33%` (`16/30` tie) | **`76.67%`** (`23/30`) | **`+23.34 pp`** (`p=0.0391` vs Muse, **`p=0.0156`** vs Qwen4) | Captures `87.5%` of `24/30` oracle |

---

## 1. Official GPQA Diamond (`198/198`) & AIME 2025 (`30/30`) Blinded 3-Family Study

- **Models (Q4 GGUF via `llama.cpp` CUDA 13):** `Meta Muse Glimmer 1.5 30B` (`UD-Q4_K_XL`), `Alibaba Qwen4 35B A3B` (`UD-IQ4_XS`), `Google Gemma 4 26B-A4B` (`UD-Q4_K_M`).
- **Blinding protocol:** All model identities are stripped and candidate derivations are presented as `Derivation 1..3` in deterministic SHA-256 permuted order per question ([`scripts/blinded_judge_3fam.py`](scripts/blinded_judge_3fam.py)).
- **Raw results:** [`results/gpqa198_aime30_blinded_3fam.json`](results/gpqa198_aime30_blinded_3fam.json)

### Official GPQA Diamond (`n = 198`, 0 missing)

| System | Score | 95% Wilson CI | vs Muse (`p`) | vs Qwen4 (`p`) |
|---|---:|---:|---:|---:|
| Solo Google Gemma 4 26B-A4B (Q4) | `125/198 (63.13%)` | `56.22–69.54%` | `+13/−51 (p<0.0001)` | `+9/−47 (p<0.0001)` |
| Solo Meta Muse Glimmer 1.5 30B (Q4) | `163/198 (82.32%)` | `76.41–87.01%` | baseline | `+16/−16 (p=1.0000)` |
| Solo Alibaba Qwen4 35B A3B (Q4) | `163/198 (82.32%)` | `76.41–87.01%` | `+16/−16 (p=1.0000)` | baseline |
| 3-Family Majority Vote (Zero Judge) | `169/198 (85.35%)` | `79.76–89.60%` | `+12/−6 (p=0.2379)` | `+10/−4 (p=0.1796)` |
| Blinded Cross-Family (Gemma 4 Judge) | `159/198 (80.30%)` | `74.21–85.24%` | `+14/−18 (p=0.5966)` | `+8/−12 (p=0.5034)` |
| Blinded Cross-Family (Qwen4 Judge) | `170/198 (85.86%)` | `80.32–90.03%` | `+17/−10 (p=0.2478)` | `+9/−2 (p=0.0654)` |
| Blinded 3-Family Symmetric Council | `172/198 (86.87%)` | `81.45–90.88%` | `+16/−7 (p=0.0931)` | `+11/−2 (p=0.0225)` |
| **Blinded 2-Judge Council (`M+Q+Maj`)** | **`173/198 (87.37%)`** | `82.03–91.30%` | **`+15/−5 (p=0.0414)`** | **`+12/−2 (p=0.0129)`** |
| **Blinded Cross-Family (`Muse Judge`)** | **`174/198 (87.88%)`** | `82.60–91.72%` | **`+14/−3 (p=0.0127)`** | **`+16/−5 (p=0.0266)`** |
| *3-Family Oracle Union (Ceiling)* | *`182/198 (91.92%)`* | *`87.28–94.97%`* | *`+19/−0`* | *`+19/−0`* |

- **Epoch AI `gpqa_diamond.csv` placement (363 models, Dec 27, 2026):** Climbs **~57 ranks**, from **`#158/363`** (`82.32%`) to **tied `#100/363`** (`87.88%`, top `27.5%`).
- **Slice-bias check:** First 50 items (`#0–#49`) scored `90.00%` vs `86.00%` solo Muse (`+4.00 pp`); remaining 148 items (`#50–#197`) scored `87.16%` vs `82.43%` solo Qwen4 (`+4.73 pp`).
- **Emergent solves (`0/3` solo → `PASS`):** 2 items (`#108` solved by Muse Judge; `#131` solved by Muse Judge, Qwen4 Judge, and both councils).

### Official AIME 2025 (`n = 30`, 0 missing) — Boundary Condition
- `Solo Muse 30B`: **`26/30 (86.67%)`**; `Solo Qwen4 35B`: `19/30 (63.33%, +0/−7)`; `Solo Gemma 4 26B`: `7/30 (23.33%, +0/−19)`.
- **Zero orthogonality:** `3-Family Oracle Union = 26/30 (86.67%)` (zero problems solved by peers that Muse missed). Blinded councils dipped by 1 problem (`25/30 = 83.33%`, `p = 1.0`) and `Gemma 4 Judge` collapsed to `9/30 (30.0%)`.

---

## 2. Direction A — Unsupervised Uncertainty-Gated Cascade

- **Script & Data:** [`scripts/dir_a_uncertainty_cascade.py`](scripts/dir_a_uncertainty_cascade.py) · [`results/dir_a_uncertainty_cascade.json`](results/dir_a_uncertainty_cascade.json)
- Full 3-family text debate burned **`11,307 tok/q`** on GPQA (`50.5%` from `Gemma 4` alone) and **`16,983 tok/q`** on AIME.
- Running `Qwen4 35B A3B` (only `3B` active params) first with `logprobs: true, top_logprobs: 5` yields an unsupervised uncertainty score (`z(tokens) + z(mean_H) + z(high_H_frac)`) that predicts clean Phase-1 `Qwen4` errors and `M≠Q` disagreements with:
  - **GPQA (`198/198`):** `AUROC = 0.763` (errors) / **`0.818`** (`M≠Q` disagreements).
  - **AIME (`30/30`):** **`AUROC = 0.885`** (both errors and disagreements).
- **Pareto sweet spot:** Waking `Muse 30B` only on the top **`70%`** uncertain GPQA queries (and judging only on `M≠Q`) reproduces the **exact full `174/198 (87.88%)` score (`42/42` disagreements caught) at `42%` of 3-family compute (`5,364 tok/q`, `2.4×` cheaper)**. On AIME, waking `Muse` on only the top **`40%`** captures `100%` of the cascade gain (`63.3% → 80.0%`) at **`39%`** compute.

---

## 3. Direction B — Mid-Stream "Interrupt & Steer" Co-Solving

- **Script & Data:** [`scripts/dir_b_midstream_steer.py`](scripts/dir_b_midstream_steer.py) · [`results/dir_b_midstream_steer.json`](results/dir_b_midstream_steer.json)
- Evaluated on the **50 hardest GPQA Diamond items** (`42` `M≠Q` disagreements + all `16` `0/3`-solo-fail items).
- Primary model generates a `640`-token checkpoint → if unfinished or `mean_H > 0.22 bits`, peer sends a compact `≤512`-token mid-stream surgical critique → primary completes with unclipped non-thinking wrapup.
- **Results on the 50 hardest items:**
  - `Solo Muse` & `Solo Qwen4`: `16/50 (32.0%)` each.
  - **Mid-Stream `Q←M`:** `21/50 (42.0%)` (`+10.0 pp`) at `3,774 tok/q` (**`77.0%`** fewer tokens than late 3-family debate's `16,430 tok/q`), unlocking **`3` emergent solves** out of the 16 `0/3`-solo items (vs `2` for late debate).
  - **Mid-Stream `M←Q`:** **`22/50 (44.0%)`** (`+12.0 pp`) at `3,988 tok/q` (**`75.7%`** token savings; splices to `169/198 = 85.35%` across full GPQA).
  - **Tradeoff:** Late full-context blinded judging still reaches `27/50 (54.0%)` (`+10 pp` higher ceiling) at `4.1×` the token cost.

---

## 4. Direction C — Trainable `32 KB` BF16 Cross-Family Latent Bridges

Two frozen heterogeneous models from completely different families, tokenizers, and hidden dimensions (**`7.8B` combined** — fits in `< 5 GB` total Q4 on edge hardware):
- **Model A:** `Qwen/Qwen3-4B` (`4.0B`, `d=2560`, `L=36`, taps `[18, 27, 35]`)
- **Model B:** `microsoft/Phi-4-mini-reasoning` (`3.8B`, `d=3072`, `L=32`, taps `[16, 24, 31]`)

Both models remain **100% frozen**. A Perceiver compressor maps `[L/2, 3L/4, L-1]` hidden states into **`M = 16` continuous thought tokens of width `d_bridge = 1024` in BF16 = `32,768 bytes` (`32 KB/hop`, `~6.5 µs` serialization on 40 Gbps USB4)** with **zero English text exchanged**.

### 4a. Bidirectional Silent Continuous Latent Loops (`K = 0 → 3`)
- **Script & Data:** [`scripts/dir_c_latent_loops.py`](scripts/dir_c_latent_loops.py) · [`results/dir_c_latent_loops.json`](results/dir_c_latent_loops.json)
- Trained ONLY the `81.37M`-param gated cross-attention bridge on `1,600` disjoint `MMLU-Pro STEM` train items (2 epochs, 400 steps, zero-initialized residual gates `tanh(α_0) = 0`). Zero-init sanity check verified `K=0 == K=1..3` identically before step 1.
- **Strictly Held-Out Results (Zero Leakage):**

| Setting | Wire / Query | Held-Out MMLU-Pro STEM (`200`) | Zero-Shot OOD GPQA (`198`) | Pooled (`398`) | Emergent (`0/2 → PASS`) |
|---|---:|---:|---:|---:|---:|
| `K=0` Solo Qwen3-4B (`A`) | `0 KB` | `85/200 (42.50%)` | `67/198 (33.84%)` | `152/398 (38.19%)` | `0` |
| `K=0` Solo Phi-4-mini (`B`) | `0 KB` | `64/200 (32.00%)` | `55/198 (27.78%)` | `119/398 (29.90%)` | `0` |
| `K=0` Unbridged Ensemble | `0 KB` | `81/200 (40.50%)` *(−2.0 pp)* | `64/198 (32.32%)` *(−1.5 pp)* | `145/398 (36.43%)` | `0` |
| `K=1` Bridged `A←B` | `32 KB` | `90/200 (45.00%)` | `72/198 (36.36%)` | `162/398 (40.70%)` | `30` |
| `K=2` Bridged `B←A` | `64 KB` | **`83/200 (41.50%, +9.50 pp!)`** | **`65/198 (32.83%, +5.05 pp!)`** | **`148/398 (37.19%, +7.29 pp)`** | **`34`** |
| **`K=3` Silent Loop `A←B`** | **`96 KB`** | **`92/200 (46.00%)`** | **`73/198 (36.87%)`** | **`165/398 (41.46%)`** | **`33`** |

- On pooled `n = 398`, `K=3` beat naive `K=0` ensembling by **`+5.03 pp`** (`+61/−41`, `p = 0.0594`) while naive ensembling hurt.
- **Mechanistic finding:** Learned residual gates opened predominantly at **mid-depth (`L/2`: `0.0086–0.0090`)** while staying near zero at `L-1` (`0.0001–0.0006`) — showing cross-family fusion happens inside intermediate reasoning layers rather than surface logits.

### 4b. CoT-Capable KV-Prefix Latent Bridge (Autoregressive `model.generate`)
- **Script & Data:** [`scripts/dir_c_cot_kv_prefix_bridge.py`](scripts/dir_c_cot_kv_prefix_bridge.py) · [`results/dir_c_cot_kv_prefix_bridge.json`](results/dir_c_cot_kv_prefix_bridge.json)
- Projects the peer's `32 KB` `TARSKIL1` latent packet **once at prefill** into 16 continuous prefix embeddings (`49.97M` trainable params, `100.0 MB` BF16 checkpoint) trained on `800` disjoint `OpenR1-Math-220k` verified CoT traces (`cot_loss: 1.3007 → 0.9021`).
- **Held-Out `MATH-500 Level 4–5` (`n = 50`, `max_new_tokens = 768`):**
  - **`Phi-4-mini ← 32 KB z_Qwen3`:** Jumped **`9×`** from `1/50 (2.0%)` → **`9/50 (18.0%)`** (**`+8/−0`, exact two-sided McNemar `p = 0.0078`**, zero regressions, `4` emergent CoT solves).
  - **`Qwen3-4B ← 32 KB z_Phi4`:** Matched `9/50 (18.0%)` while **cutting CoT length by `42.0%`** (`751.2 → 435.8` tok/q) and unlocking `5` emergent CoT solves.
- **Zero-Shot OOD `GPQA Diamond` (`n = 50`, trained ONLY on math CoT):**
  - **`Qwen3-4B ← 32 KB z_Phi4`:** `11/50 (22.0%)` → **`12/50 (24.0%)`** at **zero decode speed overhead (`110.3 → 110.6 tok/s`)**, unlocking **`7` emergent solves**.
  - **`Phi-4-mini ← 32 KB z_Qwen3`:** `5/50 (10.0%)` → **`7/50 (14.0%)`** (`100.8 tok/s` batch), unlocking **`5` emergent solves**.

---

## 5. Direction D — Peer-Matched 3-Family Swarm on Unsaturated Olympiad Math

- **Script & Data:** [`scripts/dir_d_peer_swarm_olympiad.py`](scripts/dir_d_peer_swarm_olympiad.py) · [`results/dir_d_peer_swarm_olympiad.json`](results/dir_d_peer_swarm_olympiad.json)
- **Models:** `Meta Muse Glimmer 1.5 30B` + `Alibaba Qwen4 35B A3B` + **`Thinking Machines Inkling 2 Mini` (`UD-Q4_K_XL`)** (replacing weak `Gemma 4`).

| Benchmark (`n`) | Solo Muse | Solo Qwen4 | Solo Inkling | 3-Fam Oracle | Blinded 3-Fam Council | Lift vs Best Solo |
|---|---:|---:|---:|---:|---:|---|
| **`HMMT Feb 2025` (`30`)** | `16/30 (53.33%)` | `16/30 (53.33%)` | `11/30 (36.67%)` | `24/30 (80.00%)` | **`23/30 (76.67%)`** | **`+23.34 pp` (`+8/−1 p=0.0391` vs Muse; `+7/−0 p=0.0156` vs Qwen4!)** |
| **`Omni-MATH Hard ≥ 7.0` (`50`)** | `26/50 (52.00%)` | `17/50 (34.00%)` | `8/50 (16.00%)` | `28/50 (56.00%)` | `25/50 (50.0%)` / `27/50 (54.0%)` Maj | `+2.0 pp` Maj · **`2` emergent solves** (`#17`, `#30`) |
| **`AIME 2025` (`30`, intervention)** | `26/30 (86.67%)` | `19/30 (63.33%)` | `16/30 (53.33%)` | `26/30 (86.67%)` | **`26/30 (86.67%)`** | `0.0 pp` — **eliminated `−1` Gemma 4 drag** (`14/14` unanimous) |

**The Empirical Scaling Law:** Multi-node cross-family arbitration produces statistically significant super-linear gains when peer families are **capability-matched within `~20 pp` and orthogonal in error profiles** (`HMMT`: `+23.34 pp`, `p = 0.0156/0.0391`; `GPQA`: `+5.56 pp`, `p = 0.0127/0.0266`). When a single specialist dominates by `>20 pp` with zero unique peer wins (`AIME 2025`), domain-routing directly to the specialist beats uncalibrated debate.

---

## Reproducing

All inference scripts target standard OpenAI-compatible `llama-server` endpoints via environment variables (`MUSE_URL`, `QWEN4_URL`, `GEMMA4_URL`, `INKLING_URL`, defaulting to `http://127.0.0.1:...`), and all PyTorch latent-bridge scripts run on a single NVIDIA DGX Spark (`nvcr.io/nvidia/pytorch`, CUDA 13+, BF16) using open Hugging Face datasets (`TIGER-Lab/MMLU-Pro`, `open-r1/OpenR1-Math-220k`, `HuggingFaceH4/MATH-500`, `MathArena/hmmt_feb_2025`, `KbsdJames/Omni-MATH`, `MathArena/aime_2025`) plus `Idavidrein/gpqa` (gated; not redistributed here).

The OS-level production primitives distilled from these findings (entropy-gated cascade, `20 pp` peer-orthogonality router, and `TARSKIL1` `32 KB` latent wire framing) live in the companion Tarski OS repository (`tarskid/crates/tarski-infer`).
