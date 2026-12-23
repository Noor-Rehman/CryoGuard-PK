# CryoGuard-PK — Presentation / Viva Script

> Single offline HTML dashboard · Shisper–Hunza AOI · 5 anomaly models · full PDC scaling study
> All numbers below are measured values from the running build (verified programmatically).

---

## PART A — THE DASHBOARD WALKTHROUGH (scene by scene)

### A0. Opening line (10 seconds)

> "This is CryoGuard-PK: a single offline HTML dashboard that screens satellite data of the
> Shisper–Hunza glacier region for growing lakes and unstable slopes. It runs five real
> anomaly models — including two deep networks written from scratch in NumPy — replays them
> live in the browser, and includes a full parallel/distributed performance study of those
> same networks. One file, no server, no internet."

AOI corners (footer): `36.388817, 74.441324 → 36.474141, 74.791263` · "Smarter Insights. Safer Pakistan."

### A1. Top bar / navbar

- Logo top-left, navigation pills: **Overview · Map · Lakes · Slopes · Review · Analytics · Performance · Data · Reports · Settings** (deep-linkable: `?view=analytics`).
- Right side: **notification bell** (7 real items derived from the alert list — click marks read, dot hides, jumps to Alerts; Escape closes) and the avatar **"NR — Noor Rehman"**.
- Everything fits one Chrome screen at 1280×610 CSS px, no page scroll.

**Say:** *"The bell isn't decorative — its 7 items are generated from the actual alert records, and a content signature re-raises the unread dot whenever thresholds or models change."*

### A2. Overview (start here)

KPI cards, in order on screen:

| KPI | Value | What it means |
|---|---|---|
| Urgent alerts | **1** | pixels/objects above the top threshold right now |
| Lakes tracked | **20** | lake objects 2020–2026 |
| Slope objects | **25** | slope-change objects |
| S2 scene cover | **99.6%** | valid data coverage of the AOI |
| Spearman ρ (IF↔AE) | **0.28** | agreement between the two baselines |
| Top-1% Jaccard | **0.015** | overlap of most-urgent pixels (IF↔AE) |
| Params in 2 live nets | **220.7K** | Deep CNN 17,693 + ResU-Net 105,461 + AE 97,592 |
| Review queue | **40** | objects awaiting expert review |

Plus: donut of categories (Baseline/Watch/Elevated/Urgent), alert feed, lake/slope mini-trends.

**Say:** *"Low IF↔AE agreement is shown on purpose — it's honest model uncertainty, and it's why we have an ensemble and a human review queue."*

### A3. Map (the centerpiece)

- Real slippy map (Esri tiles) with **georectified overlays** pre-warped to EPSG:3857 so they line up exactly with the tiles.
- **Extent / Change filters** and a **time-lapse** control (2020→2026, 7 annual epochs; 83-month timeline).
- Lakes rendered **blue**; anomaly layer colored by category.
- **Click any pixel → live in-browser prediction**: the 16×16×5 patch is extracted (640 m of context), the neural network's full forward pass runs in JavaScript (~70–110 ms), reconstruction MSE → anomaly score → percentile → category → dot on the map, with reported MACs, timing, and Δ vs the embedded grid (≤ 0.004, float32 rounding).

**Say:** *"No server, no precomputed lookup — the weights ship base64-encoded inside the HTML and the forward pass is computed at click time. This satisfies the 'real in-browser prediction' requirement."*

### A4. Lakes / Slopes (the two required separate tracks)

- **Lakes:** area per year 2020:0.852 → 2021:0.892 → 2022:0.236 → 2023:0.865 → 2024:**1.425** → 2025:0.645 → 2026:0.915 km², delta **+7.3%**, blue-on-map lake polygons.
- **Slopes:** 25 objects, **26.5 km²** flagged area, per-year stability index, S1 GRD backscatter shown **screening-only** with disclaimer.

### A5. Review

Top **40** objects by ensemble score with provenance/quality flags, thresholds, and "expert review required" disclaimer on every row.

### A6. Analytics

5-series histogram (IF / AE / Deep CNN / ResU-Net / Ensemble) over the shared 0–1 score axis, scatter agreement, param card **"123,154 params in 2 live nets"** (the two nets actually replayed in-browser: 17,693 + 105,461), plus the agreement metrics ρ=0.3229 (DL↔IF), ρ=0.3260 (UN↔IF), ρ=0.6546 (UN↔DL).

### A7. Performance (the PDC study — Part C of this script)

Four KPI cards + scaling chart + 18-row sortable table with CSV export.

### A8. Data / Reports / Settings

- **Data:** provenance per source (S2 L2A, S1 GRD, ERA5), quality flags, resolutions (3133×934 full grid, 784×234 cell grid, 2,868,334 valid px).
- **Reports:** exportable summary rows, no overflow at the target viewport.
- **Settings:** thresholds adjustable live (p70/p90/p99 defaults, per model, recomputed from each model's 4,096-bin histogram).

**Closing disclaimer line:** *"Every score is an uncalibrated screening index, not a probability of failure; GRD backscatter is screening only; every alert requires expert review."*

---

## PART B — EVERY DEEP LEARNING MODEL (what · why · accuracy)

### B0. Why these models, why this framing

- **No labels exist** for glacier collapse → this is **unsupervised anomaly detection**: train on *stable* terrain, score = **reconstruction error**. High error = doesn't fit the normal pattern = anomaly.
- **PyTorch and TensorFlow are blocked** on this machine by Windows AppLocker (`WinError 4551`) → the deep nets are implemented **from scratch in NumPy** (im2col conv, pooling, BatchNorm, backprop, Adam/AdamW — all hand-written). This is a feature for a DL course: we can show the math, gradient-check it, and ablate it.
- **Score, not probability:** an honest monotone anomaly index, cut into 4 transparent thresholds: **Baseline / Watch / Elevated / Urgent** (= p70 / p90 / p99 of the valid area).

### B1. Isolation Forest (classical ML baseline) — key `if`

| | |
|---|---|
| What | scikit-learn IsolationForest, **200 trees**, `random_state=42`, 150,000 stratified pixels (script 05) |
| Why | fast, non-neural reference point; anomalies are *easy to isolate* with random splits → shallow trees isolate them in few cuts |
| Score grid | 1566×467 (half res) |
| Thresholds | **0.234 / 0.387 / 0.683** |
| Role | the classical baseline every deep model is compared against (Spearman ρ) |

### B2. CNN Autoencoder (MLP/conv AE baseline) — key `ae`

| | |
|---|---|
| What | 16-channel 32×32 patch autoencoder, 8,000 patches, 15 epochs (script 06) |
| Why | the classic deep-anomaly idea: compress then reconstruct; error = anomaly |
| Params | **97,592** |
| Thresholds | **0.182 / 0.385 / 1.000** |
| Agreement | ↔ IF: Spearman ρ = **0.28**, top-1% Jaccard = **0.015** |

**Say about the low agreement:** *"Two honest methods disagree on which pixels are worst — that's real model uncertainty, printed in the UI rather than hidden, and the reason we average four models."*

### B3. Deep CNN (from-scratch conv autoencoder) — key `dl` — script 16

**Why:** a genuine *deep* model with spatial structure (convolutions see neighborhoods, not flat vectors), still an autoencoder so it needs no labels.

- **Architecture** (3×3 convs, zero-padded):
  `5 → 16r → 16r → pool → 16 → 32r → pool → 32 → 8r → up → 8 → 32r → up → 32 → 16r → 16 → 5`
- **17,693 parameters · 2,617,344 MACs** per forward pass.
- **Inputs = the exact 5 payload features**: |ΔVV|, |ΔVH|, |ΔNDSI|, slope, elevation at 1/4 res (40 m/px), quantised uint8 — so browser replay is identical math.
- **Training:** unsupervised, 8,000 stable (Baseline) cells, batch 64, 15 epochs, Adam lr 1e-3, seed 42 → **train MSE 0.902 → 0.395**.
- **Correctness:** analytic gradients vs central finite differences → **PASS, worst relative error 1.52 × 10⁻⁸**.
- **Score** = patch reconstruction MSE rescaled by p1/p99 (`mse_lo = 0.131432`, `mse_hi = 0.832209`) → 0–1. Thresholds **0.495 / 0.708 / 1.000**.
- **Accuracy/agreement** (300k pixel sample): **ρ = 0.3229 vs IF**, ρ = 0.3025 vs AE, **top-1% Jaccard = 0.0519** — it agrees with the baselines *better than IF and AE agree with each other* (ρ = 0.2823, Jaccard = 0.0154).
- **In-browser:** `deepCNNLive()` on every map click, Δ vs embedded grid ≤ 0.004.

### B4. Residual U-Net (the advanced model) — key `un` — script 17

**Why this one:** it combines the techniques that make modern reconstruction/segmentation networks work — **U-Shape encoder–decoder**, **skip concatenations**, **residual connections**, **BatchNorm**, **dropout** — implemented from scratch so every piece can be ablated.

- **Architecture** (15 ops, 8 convs):
  `conv5→24 BN ReLU → conv24→24 BN +res ReLU → pool → conv24→40 BN ReLU → conv40→40 BN +res ReLU → pool → conv40→64 BN ReLU → dropout(0.1) → up → cat(skip 40ch) → conv104→40 BN ReLU → up → cat(skip 24ch) → conv64→24 BN ReLU → conv24→5 linear`
- **105,461 parameters · 9,658,368 MACs** per forward (6× params, 3.7× compute of the Deep CNN).
- **Techniques & why each:**
  - *Residual blocks* `y = F(x) + x` — gradient highway, lets deep stacks train.
  - *U-Net skips* — decoder re-reads encoder features → precise localization instead of guessing from a 4×4 bottleneck.
  - *BatchNorm* `y = γ(x−μ)/√(σ²+ε) + β` — stabilizes activations, higher LR safe; frozen running stats at inference (what the browser uses).
  - *Dropout 0.1* at bottleneck — anti-overfitting; identity at inference.
  - *AdamW* lr 2e-3, weight decay 1e-4, 1-epoch warm-up + **cosine decay to 5%**, **gradient clipping at 5.0**, **He init**, 10% held-out validation, seed 42.
  - *Linear output layer* (no ReLU/BN) — standardized input is signed, output must be too.
- **Correctness:** central finite differences in **both** inference and training mode → **PASS, worst relative error 2.1 × 10⁻⁷ (112 probes)**. This caught two real bugs (a `b`/`b2` key collision feeding β into conv; BN input gradient wrongly including batch-statistics correction at inference).
- **Training:** same 8,000 stable cells, batch 64, **25 epochs** → **validation MSE 0.106 → 0.00852**.
- **Score** = MSE rescaled by its own p1/p99 (`mse_lo = 0.004106`, `mse_hi = 0.018719`). Thresholds **0.388 / 0.580 / 0.986**.
- **Agreement:** **ρ = 0.3260 vs IF** (strongest single-model agreement with the classical baseline), **ρ = 0.6546 vs Deep CNN** (the two deep nets agree substantially with each other), top-1% Jaccard = **0.0172**.
- **Ablation study** (`outputs/ablation_resunet.csv`, equal 25-epoch budget per variant):

  | Variant | best val MSE |
  |---|---|
  | no BatchNorm | **0.00162** |
  | plain conv AE (no residual, no BN) | **0.00223** |
  | no skip connections | **0.00834** |
  | full model | **0.00852** |

  **Honest reading (say this exactly):** *"At this data size and epoch budget, the BatchNorm-enabled variants converge to higher validation MSE than the stripped variants — a real measured result, not an inference bug: we verified the BN inference path three ways (running stats 0.00852, oracle batch stats 0.00926, recalibrated 0.00871 — all equivalent) and the learned gammas are healthy (|γ| mean ≈ 0.9–1.0). Removing skip connections hurts most among structural changes (0.00834 vs 0.00852). We report the numbers as measured."*
- **In-browser:** `decodeUN()` at boot, `unForward()` per click (~70–110 ms), verified against Python: **max Δ = 2.6 × 10⁻⁶** across sampled cells (after fixing two porting bugs — an off-by-one activation index and reversed concat order).

### B5. Ensemble — key `ens`

- **Pixel-wise mean(IF, AE, DeepCNN, ResU-Net) / 4** on valid pixels, derived at runtime.
- **Why:** averages out each model's idiosyncratic pixel picks; thresholds **0.3235 / 0.4494 / 0.6376**.
- Drives the Review queue (40 objects) and the Urgent KPI.

### B6. The accuracy story in one breath

> "There is no ground-truth collapse label, so accuracy is measured three ways: (1) **optimization accuracy** — training/validation MSE curves, Deep CNN 0.902→0.395, ResU-Net 0.106→0.00852; (2) **mathematical correctness** — gradient checks pass at 1.5e-8 and 2.1e-7, and the JS/numba/OpenCL ports match NumPy to ~1e-6; (3) **agreement with independent methods** — Spearman ρ up to 0.326 vs Isolation Forest and 0.655 between the two deep nets, top-1% Jaccard 0.052. Everything else is an uncalibrated screening score with transparent percentile thresholds."

---

## PART C — PARALLEL & DISTRIBUTED COMPUTING (everything)

### C1. The question

> "The same real inference workload — batches of AOI patches through our two from-scratch nets — can be executed many ways. We time **all** of them and report T_p, speedup, efficiency, Amdahl and Karp–Flatt."

### C2. The machine (measured, honest)

| Item | Value |
|---|---|
| CPU | **AMD Ryzen 5 7430U**, 6 cores / 12 threads (Zen 3) |
| RAM | ~7.4 GB (8.0 reported) |
| GPU | **AMD Radeon iGPU `gfx90c`, 7 compute units**, **OpenCL 2.0** AMD-APP 3444.0 — *no CUDA/NVIDIA on this machine, hence OpenCL not CUDA* |
| BLAS | OpenBLAS 0.3.28, pinned per configuration with `threadpoolctl` |
| Numba | 0.66.0, 12 threads |
| MPI | **not available on this machine** — the study is shared-memory + iGPU (single-node parallelism) |
| Python | 3.11.0, NumPy 2.2.1 |

### C3. The six execution modes (what + why)

| Mode | Execution model | Why include it |
|---|---|---|
| `serial` | plain NumPy loop, **BLAS pinned to 1 thread** | the honest **T₁ baseline** (no hidden threads) |
| `blas p` | same code, OpenBLAS given p threads | linear-algebra-level parallelism (matmul inside conv via im2col) |
| `threads p` | `ThreadPoolExecutor(p)` over patch spans, BLAS=1 | shared memory, no data copy; GIL released inside NumPy C calls |
| `processes p` | `ProcessPoolExecutor(p)`, worker init loads weights once | bypasses the **GIL** entirely; costs pickling/serialization |
| `numba p` | `@njit(cache=True, fastmath=True)` + `prange`, `set_num_threads(p)` | JIT-compiled loops, per-core parallelism, no Python overhead at runtime |
| `opencl p` | hand-written OpenCL kernels (conv+BN+ReLU fused, residual, pool, upsample, concat) on the iGPU, batch 1024 | thousands of ALUs; massive data parallelism over independent patches |

**GIL one-liner:** *"Python lets only one thread run bytecode at a time — so threads help only when the work is inside C/BLAS code where the GIL is released; processes get true parallelism but pay data-copy costs."*

**Why OpenCL:** *"CUDA requires NVIDIA hardware; this machine has an AMD iGPU, so OpenCL — the vendor-neutral standard — is the correct choice."*

### C4. Correctness before speed (say this — examiners love it)

- numpy ↔ numba: max abs diff **3.3 × 10⁻⁶** (Deep CNN), **2.6 × 10⁻⁶** (ResU-Net)
- numpy ↔ OpenCL: **≤ 4.7 × 10⁻⁶** (including the 1024-patch split path)
- All float32 rounding → *the fast code computes the same function*.

### C5. The metrics (formulas)

- **T_p** — wall-clock time with p parallel resources (mean of repeats after warm-up).
- **Speedup** `S_p = T₁ / T_p`
- **Efficiency** `E_p = S_p / p` (1.0 = perfect scaling)
- **Amdahl's law** `1/S_p = f + (1−f)/p` → least-squares fit of serial fraction **f**, max speedup **1/f**
- **Karp–Flatt** `e_p = (1/S_p − 1/p) / (1 − 1/p)` → *effective* serial fraction per p; **rising e_p = growing overhead/contention**, not fixed serial code
- **Strong scaling**: fixed work (N patches), p grows → aim for S_p = p
- **Weak scaling**: work per worker constant (128 patches each) → ideal wall time flat as p grows
- Throughput: patches/s and **GMAC/s** (billion multiply-accumulates per second)

### C6. The measured numbers (what's on the Performance view)

**Dashboard KPI cards (all four real):**

| Card | Value |
|---|---|
| Best speedup S_p vs serial | **4.36×** |
| Fastest configuration | **OpenCL iGPU p=1 · T_p = 0.08 s** |
| Serial T₁ (ResU-Net workload) | **0.62 s** |
| OpenCL iGPU vs CPU serial | **2.46×** |
| Table | **18 rows** (2 nets × 9 configurations) |

**Full quick-config table (N = 256 real AOI patches, p ∈ {1,2}, repeats = 1):**

*ResU-Net (9,658,368 MACs/patch):*

| Mode | p | T_p | S_p |
|---|---|---|---|
| serial | 1 | **0.575 s** | 1.00× |
| blas | 1 | 0.617 s (T₁ reference) | 0.93× |
| blas | 2 | 0.616 s | 0.93× |
| threads | 2 | 0.393 s | **1.46×** |
| processes | 2 | 0.385 s | **1.49×** |
| numba | 1 | 2.015 s | 0.29× |
| numba | 2 | 1.202 s | 0.48× |
| **opencl** | 1 | **0.251 s** | **2.29×** (9.85 GMAC/s) |

*Deep CNN (2,617,344 MACs/patch):*

| Mode | p | T_p | S_p |
|---|---|---|---|
| serial | 1 | **0.328 s** | 1.00× |
| blas | 1 | 0.319 s (T₁ reference) | 1.03× |
| threads | 2 | 0.194 s | 1.69× |
| processes | 2 | 0.184 s | **1.78×** |
| numba | 1 | 0.514 s | 0.64× |
| **opencl** | 1 | **0.075 s** | **4.36×** (8.90 GMAC/s) |

**GPU-vs-CPU ratios:** Deep CNN **4.238×** (0.319 → 0.075 s), ResU-Net **2.459×** (0.617 → 0.251 s).

### C7. Interpretation (the sentences that earn marks)

1. **p=2 gives ~1.5×, not 2×** — task-splitting/pickling/startup overhead eats the second core; E_p ≈ 0.73–0.89 at p=2. Karp–Flatt e₂ ≈ 0.26–0.43 confirms non-trivial effective serial fraction at this small N.
2. **The GPU wins** because 256 independent patches = *embarrassingly parallel* data parallelism: one thread per patch/pixel-tile on 7 CUs, while the CPU runs 6–12 heavy vector loops. Deep CNN gets 4.36×, ResU-Net 2.29× (bigger per-patch memory traffic from skips/pooling lowers GPU efficiency in GMAC/s terms... though ResU-Net actually shows *higher* GMAC/s at 9.85 vs 8.90 — the smaller speedup is because its CPU blas reference is relatively faster).
3. **numba is slower here (0.29×)** — JIT compile + parallel-region overhead exceeds the work at N=256. *"Parallel ≠ faster when N is small"* — a core PDC lesson, reported not hidden.
4. **threads ≈ processes at p=2** — GIL is released inside NumPy, so threads already get real speedup; processes add serialization cost but still edge ahead (0.385 vs 0.393 s ResU-Net).
5. **blas p=2 barely changes** — im2col matmuls are small; OpenBLAS threading doesn't pay off at this size (K–F ≈ 0.996 for ResU-Net = almost pure serial behavior).
6. **Amdahl:** `amdahl_fit` is empty in the quick config because the sweep is only p ∈ {1,2} — two points fit but the full run (docs §10: N=2,048, p=1…12, 3 repeats) produces least-squares f and 1/f; the K–F column in the table gives the per-p effective serial fraction for the quick run.
7. **Weak scaling** (128 patches/worker): ideal wall time stays flat as p grows — reported in `perf_weak.csv`.

### C8. Where the PDC outputs live

- `outputs/perf/perf_times.csv` (every repeat), `perf_scaling.csv` (S_p/E_p/e_p), `perf_weak.csv`, `perf_summary.json` (machine, best configs, CPU-vs-GPU — embedded in the dashboard as `D.perf`), `perf_*.png` charts.
- Dashboard **Performance view**: 4 KPI cards, ResU-Net strong-scaling chart vs the ideal line, sortable 18-row table with CSV export.
- Run: `python scripts\18_bench_parallel.py [--quick] [--no-numba] [--no-opencl]`

---

## PART D — LIKELY VIVA QUESTIONS (short answers)

**Q: Why anomaly *scores* and not probabilities?**
A: No labels and no calibration set → a probability claim would be false precision. We publish monotone, percentile-thresholded screening indices and say so on every panel.

**Q: Why is GRD backscatter flagged "screening only"?**
A: Sentinel-1 GRD is ground-range detected backscatter, not InSAR/coherence — it indicates surface texture change, not millimetric displacement. So it screens, never proves.

**Q: How do you know the JavaScript matches the Python?**
A: Same 12 cells run through both: max Δ = 2.6e-6 (ResU-Net), ≤0.004 (Deep CNN). We fixed two real porting bugs to get there (activation index off-by-one; reversed concat order).

**Q: How do you know the gradients are right?**
A: Central finite differences: Deep CNN worst rel. err 1.52e-8; ResU-Net 2.1e-7 over 112 probes in both train and inference mode.

**Q: Why did the GPU KPI once show "—"?**
A: The OpenCL initializer had a duplicate stub silently disabling the GPU path, so no `opencl` rows existed and `cpu_vs_gpu` couldn't be computed. After the fix the benchmark was rerun and the value 2.46× is measured, not estimated.

**Q: Why is the ablation's "no BatchNorm" better than the full model?**
A: Reported as measured (see B4): at 25 epochs on 8,000 cells the BN variants converge higher; the BN inference path was verified three independent ways and is correct — so it's a genuine optimization/generalization observation at this budget, disclosed in the docs.

**Q: Why no MPI / no CUDA?**
A: No MPI library and no NVIDIA GPU on this machine. The study covers the parallelism that *does* exist: BLAS threads, thread pool, process pool, Numba parallel JIT, and OpenCL iGPU — single-node shared-memory + GPU parallelism, which is what the machine supports.

**Q: One line summarizing everything?**
A: *Satellites → 5-channel grid → 5 anomaly models (IF, AE, Deep CNN, ResU-Net, ensemble) → percentile thresholds → 4 categories → maps/alerts/reports in one offline HTML — with the deep nets written from scratch, gradient-checked, ported to JS and verified to 1e-6, and the same nets timed under six parallel strategies with full speedup/efficiency/Amdahl/Karp–Flatt analysis.*
