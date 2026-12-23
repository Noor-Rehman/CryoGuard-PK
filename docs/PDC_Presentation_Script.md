# CryoGuard-PK — PDC Presentation Script (detailed, slide by slide)

> Presenter script for the Parallel & Distributed Computing course.
> Every number is measured on this machine, embedded in the dashboard's Performance view.
> Runtime of the demo: `python scripts\18_bench_parallel.py --quick` (what's on screen now);
> full study: `python scripts\18_bench_parallel.py` (N=2048, p=1…12, 3 repeats, weak scaling + Amdahl fits).

---

## SLIDE 1 — Title & hook (30 seconds)

**SAY:**

> "CryoGuard-PK screens 2,868,334 valid satellite pixels of the Shisper–Hunza glacier region
> with two deep networks that we implemented from scratch in NumPy. This presentation is about
> the second half of that claim: **how fast can the same inference workload actually run**, when
> we execute it every way this machine allows — one CPU core, multiple threads, multiple
> processes, a JIT compiler, and a GPU — and what the measurements teach us about parallel
> computing. Everything you'll see is real: real AOI patches, real trained weights, real timers."

**POINT AT:** the Performance view — 4 KPI cards, scaling chart, 18-row table.

---

## SLIDE 2 — Why parallelize *this* workload? (1 minute)

**SAY:**

> "The operational problem: one map click runs one forward pass in ~90 milliseconds — fine for a
> human clicking. But the dashboard's *Re-run Prediction* scans **all** embedded grids in the
> browser, and an offline batch re-scoring of the whole AOI at quarter resolution is
> **2,868,334 pixels × a 16×16 patch each**. One ResU-Net forward costs **9,658,368
> multiply–accumulates** — 0.0097 GMAC per patch. Multiply by the AOI and you're at
> **~27,800 GMAC** for a single full re-score. On one core at our measured 4.3 GMAC/s that's
> seconds-to-minutes per pass; in an operational pipeline that runs per scene, per model, per
> year — parallelism is not an optimization, it's the difference between interactive and batch."

**KEY NUMBERS TO HAVE READY:**

| Quantity | Value |
|---|---|
| Valid pixels | 2,868,334 |
| ResU-Net cost/patch | 9,658,368 MACs (0.0097 GMAC) |
| Deep CNN cost/patch | 2,617,344 MACs (0.0026 GMAC) |
| Full AOI ResU-Net pass | ≈ 27,800 GMAC |

---

## SLIDE 3 — The machine (1 minute, be honest)

**SAY:**

> "First, characterize the hardware honestly — you cannot discuss parallel results without it."

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 7430U — **6 physical cores / 12 logical threads** (Zen 3) |
| RAM | ~7.4 GB |
| GPU | AMD Radeon **iGPU `gfx90c`, 7 compute units**, **OpenCL 2.0** (AMD-APP 3444.0) |
| BLAS | OpenBLAS 0.3.28 (pinned per run with `threadpoolctl`) |
| JIT | Numba 0.66.0, up to 12 threads |
| Not present | **No NVIDIA GPU → no CUDA**; **no MPI library** |

**SAY:**

> "Two consequences follow directly: (1) we use **OpenCL, not CUDA**, because CUDA requires
> NVIDIA hardware and this machine has an AMD iGPU — OpenCL is the vendor-neutral standard and
> AMD's driver exposes the iGPU as a compute device; (2) our study is **single-node
> shared-memory plus GPU parallelism** — no cluster, no MPI — which is exactly what this machine
> supports. We report what exists rather than what we wish existed."

---

## SLIDE 4 — The workload (1 minute)

**SAY:**

> "The benchmark does not use synthetic random tensors. `build_workload()` loads **real AOI
> patches**: 256 patches of shape (5,16,16) — the exact five features the dashboard scores
> (|ΔVV|, |ΔVH|, |ΔNDSI|, slope, elevation) — 1.3 MB of data, seed 42. The models are the
> **actually trained** networks: weights decoded from `resunet_weights.json` and the Deep CNN
> export. The MAC count is computed from the op graph itself:"

```python
def graph_macs(graph, patch=16):          # walks the 15-op graph
    for op in graph:
        if op[0] == "conv":
            m += h * w * op[2] * op[1] * 9 # out_h*out_w*out_ch*in_ch*3*3
        elif op[0] == "pool": h //= 2; w //= 2
        else:                h *= 2; w *= 2   # upsample
```

> "That gives **9,658,368 MACs** for the ResU-Net and **2,617,344** for the Deep CNN per patch —
> so every timing row can be converted to **GMAC/s**, a hardware-independent throughput number."

---

## SLIDE 5 — Measurement methodology (1 minute — examiners love this)

**SAY:**

> "Before any number: how we measure. Three rules."

```python
def timed(fn, repeats=3, warmup=1):
    for _ in range(warmup): fn()             # 1. WARM-UP (JIT, cache, page-in)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()             # 2. monotonic high-res clock
        fn()
        ts.append(time.perf_counter() - t0)   # 3. mean ± std reported
    return ts
```

> "1. **Warm-up run** — excluded — so Numba compilation, OpenCL kernel build and buffer
> allocation, and OS page-in never pollute a timing. 2. **`time.perf_counter()`** — the
> monotonic, highest-resolution clock — around the *entire* batch, not per patch. 3. **Mean of
> repeats** with std stored in every row.
>
> And the critical one for fairness: **`threadpool_limits(limits=…)`** from `threadpoolctl`
> pins OpenBLAS to exactly the number of threads the configuration declares. Without this,
> 'serial' would silently use 12 BLAS threads and our baseline would be a lie. In threads/processes
> modes BLAS is pinned to **1** so the *only* parallelism measured is the one we claim."

**SAY:** "Also: `_spans(n, p)` splits the 256 patches into p contiguous, non-overlapping spans with `np.linspace` — every mode processes identical work, so comparisons are apples-to-apples."

---

## SLIDE 6 — Taxonomy: what kinds of parallelism are we using? (1 minute)

**SAY:**

> "Our workload is **data-parallel**: 256 *independent* patches, no dependencies between them,
> no communication needed until the end. That's the friendliest possible case — 'embarrassingly
> parallel'. On top of that we exploit three different *mechanisms*:"

| Mechanism | Where |
|---|---|
| **Instruction-level / library parallelism** | OpenBLAS threads inside each `matmul` (im2col GEMM) |
| **Thread-level parallelism** | Python `ThreadPoolExecutor` — shared address space |
| **Process-level parallelism** | `ProcessPoolExecutor` — separate address spaces, bypasses GIL |
| **JIT / compiler parallelism** | Numba `prange` — parallel loops generated by the compiler |
| **Device parallelism** | OpenCL kernels — thousands of GPU work-items |

> "Same mathematical function, five radically different execution strategies — that contrast *is*
> the study."

---

## SLIDE 7 — Mode 1: Serial baseline (1 minute)

**SAY:**

> "Mode `serial`: plain NumPy forward, loop over patches, **BLAS pinned to 1 thread**. This is
> **T₁, the reference every speedup divides by**. The code path is literally the same function
> the training script used:"

```python
if mode in ("serial", "blas"):
    fn = lambda: run_numpy(model, patches)
    with threadpool_limits(limits=p):   # p=1 → serial; p=2,4,… → 'blas' mode
        ts = timed(fn, repeats)
```

> "Note `serial` and `blas` share one code path — only `p` differs. That's deliberate: the BLAS
> mode must differ from serial *only* in thread count, so any speedup is attributable to the
> threads and nothing else.

> **Measured:** ResU-Net serial **0.575 s**, Deep CNN serial **0.328 s** for 256 patches.
> The dashboard's serial KPI card shows **0.62 s** — that is the `blas p=1` reference row the
> summary records as `serial_t` (0.617 s) for the ResU-Net workload."

---

## SLIDE 8 — Mode 2: BLAS threading (1 minute)

**SAY:**

> "Mode `blas p`: identical Python code, but OpenBLAS gets p threads. Where does BLAS even enter?
> Our convolution is **im2col**: each 3×3 conv is expressed as a matrix multiply — patches
> unfolded into columns, weights into a matrix, one big GEMM. GEMM is exactly what OpenBLAS
> parallelizes internally.

> **Measured:** Deep CNN blas p=1 0.319 s → p=2 **0.308 s** (self-speedup 1.04×, Karp–Flatt
> **0.933**). ResU-Net blas p=1 0.617 → p=2 **0.616 s** (1.00×, K–F **0.996**).

> **Interpretation — say it clearly:** 'a Karp–Flatt of ~1.0 means essentially *zero* effective
> speedup: at 256×16×16 the GEMMs are too *small* to keep two BLAS threads busy — thread
> fan-out/synchronization costs eat the gain. This is the first lesson: **library-level
> parallelism only pays when the problem inside the library is large enough**.'"

---

## SLIDE 9 — Mode 3: Thread pool — the GIL story (2 minutes, core course material)

**SAY:**

> "Mode `threads p`: `ThreadPoolExecutor(p)` over the p patch spans, BLAS pinned to 1."

```python
elif mode == "threads":
    _W["model"] = model; _W["patches"] = patches      # shared state, set once
    with threadpool_limits(limits=1), ThreadPoolExecutor(p) as ex:
        fn = lambda: list(ex.map(_work, spans))        # p spans → p threads
        ts = timed(fn, repeats)
```

> "**The Python GIL first:** the Global Interpreter Lock allows only *one* thread to execute
> Python bytecode at a time. Naively, that means threads give **no** speedup for Python code —
> a classic exam trap. So why do we get any?
>
> Because our per-patch work is almost entirely **inside NumPy's C kernels** (element-wise ops,
> BLAS calls), and **NumPy releases the GIL while its C code runs**. The Python layer only does
> thin bookkeeping between calls. So threads *do* overlap: while thread A is inside a NumPy
> convolution, thread B can enter another.
>
> The overhead that remains: executor dispatch, the GIL acquired/released at each boundary, and
> list assembly. That's why we get **1.46×–1.69× at p=2 instead of 2×**.

> **Measured:** Deep CNN threads p=1 0.308 → p=2 **0.194 s = 1.69×** (K–F 0.260);
> ResU-Net p=1 0.549 → p=2 **0.393 s = 1.46×** (K–F 0.434).

> **Why threads beat BLAS here:** we're parallelizing *over patches* (coarse chunks, one per
> thread) instead of *inside* one tiny GEMM (fine, frequent sync). **Coarse-grained > fine-grained
> when tasks are small.**"

---

## SLIDE 10 — Mode 4: Process pool — true parallelism, real costs (2 minutes)

**SAY:**

> "Mode `processes p`: `ProcessPoolExecutor(max_workers=p)` with a worker **initializer**:"

```python
elif mode == "processes":
    with threadpool_limits(limits=1), \
         ProcessPoolExecutor(max_workers=p, initializer=_init_worker,
                              initargs=(model, patches)) as ex:
        fn = lambda: list(ex.map(_work, spans))
        ts = timed(fn, repeats)
```

> "**Why it's fundamentally different from threads:** each worker is a **separate OS process
> with its own interpreter and its own GIL** — so Python bytecode runs truly in parallel; no GIL
> contention at all. That's *process-level parallelism*.
>
> **What it costs:** (1) **serialization** — arguments sent to workers must be pickled and
> copied (on Windows processes are *spawned*, not forked — a fresh interpreter per worker);
> (2) **worker startup** — mitigated here by `initializer=_init_worker`, which loads the model
> weights **once per worker** instead of per task; (3) results must be pickled back.
>
> So processes buy *zero-GIL parallelism* and pay *data movement*. Which wins depends on the
> compute-to-communication ratio of the task.

> **Measured:** Deep CNN processes p=1 0.257 → p=2 **0.184 s = 1.78×** — **the best CPU result of
> the study**; ResU-Net p=1 0.576 → p=2 **0.385 s = 1.49×**. Interesting: even *p=1 processes*
> (0.257 s) beats threads p=1 (0.308) on Deep CNN — separate-process NumPy can differ in memory
> layout/affinity, and we report it as measured.
>
> **Verdict:** at p=2 processes ≈ threads (0.385 vs 0.393 ResU-Net) because GIL was already
> largely released; as p grows toward 12, processes should pull ahead while threads flatten —
> that's what the full sweep (p=1…12) shows."

---

## SLIDE 11 — Mode 5: Numba JIT + prange (1.5 minutes)

**SAY:**

> "Mode `numba p`: we compile both entire networks with Numba and parallelize the outer loop:"

```python
@njit(cache=True, fastmath=True, parallel=True)
def ru_par(X, W):            # whole ResU-Net, nopython
    out = np.empty_like(X)
    for i in prange(X.shape[0]):   # ← parallel over patches
        out[i] = ru_forward(X[i], W)
    return out

def run_numba(model, patches, p):
    NB["numba"].set_num_threads(max(1, p))   # exact parallel degree
    return NB["ru_par"](patches, ru_wtuple())
```

> "**What each flag means:** `njit` = compile to machine code (*nopython* — if it can't, it
> fails loudly rather than silently falling back to slow Python); `cache=True` = save the compiled
> object to disk so later runs skip compilation; `fastmath=True` = allow reassociation/FFT-level
> optimizations (slightly weaker float guarantees — which is why we *verify* against NumPy);
> `parallel=True` + `prange` = the compiler **auto-parallelizes that loop across threads**;
> `set_num_threads(p)` = we choose p exactly.
>
> **Measured — the surprise:** ResU-Net numba p=1 **2.015 s** vs NumPy serial 0.575 — **3.5×
> *slower***; Deep CNN 0.514 vs 0.328 — slower. At p=2: 1.202 s / 0.326 s.
>
> **Why — say the lesson:** 'Numba wins when loops are huge and Python overhead dominates. Our
> hot path is *already* NumPy C code; re-implementing it in compiled loops plus **parallel-region
> setup, thread forking and array re-allocation** costs more than it saves at N=256. **JIT is not
> automatically faster — parallel overhead is real, and we report the losing row like any other.**'
> Note the K–F for numba p=2 is *low* (0.193 ResU-Net) — the parallel part itself scales; it's the
> **fixed** overhead that hurts (that's exactly the Amdahl serial-fraction signature)."

---

## SLIDE 12 — Mode 6: OpenCL on the iGPU (2.5 minutes — the centerpiece)

**SAY:**

> "Mode `opencl`: we hand-wrote the whole network as **OpenCL C kernels** running on the AMD
> iGPU, batch 1024 patches per dispatch. This is *device parallelism*: instead of p CPU workers,
> thousands of **work-items** — one per output element."

```c
__kernel void conv_bn_relu(__global const float* x, __global const float* W,
                           __global const float* b, __global const float* g, …,
                           __global float* y, const int C, const int H, …, const int flags)
{
    int gid = (int)get_global_id(0);      // which work-item am I?
    int n = gid / total;                  // → which patch (batch element)
    int o = (r / plane);                  // → which output channel
    int i = …, j = …;                     // → which pixel
    float acc = b[o];
    for (int c = 0; c < C; ++c)           // sum over input channels
      for (int ki = 0; ki < 3; ++ki)      // 3×3 kernel, zero-padded borders
        for (int kj = 0; kj < 3; ++kj)
          acc += W[…] * x[…];             // the convolution
    if (flags & 1)                        // fused BatchNorm (running stats)
        acc = g[o] * (acc - rsqrt(rv[o]+1e-5f) * …) + b2[o];
    if (flags & 2) acc = fmax(acc, 0.0f); // fused ReLU
    y[…] = acc;
}
```

> "Points to make, in order:
>
> 1. **Fusion:** one kernel does conv + BatchNorm + ReLU — intermediate results never leave GPU
> registers/memory. We also have `add_relu` (the **residual** add), `pool2` (2×2 max-pool),
> upsample and channel-concat kernels — the full 15-op graph.
> 2. **Mapping:** `get_global_id(0)` gives each work-item a unique id; we decode it into
> *(batch element, output channel, pixel)* — a flat, branch-free assignment so all 7 CUs stay fed.
> 3. **Memory:** weights are uploaded **once**; activations live in device buffers
> (`acts` ≈ 310 MB at batch 1024 — that's why `CL_BATCH = 1024` and not the full 2048).
> 4. **Why GPU wins here:** 256 *independent* patches × hundreds of pixels each = massive data
> parallelism with **no inter-patch communication** — the ideal GPU workload. The CPU runs 6–12
> heavy SIMD loops; the iGPU runs thousands of simple lanes.
> 5. **No CUDA:** AMD hardware → OpenCL 2.0 is the portable choice (AMD-APP 3444.0).

> **Measured — the headline:** Deep CNN OpenCL **0.075 s = 4.36×** vs serial (8.90 GMAC/s);
> ResU-Net **0.251 s = 2.29×** (9.85 GMAC/s). GPU-vs-CPU ratios: **4.238×** and **2.459×**."

---

## SLIDE 13 — Correctness before speed (1 minute — say this with emphasis)

**SAY:**

> "A fast number is worthless if it computes something else. Every optimized path is validated
> against the NumPy reference **before timing**:"
>
> | Check | Max abs difference |
> |---|---|
> | numpy ↔ numba — Deep CNN | **3.338 × 10⁻⁶** |
> | numpy ↔ numba — ResU-Net | **2.623 × 10⁻⁶** |
> | numpy ↔ OpenCL — both nets (incl. 1024-patch split) | **≤ 4.7 × 10⁻⁶** |
>
> "All at float32 rounding level — so the GPU/JIT rows are *the same function*, just executed
> differently. **Verification first, benchmarking second.**"

---

## SLIDE 14 — The metrics, with derivations (2 minutes — this is the course core)

**SAY:**

> "Four formulas. From every timing row we compute:
>
> **1. Speedup** — `S_p = T₁ / T_p`. How many times faster than the serial reference.
> We store two variants: `speedup_ref` (vs the pure-serial row) and `speedup_self` (vs this
> family's *own* p=1 row — needed for fair per-mode analysis, e.g. OpenCL has no meaningful p=1
> CPU equivalence).
>
> **2. Efficiency** — `E_p = S_p / p`. Fraction of ideal linear scaling: 1.0 = perfect,
> 0.5 = half the resources wasted. At p=2, Deep CNN processes E = 1.78/2 = **0.89** — 89%
> efficiency, very good; threads E = **0.85**; ResU-Net threads E = **0.73**.
>
> **3. Amdahl's law** — for a workload with serial fraction `f`, using p processors:
>
> ```
> S_p = 1 / ( f + (1 − f)/p )        ⇔    1/S_p = f + (1 − f)/p
> ```
>
> Least-squares fit of `1/S_p` against `1/p` over the sweep gives **f**, and the *asymptotic
> maximum speedup* **1/f** — the wall you can never break no matter how many cores you add.
> Worked example from our p=2 Deep-CNN thread row: S₂ = 1.69 →
> `1/1.69 = f + (1−f)/2` → **f ≈ 0.181** → max achievable ≈ **5.5×** on this workload with
> threads. (Our quick on-screen run sweeps only p∈{1,2}, so the summary's `amdahl_fit` is left
> empty rather than fit from two points; the full run p=1…12 fills it. The **Karp–Flatt column in
> the table carries the per-row analysis instead**.)
>
> **4. Karp–Flatt** — the *effective* serial fraction at each p:
>
> ```
> e_p = ( 1/S_p − 1/p ) / ( 1 − 1/p )
> ```
>
> Unlike Amdahl's fixed `f`, `e_p` **varies with p** — that's its power: if `e_p` *rises* as p
> grows, the bottleneck isn't fixed serial code, it's **growing overhead** — contention,
> serialization, memory bandwidth. It separates 'inherently serial' from 'poorly scaled'.
>
> **5. Strong vs weak scaling:**
> - **Strong scaling** — total work fixed (N = 256 patches on screen, 2,048 in the full run),
>   p grows → ideal `S_p = p`. Tests: how fast can one job get?
> - **Weak scaling** — work *per worker* fixed (128 patches each), N = 128·p grows → ideal
>   wall time **flat**. Tests: does the machine keep up as the problem grows? (Full run emits
>   `perf_weak.csv`; the quick on-screen config focuses on strong scaling.)"

---

## SLIDE 15 — Results: the full table (2 minutes, read selectively)

**SAY:** "All rows, 256 real patches, mean of repeats after warm-up."

### ResU-Net — 9,658,368 MACs/patch

| Mode | p | T_p | S_p (vs serial 0.575 s) | E_p | K–F | GMAC/s |
|---|---|---|---|---|---|---|
| serial | 1 | **0.575 s** | 1.00× | — | — | 4.30 |
| blas | 1 | 0.617 s | 0.93× | 0.93 | — | 4.01 |
| blas | 2 | 0.616 s | 0.93× | 0.47 | **0.996** | 4.01 |
| threads | 1 | 0.549 s | 1.05× | 1.05 | — | 4.50 |
| threads | 2 | **0.393 s** | **1.46×** | 0.73 | 0.434 | 6.28 |
| processes | 1 | 0.576 s | 1.00× | 1.00 | — | 4.29 |
| processes | 2 | **0.385 s** | **1.49×** | 0.75 | 0.337 | 6.42 |
| numba | 1 | 2.015 s | 0.29× | 0.29 | — | 1.23 |
| numba | 2 | 1.202 s | 0.48× | 0.24 | 0.193 | 2.06 |
| **opencl** | 1 | **0.251 s** | **2.29×** | 2.29* | — | **9.85** |

### Deep CNN — 2,617,344 MACs/patch

| Mode | p | T_p | S_p (vs serial 0.328 s) | E_p | K–F | GMAC/s |
|---|---|---|---|---|---|---|
| serial | 1 | **0.328 s** | 1.00× | — | — | 2.04 |
| blas | 1 | 0.319 s | 1.03× | 1.03 | — | 2.10 |
| blas | 2 | 0.308 s | 1.06× | 0.53 | **0.933** | 2.17 |
| threads | 1 | 0.308 s | 1.07× | 1.07 | — | 2.18 |
| threads | 2 | 0.194 s | **1.69×** | 0.85 | 0.260 | 3.46 |
| processes | 1 | 0.257 s | 1.28× | 1.28 | — | 2.61 |
| processes | 2 | **0.184 s** | **1.78×** | 0.89 | 0.435 | 3.64 |
| numba | 1 | 0.514 s | 0.64× | 0.64 | — | 1.30 |
| numba | 2 | 0.326 s | 1.01× | 0.50 | 0.269 | 2.05 |
| **opencl** | 1 | **0.075 s** | **4.36×** | 4.36* | — | **8.90** |

\* *E_p for OpenCL is S_p/p with p=1 (device count), so it equals S_p — the GPU is one device
with thousands of lanes; CPU-p efficiency doesn't map onto it. Say this if asked.*

**SAY:** "18 rows on screen — 2 networks × 9 non-serial configurations — sortable, CSV-exportable."

---

## SLIDE 16 — The dashboard's four KPI cards (1 minute)

**POINT AT each card and SAY:**

1. **Best speedup vs serial: 4.36×** — Deep CNN on the OpenCL iGPU (0.328 → 0.075 s).
2. **Fastest configuration: OpenCL iGPU p=1, T_p = 0.08 s** — the single fastest wall time in
   the whole study.
3. **Serial T₁: 0.62 s** — the ResU-Net workload's `blas p=1` reference (0.617 s) recorded as
   `serial_t` in `perf_summary.json` — the baseline the ResU-Net family is judged against.
4. **OpenCL iGPU vs CPU serial: 2.46×** — ResU-Net 0.617 → 0.251 s. *(If asked why this card
   once showed "—": the OpenCL initializer had a duplicate stub that silently disabled the GPU
   path, so no `opencl` rows existed and `cpu_vs_gpu` couldn't be computed. Fixed, re-run, and
   the value is measured — not estimated.)*

**ALSO:** the strong-scaling chart plots **S_p against the ideal line S_p = p** — every CPU mode
sits *below* the ideal (gap = overhead), the GPU point jumps far above the p-axis baseline, and
the table's K–F column gives the per-row effective serial fraction.

---

## SLIDE 17 — Analysis: the five lessons (2 minutes — the "so what")

**SAY:**

> "Five conclusions, each tied to a number:
>
> **1. Overhead eats the second core — but not badly.** p=2 gives 1.46×–1.78×, not 2×:
> span-splitting, dispatch, GIL boundaries, pickling. Efficiencies 0.73–0.89 at p=2 are
> respectable; Karp–Flatt 0.26–0.44 quantifies the effective serial share.
>
> **2. Granularity decides who wins.** BLAS threading (fine-grained, inside a small GEMM)
> gave K–F ≈ 0.93–1.00 ≈ *nothing*; coarse per-patch spans in threads/processes gave real
> speedup. **Parallelize at the coarsest granularity the problem allows.**
>
> **3. The GPU is the clear winner for this workload — 2.29× to 4.36× — because patches are
> independent and identical: pure data parallelism across 7 compute units, with fused
> conv+BN+ReLU kernels and weights resident on-device.** And it does it at p=1 CPU-style
> launch cost — no sweep needed.
>
> **4. Parallel ≠ faster when N is small.** Numba rows *lose* (0.29×, 0.64× at p=1): JIT +
> parallel-region overhead exceeds the work at N=256 — yet numba's K–F *improves* with p
> (0.193), proving the parallel section scales and the damage is a **fixed** startup cost.
> Amdahl's f would show exactly that.
>
> **5. Honest reporting.** We publish the losing configurations, the empty `amdahl_fit` in the
> quick config, and the machine's real limits (no CUDA, no MPI). Every fast path was verified
> against the reference to ≤4.7e-6 first."

---

## SLIDE 18 — Wrap-up (30 seconds)

**SAY:**

> "To summarize: we took the project's *real* inference workloads — two from-scratch deep
> networks over real AOI patches — and executed them through six strategies on our exact hardware:
> serial baseline, BLAS threads, thread pool, process pool, Numba JIT, and OpenCL GPU. We
> measured T_p with warm-ups and pinned thread pools, computed speedup, efficiency, Amdahl and
> Karp–Flatt, validated every optimized path against the reference to float32 tolerance, and
> surfaced all of it live in the dashboard: **best speedup 4.36×, fastest 0.08 s, GPU 2.46× over
> CPU serial, 18 rows**. The machine is a 6-core Ryzen with a 7-CU AMD iGPU — and with honest
> methodology, that machine's story is told completely."

**FILES TO SHOW IF ASKED:**
`outputs/perf/perf_times.csv` · `perf_scaling.csv` (S_p/E_p/e_p) · `perf_summary.json` ·
`perf_speedup.png`, `perf_efficiency.png`, `perf_modes.png` · `scripts/18_bench_parallel.py`

**RUN COMMANDS:**
```powershell
python scripts\18_bench_parallel.py --quick     # on-screen run (N=256, p∈{1,2})
python scripts\18_bench_parallel.py             # full study: N=2048, p=1…12, 3 repeats,
                                                # weak scaling + least-squares Amdahl fits
```

---

## APPENDIX — Anticipated viva questions (short answers)

**Q: Why is `serial` BLAS-pinned to 1 thread?**
A: Otherwise OpenBLAS would silently use 12 threads and the T₁ baseline — and every speedup —
would be wrong. Fair comparison starts with an honest baseline.

**Q: Why does threads mode also pin BLAS to 1?**
A: To isolate *one* mechanism. If BLAS threads and pool threads both ran, we couldn't attribute
the speedup (and they'd oversubscribe the 12 logical CPUs).

**Q: Does the GIL make threads useless?**
A: Only for pure-Python code. Our heavy work is inside NumPy C kernels, which release the GIL —
so threads overlap for real (1.46–1.69× at p=2). The GIL still adds boundary costs, which is
why threads < processes at p=2.

**Q: Why did numba — a compiler — make things slower?**
A: Two reasons: our baseline is *already* compiled C (NumPy), so there's little Python overhead
to remove; and Numba's parallel-region setup costs real time at N=256. Numba pays off on huge
loops; here the fixed overhead dominates. Reported as measured.

**Q: Why OpenCL instead of CUDA?**
A: The machine has an AMD iGPU, not NVIDIA silicon. CUDA is NVIDIA-only; OpenCL is
vendor-neutral and AMD's driver exposes the iGPU (OpenCL 2.0, 7 CUs).

**Q: Why can't you show a cluster/distributed run?**
A: No MPI on this machine and no second node. The study covers the parallelism that exists —
BLAS, threads, processes, JIT, GPU — i.e., shared-memory + device parallelism, which is what a
laptop offers. We state this as a scope limit rather than faking it.

**Q: What does Karp–Flatt give you that Amdahl doesn't?**
A: Amdahl's f is one fixed number fitted across p; Karp–Flatt gives an *effective* f **per p**.
A rising e_p diagnoses *growing* overhead (contention/serialization) instead of fixed serial
code — e.g. our numba e₂ = 0.193 (low: parallel part scales) despite terrible absolute time
(fixed startup), whereas blas e₂ ≈ 1.0 (no parallel gain at all).

**Q: What would you expect at p = 12?**
A: The full sweep (p=1…12) tests it: threads should flatten (GIL + Amdahl), processes should
scale furthest (E_p still usable), BLAS stays flat on these small GEMMs, and Amdahl's fitted f
gives the ceiling 1/f. The quick run on screen stops at p=2 by design — fewer minutes, same
methodology.

**Q: Efficiency above 1 (the OpenCL row)?**
A: E_p = S_p/p with p=1 because the GPU counts as one device — it equals S_p. GPU efficiency is
better discussed in GMAC/s (9.85 vs 4.30 CPU serial for ResU-Net).
