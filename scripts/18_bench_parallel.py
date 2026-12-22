"""
CryoGuard-PK | Step 18 - Parallel & Distributed Computing benchmark suite
=========================================================================
Benchmarks the project's REAL deep-learning inference workloads on this
single machine across every parallel execution strategy available:

  mode        execution model
  ----------  -----------------------------------------------------------
  serial      NumPy forward, OpenBLAS pinned to 1 thread    <- T1 reference
  blas        same NumPy code, OpenBLAS p threads           (p = 1..12)
  threads     ThreadPoolExecutor over independent batches    (p = 1..12)
  processes   ProcessPoolExecutor over independent chunks    (p = 1..12)
  numba       whole net compiled nopython, prange over patches (p = 1..12)
  opencl      whole net as OpenCL kernels on the AMD iGPU    (7 CUs)

Workloads (both real, both trained in this repository):
  deepcnn   step-16 convolutional autoencoder - 17.7 k params, 2.62 M MACs/patch
  resunet   step-17 Residual U-Net autoencoder - 106 k params, 11.0 M MACs/patch

Metrics per (model, mode, p):
  T_p (mean of R repeats), throughput (patches/s, GMAC/s),
  speedup S_p = T_ref/T_p and self-speedup S_p^self = T_self(1)/T_p,
  parallel efficiency E_p = S_p^self / p,
  Amdahl serial fraction f (per-row and least-squares fit) + max speedup 1/f,
  Karp-Flatt e_p, Gustafson scaled speedup, strong + weak scaling,
  CPU (best) vs GPU speedup.

Outputs -> outputs/perf/
  perf_times.csv     every repeat timing           perf_weak.csv    weak scaling
  perf_scaling.csv   S_p / E_p / e_p per row       perf_summary.json machine+fit
  perf_*.png         speedup / efficiency / time / strong-weak / modes charts

Run:  python scripts/18_bench_parallel.py [--quick] [--no-numba] [--no-opencl]
"""

from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
PERF = ROOT / "outputs" / "perf"

# ---------------------------------------------------------------- config
N_PATCHES = 2048        # strong-scaling workload (total patches)
N_WEAK = 512            # patches per worker in weak scaling
BATCH = 256             # NumPy batch size (matches step-17 scoring)
REPEATS = 3
WARMUP = 1
SWEEP = [1, 2, 4, 6, 8, 12]
SEED = 42

# --------------------------------------------------- reuse the two engines
def _load(mod_name: str, file_name: str):
    spec = importlib.util.spec_from_file_location(mod_name,
                                                  ROOT / "scripts" / file_name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cg16 = _load("cg16b", "16_train_deep_cnn.py")
cg17 = _load("cg17b", "17_train_resunet.py")

from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

# filled by build_workload()
RU_P: list = []          # ResU-Net params (list of dicts)
DC_P: list = []          # deep-CNN params (list of dicts)
RU_MACS = DC_MACS = 0
NB_OK = False
CL_OK = False

# worker state (threads share it; processes get it via initializer)
_W = {"model": None, "patches": None}


# ============================================================ workloads
def graph_macs(graph, patch: int = 16) -> int:
    h = w = patch
    m = 0
    for op in graph:
        if op[0] == "conv":
            m += h * w * op[2] * op[1] * 9
        elif op[0] == "pool":
            h //= 2
            w //= 2
        else:
            h *= 2
            w *= 2
    return m


def load_resunet_params() -> list:
    """Trained step-17 weights from JSON (base64 f32) -> param dicts."""
    wj = json.loads((PROC / "resunet_weights.json").read_text(encoding="utf-8"))
    P = []
    for e in wj["layers"]:
        dec = lambda s: np.frombuffer(base64.b64decode(s), np.float32).copy()
        p = {"W": dec(e["w"]).reshape(e["oc"], e["ic"], 3, 3),
             "b": dec(e["b"])}
        if e["bn"]:
            p.update({"g": dec(e["g"]), "b2": dec(e["b2"]),
                      "rm": dec(e["rm"]), "rv": dec(e["rv"])})
        P.append(p)
    return P


def load_deepcnn_params() -> list:
    z = np.load(MODELS_DIR / "deep_cnn.npz")
    return [{"W": z[f"w{i}"], "b": z[f"b{i}"]} for i in range(7)]


def make_patches(n: int, seed: int = SEED) -> np.ndarray:
    """Real 16x16x5 patches sampled from stable (Baseline) AOI cells."""
    enc, ranges = cg16.build_features()
    an = np.load(PROC / "anomaly.npz", allow_pickle=True)
    valid, cat = an["valid"], an["category"]
    base = cg16.any_pool((cat == 1) & valid)
    rng = np.random.default_rng(seed)
    cells = np.argwhere(base)
    sel = rng.choice(len(cells), size=min(n, len(cells)), replace=False)
    cells = cells[sel]
    raw = cg17.patches_for(enc, cells, cg17.PATCH // 2)   # (n,C,16,16) u8
    P = raw.astype(np.float32)
    miss = P == 255
    for c in range(P.shape[1]):
        rg = ranges[c]
        P[:, c] = rg["lo"] + (P[:, c] / 254.0) * (rg["hi"] - rg["lo"])
    mean = np.zeros(P.shape[1])
    std = np.zeros(P.shape[1])
    for c in range(P.shape[1]):
        v = P[:, c][~miss[:, c]]
        mean[c], std[c] = v.mean(), v.std() + 1e-6
    mean, std = np.round(mean, 6), np.round(std, 6)
    X = np.where(miss, 0.0, (P - mean[None, :, None, None])
                 / std[None, :, None, None]).astype(np.float32)
    return X


# ====================================================== numpy reference
def run_numpy(model: str, patches: np.ndarray) -> np.ndarray:
    """Sequential batched NumPy inference (the reference implementation)."""
    out = np.empty((len(patches), 5, 16, 16), np.float32)
    if model == "resunet":
        for i in range(0, len(patches), BATCH):
            y, _ = cg17.forward(patches[i:i + BATCH], RU_P, cg17.OPS,
                                None, tr=False)
            out[i:i + len(y)] = y
    else:
        for i in range(0, len(patches), BATCH):
            y = cg16.net_fwd(patches[i:i + BATCH], DC_P, cg16.GRAPH, None)
            out[i:i + len(y)] = y
    return out


def _work(span):
    s, e = span
    return float(run_numpy(_W["model"], _W["patches"][s:e]).sum())


def ensure_params():
    """Load model params once (parent or spawned worker)."""
    global DC_P, RU_P, DC_MACS, RU_MACS
    if not DC_P:
        DC_P = load_deepcnn_params()
        DC_MACS = graph_macs(cg16.GRAPH)
    if not RU_P:
        if (PROC / "resunet_weights.json").exists():
            RU_P = load_resunet_params()
        else:                                                 # pragma: no cover
            RU_P = cg17.init_params(cg17.OPS, np.random.default_rng(SEED))
        RU_MACS = cg17._macs()


def _init_worker(model: str, patches: np.ndarray):
    """Process-pool worker init: pin BLAS to 1 thread, load state once."""
    global _LIMITER
    _LIMITER = threadpool_limits(limits=1)
    _W["model"] = model
    _W["patches"] = patches
    ensure_params()


def _spans(n: int, p: int):
    edges = np.linspace(0, n, p + 1).astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(p)
            if edges[i + 1] > edges[i]]


# ============================================================= numba
NB = None


def init_numba():
    """Compile the nopython kernels for both nets (cached on disk)."""
    global NB, NB_OK
    try:
        import numba
        from numba import njit, prange
    except Exception as exc:                                   # pragma: no cover
        print(f"[NUMBA] unavailable: {exc}")
        return False

    @njit(cache=True, fastmath=True)
    def conv3(x, W, b):
        """x (C,H,W) zero-padded 3x3 conv -> (O,H,W)."""
        C, H, Wd = x.shape
        O = W.shape[0]
        y = np.empty((O, H, Wd), np.float32)
        for o in range(O):
            for i in range(H):
                for j in range(Wd):
                    y[o, i, j] = b[o]
        for o in range(O):
            for c in range(C):
                for ki in range(3):
                    for kj in range(3):
                        wt = W[o, c, ki, kj]
                        if wt == 0.0:
                            continue
                        for i in range(H):
                            ii = i + ki - 1
                            if ii < 0 or ii >= H:
                                continue
                            row = x[c, ii]
                            for j in range(Wd):
                                jj = j + kj - 1
                                if 0 <= jj < Wd:
                                    y[o, i, j] += wt * row[jj]
        return y

    @njit(cache=True, fastmath=True)
    def bn_relu(x, g, b2, rm, rv, do_relu):
        C, H, W = x.shape
        y = np.empty_like(x)
        for c in range(C):
            inv = 1.0 / np.sqrt(rv[c] + 1e-5)
            gc, bc, mc = g[c], b2[c], rm[c]
            for i in range(H):
                for j in range(W):
                    v = gc * (x[c, i, j] - mc) * inv + bc
                    if do_relu and v < 0.0:
                        v = 0.0
                    y[c, i, j] = v
        return y

    @njit(cache=True, fastmath=True)
    def relu(x):
        y = np.empty_like(x)
        C, H, W = x.shape
        for c in range(C):
            for i in range(H):
                for j in range(W):
                    v = x[c, i, j]
                    y[c, i, j] = v if v > 0.0 else 0.0
        return y

    @njit(cache=True, fastmath=True)
    def pool2(x):
        C, H, W = x.shape
        y = np.empty((C, H // 2, W // 2), np.float32)
        for c in range(C):
            for i in range(H // 2):
                for j in range(W // 2):
                    a = x[c, 2 * i, 2 * j]
                    b_ = x[c, 2 * i, 2 * j + 1]
                    d = x[c, 2 * i + 1, 2 * j]
                    e = x[c, 2 * i + 1, 2 * j + 1]
                    m = a if a > b_ else b_
                    m = m if m > d else d
                    y[c, i, j] = m if m > e else e
        return y

    @njit(cache=True, fastmath=True)
    def up2(x):
        C, H, W = x.shape
        y = np.empty((C, 2 * H, 2 * W), np.float32)
        for c in range(C):
            for i in range(H):
                for j in range(W):
                    v = x[c, i, j]
                    y[c, 2 * i, 2 * j] = v
                    y[c, 2 * i, 2 * j + 1] = v
                    y[c, 2 * i + 1, 2 * j] = v
                    y[c, 2 * i + 1, 2 * j + 1] = v
        return y

    @njit(cache=True, fastmath=True)
    def cat(a, b):
        Ca, H, W = a.shape
        Cb = b.shape[0]
        y = np.empty((Ca + Cb, H, W), np.float32)
        for c in range(Ca):
            for i in range(H):
                for j in range(W):
                    y[c, i, j] = a[c, i, j]
        for c in range(Cb):
            for i in range(H):
                for j in range(W):
                    y[Ca + c, i, j] = b[c, i, j]
        return y

    # ---- Residual U-Net, single patch (mirrors cg17.OPS exactly) --------
    # forward order per conv: conv -> BN -> [+residual] -> ReLU
    @njit(cache=True, fastmath=True)
    def ru1(x, t):
        a = bn_relu(conv3(x, t[0], t[1]), t[2], t[3], t[4], t[5], True)
        s1 = a                                   # acts[1] (cat src @12)
        a = bn_relu(conv3(a, t[6], t[7]), t[8], t[9], t[10], t[11], False)
        a = a + s1                               # residual op1
        a = relu(a)
        a = pool2(a)
        a = bn_relu(conv3(a, t[12], t[13]), t[14], t[15], t[16], t[17], True)
        s2 = a                                   # acts[4] (cat src @9)
        a = bn_relu(conv3(a, t[18], t[19]), t[20], t[21], t[22], t[23], False)
        a = a + s2                               # residual op4
        a = relu(a)
        a = pool2(a)
        a = bn_relu(conv3(a, t[24], t[25]), t[26], t[27], t[28], t[29], True)
        a = up2(a)                               # drop = identity @ inference
        a = cat(a, s2)                           # 104 ch
        a = bn_relu(conv3(a, t[30], t[31]), t[32], t[33], t[34], t[35], True)
        a = up2(a)
        a = cat(a, s1)                           # 64 ch
        a = bn_relu(conv3(a, t[36], t[37]), t[38], t[39], t[40], t[41], True)
        a = conv3(a, t[42], t[43])               # linear 24->5
        return a

    # ---- deep CNN, single patch (mirrors cg16.GRAPH exactly) ------------
    @njit(cache=True, fastmath=True)
    def dc1(x, t):
        a = relu(conv3(x, t[0], t[1]))
        a = relu(conv3(a, t[2], t[3]))
        a = pool2(a)
        a = relu(conv3(a, t[4], t[5]))
        a = pool2(a)
        a = relu(conv3(a, t[6], t[7]))
        a = up2(a)
        a = relu(conv3(a, t[8], t[9]))
        a = up2(a)
        a = relu(conv3(a, t[10], t[11]))
        a = conv3(a, t[12], t[13])
        return a

    @njit(cache=True, fastmath=True)
    def ru_seq(X, t):
        out = np.empty((X.shape[0], 5, 16, 16), np.float32)
        for i in range(X.shape[0]):
            out[i] = ru1(X[i], t)
        return out

    @njit(cache=True, fastmath=True, parallel=True)
    def ru_par(X, t):
        out = np.empty((X.shape[0], 5, 16, 16), np.float32)
        for i in prange(X.shape[0]):
            out[i] = ru1(X[i], t)
        return out

    @njit(cache=True, fastmath=True)
    def dc_seq(X, t):
        out = np.empty((X.shape[0], 5, 16, 16), np.float32)
        for i in range(X.shape[0]):
            out[i] = dc1(X[i], t)
        return out

    @njit(cache=True, fastmath=True, parallel=True)
    def dc_par(X, t):
        out = np.empty((X.shape[0], 5, 16, 16), np.float32)
        for i in prange(X.shape[0]):
            out[i] = dc1(X[i], t)
        return out

    # compile (warm the disk cache)
    z = np.zeros((2, 5, 16, 16), np.float32)
    if RU_P:
        ru_par(z[:1], ru_wtuple())
    if DC_P:
        dc_par(z[:1], dc_wtuple())
    NB = {"ru_seq": ru_seq, "ru_par": ru_par, "dc_seq": dc_seq, "dc_par": dc_par,
          "numba": numba}
    NB_OK = True
    print("[NUMBA] kernels compiled (cache=True)")
    return True


def ru_wtuple():
    t = []
    for i in range(8):
        p = RU_P[i]
        t += [p["W"], p["b"]]
        if "g" in p:
            t += [p["g"], p["b2"], p["rm"], p["rv"]]
        else:
            z = np.zeros(5, np.float32)
            t += [z, z, z, z]
    return tuple(t)


def dc_wtuple():
    t = []
    for p in DC_P:
        t += [p["W"], p["b"]]
    return tuple(t)


def run_numba(model: str, patches: np.ndarray, p: int) -> np.ndarray:
    NB["numba"].set_num_threads(max(1, p))
    if model == "resunet":
        return NB["ru_par"](patches, ru_wtuple())
    return NB["dc_par"](patches, dc_wtuple())


# ============================================================= OpenCL
CL_BATCH = 1024          # device batch (acts buffers ~310 MB at 1024)
CL_SRC = r"""
__kernel void conv_bn_relu(__global const float* x, __global const float* W,
                           __global const float* b, __global const float* g,
                           __global const float* b2, __global const float* rm,
                           __global const float* rv, __global float* y,
                           const int C, const int H, const int Wd,
                           const int O, const int Bn, const int flags)
{
    int gid = (int)get_global_id(0);
    int plane = H * Wd;
    int total = O * plane;
    int n = gid / total;
    if (n >= Bn) return;
    int r = gid - n * total;
    int o = r / plane;
    int rem = r - o * plane;
    int i = rem / Wd;
    int j = rem - i * Wd;
    float acc = b[o];
    for (int c = 0; c < C; ++c) {
        for (int ki = 0; ki < 3; ++ki) {
            int ii = i + ki - 1;
            if (ii < 0 || ii >= H) continue;
            for (int kj = 0; kj < 3; ++kj) {
                int jj = j + kj - 1;
                if (jj < 0 || jj >= Wd) continue;
                acc += W[((o * C + c) * 3 + ki) * 3 + kj] *
                       x[((n * C + c) * H + ii) * Wd + jj];
            }
        }
    }
    if (flags & 1) {                       /* batchnorm, running stats */
        float inv = rsqrt(rv[o] + 1e-5f);
        acc = g[o] * (acc - rm[o]) * inv + b2[o];
    }
    if (flags & 2) acc = fmax(acc, 0.0f);  /* relu */
    y[((n * O + o) * H + i) * Wd + j] = acc;
}

__kernel void add_relu(__global const float* a, __global const float* c,
                       __global float* y, const int n)
{
    int i = (int)get_global_id(0);
    if (i < n) y[i] = fmax(a[i] + c[i], 0.0f);
}

__kernel void pool2(__global const float* x, __global float* y,
                    const int C, const int H, const int Wd, const int Bn)
{
    int gid = (int)get_global_id(0);
    int h2 = H / 2, w2 = Wd / 2;
    int total = C * h2 * w2;
    int n = gid / total;
    if (n >= Bn) return;
    int r = gid - n * total;
    int c = r / (h2 * w2);
    int rem = r - c * h2 * w2;
    int i = rem / w2;
    int j = rem - i * w2;
    int base = ((n * C + c) * H + 2 * i) * Wd + 2 * j;
    float m = fmax(fmax(x[base], x[base + 1]),
                   fmax(x[base + Wd], x[base + Wd + 1]));
    y[((n * C + c) * h2 + i) * w2 + j] = m;
}

__kernel void up2(__global const float* x, __global float* y,
                  const int C, const int H, const int Wd, const int Bn)
{
    int gid = (int)get_global_id(0);
    int H2 = 2 * H, W2 = 2 * Wd;
    int total = C * H2 * W2;
    int n = gid / total;
    if (n >= Bn) return;
    int r = gid - n * total;
    int c = r / (H2 * W2);
    int rem = r - c * H2 * W2;
    int i = rem / W2;
    int j = rem - i * W2;
    y[((n * C + c) * H2 + i) * W2 + j] =
        x[((n * C + c) * H + i / 2) * Wd + j / 2];
}

__kernel void cat(__global const float* a, __global const float* c,
                  __global float* y, const int Ca, const int Cb,
                  const int H, const int Wd, const int Bn)
{
    int gid = (int)get_global_id(0);
    int C = Ca + Cb;
    int total = C * H * Wd;
    int n = gid / total;
    if (n >= Bn) return;
    int r = gid - n * total;
    int ch = r / (H * Wd);
    int rem = r - ch * H * Wd;
    if (ch < Ca)
        y[(n * C + ch) * H * Wd + rem] = a[(n * Ca + ch) * H * Wd + rem];
    else
        y[(n * C + ch) * H * Wd + rem] =
            c[(n * Cb + (ch - Ca)) * H * Wd + rem];
}
"""

_CL: dict = {}
_CL_W: dict = {}
_CL_PIPE: dict = {}


def _cl_weights(model: str):
    """Upload model weights once (per model) to the device."""
    if model in _CL_W:
        return _CL_W[model]
    clm, ctx = _CL["cl"], _CL["ctx"]
    mf = clm.mem_flags
    P = RU_P if model == "resunet" else DC_P
    dummy = clm.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                       hostbuf=np.zeros(1, np.float32))
    ws = []
    for p in P:
        d = {}
        for key in ("W", "b", "g", "b2", "rm", "rv"):
            if key in p:
                host = np.ascontiguousarray(p[key], np.float32)
                d[key] = clm.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                                    hostbuf=host)
            else:
                d[key] = dummy
        ws.append(d)
    _CL_W[model] = ws
    return ws


def _cl_pipeline(model: str, B: int):
    """(input_buf, output_buf, op list) for a model & batch; cached."""
    key = (model, B)
    if key in _CL_PIPE:
        return _CL_PIPE[key]
    clm, ctx = _CL["cl"], _CL["ctx"]
    mf = clm.mem_flags
    i32 = np.int32

    def mk(shape):
        return clm.Buffer(ctx, mf.READ_WRITE, int(np.prod(shape)) * 4)

    w = _cl_weights(model)
    ops = []
    if model == "resunet":
        A0 = mk((B, 5, 16, 16))
        A1 = mk((B, 24, 16, 16)); T1 = mk((B, 24, 16, 16))
        A2 = mk((B, 24, 16, 16))
        A3 = mk((B, 24, 8, 8))
        A4 = mk((B, 40, 8, 8)); T4 = mk((B, 40, 8, 8))
        A5 = mk((B, 40, 8, 8))
        A6 = mk((B, 40, 4, 4))
        A7 = mk((B, 64, 4, 4))
        A9 = mk((B, 64, 8, 8))
        A10 = mk((B, 104, 8, 8))
        A11 = mk((B, 40, 8, 8))
        A12 = mk((B, 40, 16, 16))
        A13 = mk((B, 64, 16, 16))
        A14 = mk((B, 24, 16, 16))
        A15 = mk((B, 5, 16, 16))

        def conv(x, wi, y, C, H, Wd, O, flags):
            d = w[wi]
            ops.append(("conv_bn_relu",
                        (x, d["W"], d["b"], d["g"], d["b2"], d["rm"],
                         d["rv"], y, i32(C), i32(H), i32(Wd), i32(O),
                         i32(B), i32(flags)),
                        (B * O * H * Wd,)))

        conv(A0, 0, A1, 5, 16, 16, 24, 3)          # bn+relu
        conv(A1, 1, T1, 24, 16, 16, 24, 1)         # bn only (residual)
        ops.append(("add_relu", (T1, A1, A2, i32(B * 24 * 16 * 16)),
                    (B * 24 * 16 * 16,)))
        ops.append(("pool2", (A2, A3, i32(24), i32(16), i32(16), i32(B)),
                    (B * 24 * 8 * 8,)))
        conv(A3, 2, A4, 24, 8, 8, 40, 3)
        conv(A4, 3, T4, 40, 8, 8, 40, 1)
        ops.append(("add_relu", (T4, A4, A5, i32(B * 40 * 8 * 8)),
                    (B * 40 * 8 * 8,)))
        ops.append(("pool2", (A5, A6, i32(40), i32(8), i32(8), i32(B)),
                    (B * 40 * 4 * 4,)))
        conv(A6, 4, A7, 40, 4, 4, 64, 3)
        ops.append(("up2", (A7, A9, i32(64), i32(4), i32(4), i32(B)),
                    (B * 64 * 8 * 8,)))
        ops.append(("cat", (A9, A4, A10, i32(64), i32(40), i32(8), i32(8),
                            i32(B)), (B * 104 * 8 * 8,)))
        conv(A10, 5, A11, 104, 8, 8, 40, 3)
        ops.append(("up2", (A11, A12, i32(40), i32(8), i32(8), i32(B)),
                    (B * 40 * 16 * 16,)))
        ops.append(("cat", (A12, A1, A13, i32(40), i32(24), i32(16),
                            i32(16), i32(B)), (B * 64 * 16 * 16,)))
        conv(A13, 6, A14, 64, 16, 16, 24, 3)
        conv(A14, 7, A15, 24, 16, 16, 5, 0)        # linear output
        out = A15
    else:
        A0 = mk((B, 5, 16, 16))
        A1 = mk((B, 16, 16, 16))
        A2 = mk((B, 16, 16, 16))
        A3 = mk((B, 16, 8, 8))
        A4 = mk((B, 32, 8, 8))
        A5 = mk((B, 32, 4, 4))
        A6 = mk((B, 8, 4, 4))
        A7 = mk((B, 8, 8, 8))
        A8 = mk((B, 32, 8, 8))
        A9 = mk((B, 32, 16, 16))
        A10 = mk((B, 16, 16, 16))
        A11 = mk((B, 5, 16, 16))

        def conv(x, wi, y, C, H, Wd, O, flags):
            d = w[wi]
            ops.append(("conv_bn_relu",
                        (x, d["W"], d["b"], d["g"], d["b2"], d["rm"],
                         d["rv"], y, i32(C), i32(H), i32(Wd), i32(O),
                         i32(B), i32(flags)),
                        (B * O * H * Wd,)))

        conv(A0, 0, A1, 5, 16, 16, 16, 2)          # relu only (no BN)
        conv(A1, 1, A2, 16, 16, 16, 16, 2)
        ops.append(("pool2", (A2, A3, i32(16), i32(16), i32(16), i32(B)),
                    (B * 16 * 8 * 8,)))
        conv(A3, 2, A4, 16, 8, 8, 32, 2)
        ops.append(("pool2", (A4, A5, i32(32), i32(8), i32(8), i32(B)),
                    (B * 32 * 4 * 4,)))
        conv(A5, 3, A6, 32, 4, 4, 8, 2)
        ops.append(("up2", (A6, A7, i32(8), i32(4), i32(4), i32(B)),
                    (B * 8 * 8 * 8,)))
        conv(A7, 4, A8, 8, 8, 8, 32, 2)
        ops.append(("up2", (A8, A9, i32(32), i32(8), i32(8), i32(B)),
                    (B * 32 * 16 * 16,)))
        conv(A9, 5, A10, 32, 16, 16, 16, 2)
        conv(A10, 6, A11, 16, 16, 16, 5, 0)        # linear output
        out = A11
    _CL_PIPE[key] = (A0, out, ops)
    return _CL_PIPE[key]


def run_opencl(model: str, patches: np.ndarray) -> np.ndarray:
    """Full-net inference on the OpenCL device (H2D + kernels + D2H)."""
    clm, queue = _CL["cl"], _CL["queue"]
    outs = np.empty((len(patches), 5, 16, 16), np.float32)
    for s in range(0, len(patches), CL_BATCH):
        chunk = patches[s:s + CL_BATCH]
        B = len(chunk)
        A0, out, ops = _cl_pipeline(model, B)
        clm.enqueue_copy(queue, A0,
                         np.ascontiguousarray(chunk, np.float32))
        for name, args, gs in ops:
            _CL["k"][name](queue, gs, None, *args)
        clm.enqueue_copy(queue, outs[s:s + B], out)
    queue.finish()
    return outs


def init_opencl() -> bool:
    """Find an OpenCL GPU, build the kernels, warm both pipelines."""
    import pyopencl as cl
    dev = None
    for plat in cl.get_platforms():
        for d in plat.get_devices():
            if d.type & cl.device_type.GPU:
                dev = d
                break
        if dev:
            break
    if dev is None:
        print("[OCL  ] no OpenCL GPU device found")
        return False
    ctx = cl.Context([dev])
    queue = cl.CommandQueue(ctx)
    prog = cl.Program(ctx, CL_SRC).build()
    k = {name: getattr(prog, name) for name in
         ("conv_bn_relu", "add_relu", "pool2", "up2", "cat")}
    _CL.update(cl=cl, ctx=ctx, queue=queue, prog=prog, dev=dev, k=k)
    print(f"[OCL  ] built on {dev.name} | {dev.max_compute_units} CUs | "
          f"{dev.global_mem_size / 1e9:.1f} GB | {dev.version}")
    for model in ("deepcnn", "resunet"):            # warm compile + pipeline
        run_opencl(model, np.zeros((4, 5, 16, 16), np.float32))
    return True


# ============================================================ timing
def timed(fn, repeats: int = REPEATS, warmup: int = WARMUP) -> list:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return ts


def bench_row(model: str, mode: str, p: int, patches: np.ndarray,
              repeats: int, quick: bool) -> dict:
    """Time one (model, mode, p) configuration; returns summary row."""
    n = len(patches)
    spans = _spans(n, p)

    if mode in ("serial", "blas"):
        fn = lambda: run_numpy(model, patches)                 # noqa: E731
        with threadpool_limits(limits=p):
            ts = timed(fn, repeats)

    elif mode == "threads":
        _W["model"] = model
        _W["patches"] = patches
        with threadpool_limits(limits=1), ThreadPoolExecutor(p) as ex:
            fn = lambda: list(ex.map(_work, spans))            # noqa: E731
            ts = timed(fn, repeats)

    elif mode == "processes":
        with threadpool_limits(limits=1), \
                ProcessPoolExecutor(max_workers=p, initializer=_init_worker,
                                    initargs=(model, patches)) as ex:
            fn = lambda: list(ex.map(_work, spans))            # noqa: E731
            ts = timed(fn, repeats)

    elif mode == "numba":
        if not NB_OK:
            return {}
        with threadpool_limits(limits=1):
            fn = lambda: run_numba(model, patches, p)          # noqa: E731
            ts = timed(fn, repeats, warmup=1)

    elif mode == "opencl":
        if not CL_OK:
            return {}
        with threadpool_limits(limits=1):
            fn = lambda: run_opencl(model, patches)            # noqa: E731
            ts = timed(fn, repeats, warmup=1)

    else:                                                      # pragma: no cover
        raise ValueError(mode)

    t = float(np.mean(ts))
    macs = (RU_MACS if model == "resunet" else DC_MACS) * n
    return {"model": model, "mode": mode, "p": p, "n_patches": n,
            "t_mean": t, "t_min": float(np.min(ts)),
            "t_std": float(np.std(ts)), "repeats": repeats,
            "patches_per_s": n / t, "gmac_per_s": macs / t / 1e9,
            "macs_total": macs, "ts": [round(v, 6) for v in ts]}


# ============================================================ metrics
def scaling_rows(times: list) -> list:
    """Add S_p, E_p, Karp-Flatt to every timing row (per model+mode family)."""
    out = []
    for model in sorted({r["model"] for r in times}):
        fams = sorted({r["mode"] for r in times
                       if r["model"] == model and r["mode"] != "serial"})
        ref = next((r for r in times if r["model"] == model
                    and r["mode"] == "serial"), None)
        for mode in fams:
            rows = sorted([r for r in times if r["model"] == model
                           and r["mode"] == mode], key=lambda r: r["p"])
            if not rows:
                continue
            # self baseline = this family at p=1 (or smallest p)
            self1 = rows[0]["t_mean"] if rows[0]["p"] == 1 else None
            for r in rows:
                p = r["p"]
                s_abs = (ref["t_mean"] / r["t_mean"]) if ref else float("nan")
                if self1 and p == rows[0]["p"]:
                    s_self = 1.0
                elif self1:
                    s_self = self1 / r["t_mean"]
                else:
                    s_self = float("nan")
                eff = s_self / p if p else float("nan")
                kf = ((1 / s_self - 1 / p) / (1 - 1 / p)
                      if s_self and p > 1 else float("nan"))
                out.append({**{k: r[k] for k in
                               ("model", "mode", "p", "n_patches", "t_mean",
                                "t_min", "t_std", "patches_per_s",
                                "gmac_per_s")},
                            "speedup_ref": round(s_abs, 4),
                            "speedup_self": round(s_self, 4),
                            "efficiency": round(eff, 4),
                            "karp_flatt": (round(kf, 4)
                                           if kf == kf else "")})
    return out


def amdahl_fit(rows: list) -> dict:
    """Least-squares fit of 1/S_p = f + (1-f)/p for each (model, mode)."""
    fits = {}
    for model in sorted({r["model"] for r in rows}):
        for mode in sorted({r["mode"] for r in rows
                            if r["model"] == model}):
            pts = [(r["p"], r["speedup_self"]) for r in rows
                   if r["model"] == model and r["mode"] == mode
                   and r["p"] > 1 and r["speedup_self"] == r["speedup_self"]]
            if len(pts) < 2:
                continue
            A = np.array([[1.0, 1.0 / p] for p, _ in pts])
            y = np.array([1.0 / s for _, s in pts])
            try:
                (f, c), *_ = np.linalg.lstsq(A, y, rcond=None)
                # 1/S = f + (1-f)/p  ->  intercept f, slope (1-f)
                slope = c
                f = max(0.0, min(1.0, f))
                fits[f"{model}/{mode}"] = {
                    "serial_fraction": round(float(f), 4),
                    "max_speedup": round(float(1 / f), 2) if f > 0 else "inf",
                    "karp_flatt_mean": round(float(np.nanmean(
                        [r["karp_flatt"] for r in rows
                         if r["model"] == model and r["mode"] == mode
                         and r["karp_flatt"] != ""])), 4),
                }
            except Exception:                                  # pragma: no cover
                pass
    return fits


def weak_rows(times_weak: list) -> list:
    out = []
    for model in sorted({r["model"] for r in times_weak}):
        for mode in sorted({r["mode"] for r in times_weak
                            if r["model"] == model}):
            rows = sorted([r for r in times_weak if r["model"] == model
                           and r["mode"] == mode], key=lambda r: r["p"])
            if not rows:
                continue
            t1 = rows[0]["t_mean"]
            for r in rows:
                out.append({"model": model, "mode": mode, "p": r["p"],
                            "n_patches": r["n_patches"],
                            "t_mean": round(r["t_mean"], 4),
                            "weak_efficiency": round(t1 / r["t_mean"], 4),
                            "gmac_per_s": round(r["gmac_per_s"], 3)})
    return out


# ============================================================ charts
def make_charts(scaling: list, weak: list, times: list, fits: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in scaling})
    modes = ["blas", "threads", "processes", "numba", "opencl"]
    colors = {"blas": "#2b6cb0", "threads": "#2f855a",
              "processes": "#c05621", "numba": "#6b46c1", "opencl": "#c53030"}

    def _sub(ax, model, key, ylabel, ideal=False, logy=False):
        for mode in modes:
            if mode == "opencl":          # single GPU point -> own chart
                continue
            pts = sorted([(r["p"], r[key]) for r in scaling
                          if r["mode"] == mode and r["model"] == model
                          and r[key] == r[key]], key=lambda t: t[0])
            if not pts:
                continue
            ax.plot([p for p, _ in pts], [v for _, v in pts], "o-",
                    color=colors[mode], label=mode, lw=1.6, ms=4)
        if ideal:
            ps = sorted({r["p"] for r in scaling
                         if r["model"] == model and r["mode"] != "opencl"})
            ax.plot(ps, ps, "--", color="#a0aec0", label="ideal")
        ax.set_xlabel("parallel degree p")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted({r["p"] for r in scaling
                              if r["model"] == model}))
        ax.grid(alpha=.3)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=8, loc="upper left")

    def _row(fname, title_of, key_of, **kw):
        fig, axes = plt.subplots(1, len(models),
                                 figsize=(4.6 * len(models), 3.8))
        if len(models) == 1:
            axes = [axes]
        for ax_i, ax in enumerate(axes):
            m = models[ax_i]
            _sub(ax, m, key_of, **kw)
            ax.set_title(title_of(m))
        fig.tight_layout()
        fig.savefig(PERF / fname, dpi=130)
        plt.close(fig)

    _row("perf_speedup.png", lambda m: f"{m} — strong-scaling speedup",
         "speedup_self", ylabel="speedup  S_p = T1/T_p", ideal=True)
    _row("perf_efficiency.png", lambda m: f"{m} — parallel efficiency",
         "efficiency", ylabel="efficiency  E_p = S_p / p")
    _row("perf_times.png", lambda m: f"{m} — wall-clock time (log)",
         "t_mean", ylabel="T_p  seconds", logy=True)

    # --- strong vs weak (partitioned modes) ---
    if weak:
        fig, axes = plt.subplots(1, len(models),
                                 figsize=(4.6 * len(models), 3.8))
        if len(models) == 1:
            axes = [axes]
        for ax_i, ax in enumerate(axes):
            m = models[ax_i]
            for mode in ("processes", "threads", "numba"):
                s = sorted([(r["p"], r["efficiency"]) for r in scaling
                            if r["model"] == m and r["mode"] == mode],
                           key=lambda t: t[0])
                w = sorted([(r["p"], r["weak_efficiency"]) for r in weak
                            if r["model"] == m and r["mode"] == mode],
                           key=lambda t: t[0])
                if s:
                    ax.plot([p for p, _ in s], [v for _, v in s], "o-",
                            color=colors[mode], label=f"{mode} strong")
                if w:
                    ax.plot([p for p, _ in w], [v for _, v in w], "s--",
                            color=colors[mode], alpha=.6,
                            label=f"{mode} weak")
            ax.axhline(1.0, ls=":", color="#a0aec0")
            ax.set_ylim(0, 1.25)
            ax.set_xlabel("parallel degree p")
            ax.set_ylabel("efficiency")
            ax.set_title(f"{m} — strong vs weak scaling")
            ax.grid(alpha=.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(PERF / "perf_strong_weak.png", dpi=130)
        plt.close(fig)

    # --- best-of-each-mode bar chart (CPU vs GPU) ---
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.8))
    if len(models) == 1:
        axes = [axes]
    for ax_i, ax in enumerate(axes):
        m = models[ax_i]
        best = {}
        for r in scaling:
            if r["model"] != m:
                continue
            if r["mode"] not in best or r["t_mean"] < best[r["mode"]]["t_mean"]:
                best[r["mode"]] = r
        order = [k for k in ("blas", "threads", "processes", "numba", "opencl")
                 if k in best]
        ax.bar(order, [best[k]["t_mean"] for k in order],
               color=[colors[k] for k in order])
        for i, k in enumerate(order):
            ax.text(i, best[k]["t_mean"], f"{best[k]['t_mean']:.2f}s",
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("best T_p (seconds)")
        ax.set_title(f"{m} — fastest configuration per mode")
        ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(PERF / "perf_modes.png", dpi=130)
    plt.close(fig)
    print(f"[CHART] {PERF}/perf_*.png written")


# ============================================================ main
def machine_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "numpy": np.__version__,
    }
    try:
        import ctypes
        kb = ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(
            ctypes.byref(kb))
        info["ram_gb"] = round(kb.value / 1024 / 1024, 1)
    except Exception:                                          # pragma: no cover
        pass
    try:
        import numba
        info["numba"] = numba.__version__
        info["numba_threads"] = numba.config.NUMBA_NUM_THREADS
    except Exception:
        pass
    try:
        info["blas"] = [t for t in threadpool_info()]
    except Exception:
        pass
    try:
        import pyopencl as cl
        info["opencl"] = [{"platform": p.name, "devices": [
            {"name": d.name, "cus": d.max_compute_units,
             "version": d.version} for d in p.get_devices()]}
            for p in cl.get_platforms()]
    except Exception:
        pass
    return info


def main():
    global RU_P, DC_P, RU_MACS, DC_MACS, CL_OK, N_PATCHES, N_WEAK, REPEATS, SWEEP

    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="tiny smoke run (fast plumbing check)")
    ap.add_argument("--no-numba", action="store_true")
    ap.add_argument("--no-opencl", action="store_true")
    args = ap.parse_args()

    if args.quick:
        N_PATCHES, N_WEAK, REPEATS, SWEEP = 256, 128, 1, [1, 2]

    PERF.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("CRYOGUARD-PK | STEP 18 - Parallel & Distributed Computing benchmarks")
    print(f"workload: N={N_PATCHES} patches strong / {N_WEAK} per worker weak "
          f"| repeats={REPEATS} | sweep={SWEEP}")
    print("=" * 78)

    # ---- models -----------------------------------------------------------
    ensure_params()
    print(f"[MODEL] resunet: {len(RU_P)} layers, "
          f"{sum(v.size for p in RU_P for v in p.values()):,} values | "
          f"MACs/patch={RU_MACS:,}")
    print(f"[MODEL] deepcnn: {len(DC_P)} layers, MACs/patch={DC_MACS:,}")
    if not (PROC / "resunet_weights.json").exists():          # pragma: no cover
        print("[MODEL] WARNING resunet_weights.json missing -> random weights")

    patches = make_patches(N_PATCHES)
    print(f"[DATA ] {patches.shape} real AOI patches "
          f"({patches.nbytes / 1e6:.1f} MB)")

    # ---- correctness: numpy vs numba -------------------------------------
    if not args.no_numba and init_numba():
        for model in ("deepcnn", "resunet"):
            a = run_numpy(model, patches[:8])
            b = run_numba(model, patches[:8], 1)
            d = float(np.max(np.abs(a - b)))
            print(f"[VERIFY] numpy vs numba [{model}] max abs diff = {d:.3e}")
            assert d < 1e-3, f"numba mismatch for {model}: {d}"
        NB_OK = True

    if not args.no_opencl:
        try:
            CL_OK = init_opencl()
        except Exception as exc:                              # pragma: no cover
            print(f"[OCL  ] skipped: {type(exc).__name__}: {exc}")
            CL_OK = False

    # ---- strong scaling ---------------------------------------------------
    times = []
    models = ["deepcnn", "resunet"]
    configs = ([("serial", 1)] + [("blas", p) for p in SWEEP]
               + [("threads", p) for p in SWEEP]
               + [("processes", p) for p in SWEEP]
               + ([("numba", p) for p in SWEEP] if NB_OK else [])
               + ([("opencl", 1)] if CL_OK else []))
    for model in models:
        print(f"\n--- strong scaling: {model} ({N_PATCHES} patches) ---")
        for mode, p in configs:
            row = bench_row(model, mode, p, patches, REPEATS, args.quick)
            if not row:
                continue
            times.append(row)
            print(f"  {mode:9s} p={p:2d} | T={row['t_mean']:7.3f}s "
                  f"±{row['t_std']:.3f} | {row['patches_per_s']:8.1f} patch/s "
                  f"| {row['gmac_per_s']:7.2f} GMAC/s")

    scaling = scaling_rows(times)
    fits = amdahl_fit(scaling)

    # ---- weak scaling -----------------------------------------------------
    times_weak = []
    if not args.quick:
        weak_patches = {p: make_patches(N_WEAK * p, seed=SEED + p)
                        for p in SWEEP}
        for model in models:
            print(f"\n--- weak scaling: {model} ({N_WEAK} patches/worker) ---")
            for mode in ("threads", "processes", "numba"):
                if mode == "numba" and not NB_OK:
                    continue
                for p in SWEEP:
                    wp = weak_patches[p]
                    row = bench_row(model, mode, p, wp, REPEATS, args.quick)
                    if not row:
                        continue
                    times_weak.append(row)
                    print(f"  {mode:9s} p={p:2d} | N={len(wp):5d} | "
                          f"T={row['t_mean']:7.3f}s")
    weak = weak_rows(times_weak)

    # ---- persist ----------------------------------------------------------
    def write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    flat_times = [{k: v for k, v in r.items() if k != "ts"} for r in times]
    write_csv(PERF / "perf_times.csv", flat_times)
    write_csv(PERF / "perf_scaling.csv", scaling)
    write_csv(PERF / "perf_weak.csv", weak)

    summary = {
        "config": {"n_patches_strong": N_PATCHES, "n_patches_weak_per_worker":
                   N_WEAK, "repeats": REPEATS, "sweep": SWEEP,
                   "batch_numpy": BATCH, "seed": SEED,
                   "numba": NB_OK, "opencl": CL_OK},
        "machine": machine_info(),
        "amdahl_fit": fits,
        "results": {"strong": scaling, "weak": weak},
        "best": {},
        "cpu_vs_gpu": {},
    }
    for model in models:
        rows = [r for r in scaling if r["model"] == model]
        if not rows:
            continue
        b = min(rows, key=lambda r: r["t_mean"])
        summary["best"][model] = {"mode": b["mode"], "p": b["p"],
                                  "t_mean": b["t_mean"],
                                  "speedup_ref": b["speedup_ref"]}
        ref = next((r for r in rows if r["mode"] == "blas" and r["p"] == 1),
                   None)
        if ref:
            summary["best"][model]["serial_t"] = ref["t_mean"]
        gpu = next((r for r in rows if r["mode"] == "opencl"), None)
        if gpu and ref:
            summary["cpu_vs_gpu"][model] = {
                "cpu_serial_t": ref["t_mean"], "gpu_t": gpu["t_mean"],
                "gpu_vs_cpu_serial": round(ref["t_mean"] / gpu["t_mean"], 3)}
    (PERF / "perf_summary.json").write_text(
        json.dumps(summary, indent=1, default=str), encoding="utf-8")

    make_charts(scaling, weak, times, fits)

    print("\n" + "=" * 78)
    print("AMD Amdahl / Karp-Flatt fits (serial fraction f, max speedup 1/f):")
    for k, v in fits.items():
        print(f"  {k:24s} f={v['serial_fraction']:.3f}  "
              f"max_speedup={v['max_speedup']}  "
              f"Karp-Flatt={v['karp_flatt_mean']}")
    print(f"[SAVED] {PERF}/perf_{{times,scaling,weak}}.csv, perf_summary.json")
    print("STEP 18 DONE")
    print("=" * 78)


if __name__ == "__main__":
    main()
