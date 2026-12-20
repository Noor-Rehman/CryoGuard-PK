"""
CryoGuard-PK | Step 16: Deep CNN autoencoder (from-scratch NumPy) + live export
===============================================================================
Proposal Sec 7.3/8.2 - a genuine deep-learning technique in the pipeline:

  * Convolutional autoencoder (5 -> 16 -> 16 |pool| 32 |pool| 8 -> up 32 ->
    up 16 -> 5) trained UNSUPERVISED on "Baseline" (stable) cells, exactly
    as the proposal requires (no labels -> anomaly detection by
    reconstruction error).
  * Framework-free: PyTorch / TensorFlow DLLs are blocked on this machine by
    an Application Control policy, so the CNN is implemented from scratch in
    NumPy (im2col convolution, max-pool, nearest upsample, ReLU, MSE loss,
    Adam). Analytic gradients are verified against finite differences
    (--check) before training.
  * Inputs are EXACTLY the 5 feature channels the dashboard already carries
    (|dVV|, |dVH|, dNDSI, slope, elev @ 1/4 res), quantized to uint8 with the
    same p1/p99 rule as step 11, so the browser can replay the identical
    forward pass on click (live in-browser inference).

Outputs:
  data/processed/anomaly_dl.npz        score grid (1/4 res) + meta
  data/processed/deep_cnn_weights.json weights (base64 f32) + norm + ranges
  outputs/dl_vs_baselines_metrics.csv  DL vs IF / AE agreement

Run:  python scripts/16_train_deep_cnn.py [--check]
"""

import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"

SEED = 42
PATCH = 16           # 16x16 cells @ 40 m = 640 m context
TRAIN_CELLS = 8000
BATCH = 64
SCORE_BATCH = 512
EPOCHS = 15
LR = 1e-3            # Adam
FSTEP = 4            # 1/4 res (same as payload features)

# graph: conv layers carry (in, out, relu); pool / up are parameter-free
GRAPH = [
    ("conv", 5, 16, True),
    ("conv", 16, 16, True),
    ("pool",),
    ("conv", 16, 32, True),
    ("pool",),
    ("conv", 32, 8, True),
    ("up",),
    ("conv", 8, 32, True),
    ("up",),
    ("conv", 32, 16, True),
    ("conv", 16, 5, False),
]


# ----------------------------------------------------------------- features
def build_features() -> tuple[np.ndarray, list[dict]]:
    """uint8 feature stack exactly as step 11 encodes it (p1/p99 -> 0..254)."""
    scz = np.load(PROC / "slope_change.npz", allow_pickle=True)
    cube = np.load(PROC / "Shisper_2022_Cube.npz", allow_pickle=True)
    bl = list(cube["bands"])
    raw = [
        np.abs(scz["dVV"]),
        np.abs(scz["dVH"]),
        scz["dNDSI"],
        cube["data"][bl.index("DEM_Slope")],
        cube["data"][bl.index("DEM_Elevation")],
    ]
    encs, ranges = [], []
    for arr in raw:
        small = arr[::FSTEP, ::FSTEP]
        fin = np.isfinite(small)
        lo, hi = np.nanpercentile(small, [1, 99])
        lo, hi = round(float(lo), 4), round(float(hi), 4)
        enc = np.full(small.shape, 255, np.uint8)
        enc[fin] = np.clip(np.round((small[fin] - lo) / (hi - lo + 1e-9) * 254),
                           0, 254).astype(np.uint8)
        encs.append(enc)
        ranges.append({"lo": lo, "hi": hi})
    return np.stack(encs), ranges          # (5, 234, 784), [{lo,hi}]


def any_pool(mask: np.ndarray, f: int = FSTEP) -> np.ndarray:
    """mask (full res) -> cell mask: True when ANY pixel in the fxf block is."""
    vh, vw = mask.shape
    dh, dw = (vh + f - 1) // f, (vw + f - 1) // f
    p = np.zeros((dh * f, dw * f), bool)
    p[:vh, :vw] = mask
    return p.reshape(dh, f, dw, f).any(axis=(1, 3))


# ----------------------------------------------------------------- engine
def conv_fwd(x: np.ndarray, W: np.ndarray, b: np.ndarray, cache: dict | None):
    """x (B,C,H,W), zero-padded kxk conv (k=3 or 1) -> (B,O,H,W)."""
    B, C, H, Wd = x.shape
    k = W.shape[-1]
    p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))) if p else x
    I = C * k * k
    cols = np.empty((B, I, H * Wd), dtype=x.dtype)
    i = 0
    for ic in range(C):
        for ky in range(k):
            for kx in range(k):
                cols[:, i, :] = xp[:, ic, ky:ky + H, kx:kx + Wd].reshape(B, -1)
                i += 1
    y = (W.reshape(W.shape[0], I) @ cols + b[None, :, None]
         ).reshape(B, W.shape[0], H, Wd)
    if cache is not None:
        cache["x"], cache["cols"] = x, cols
    return y


def conv_bwd(dy: np.ndarray, W: np.ndarray, cache: dict):
    x, cols = cache["x"], cache["cols"]
    B, C, H, Wd = x.shape
    k = W.shape[-1]
    p = k // 2
    O, I = W.shape[0], C * k * k
    dyf = dy.reshape(B, O, -1)
    dW = np.einsum("bop,bip->oi", dyf, cols).reshape(W.shape)
    db = dyf.sum(axis=(0, 2))
    dcols = W.reshape(O, I).T @ dyf                       # (B,I,HW)
    xp = np.zeros((B, C, H + 2 * p, Wd + 2 * p), dtype=x.dtype) if p \
        else np.zeros_like(x)
    i = 0
    for ic in range(C):
        for ky in range(k):
            for kx in range(k):
                xp[:, ic, ky:ky + H, kx:kx + Wd] += dcols[:, i, :].reshape(B, H, Wd)
                i += 1
    dx = xp[:, :, p:p + H, p:p + Wd] if p else xp
    return dx, dW, db


def pool_fwd(x: np.ndarray, cache: dict | None):
    """2x2 stride-2 max-pool. Flattens the 2x2 window to axis 4 for argmax."""
    B, C, H, Wd = x.shape
    h2, w2 = H // 2, Wd // 2
    r = x.reshape(B, C, h2, 2, w2, 2).transpose(0, 1, 2, 4, 3, 5)  # (B,C,h2,w2,2,2)
    rf = r.reshape(B, C, h2, w2, 4)
    idx = rf.argmax(axis=4)
    if cache is not None:
        cache["rf"], cache["idx"] = rf, idx
    return np.take_along_axis(rf, idx[..., None], axis=4).squeeze(4)


def pool_bwd(dy: np.ndarray, cache: dict):
    rf, idx = cache["rf"], cache["idx"]
    B, C, h2, w2 = idx.shape
    drf = np.zeros_like(rf)
    np.put_along_axis(drf, idx[..., None], dy[..., None], axis=4)
    return (drf.reshape(B, C, h2, w2, 2, 2)
            .transpose(0, 1, 2, 4, 3, 5)
            .reshape(B, C, h2 * 2, w2 * 2))


def up_fwd(x: np.ndarray, cache: dict | None):
    if cache is not None:
        cache["x"] = x
    return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)


def up_bwd(dy: np.ndarray, cache: dict):
    x = cache["x"]
    B, C, H, Wd = x.shape
    return dy.reshape(B, C, H, 2, Wd, 2).sum(axis=(3, 5))


def net_fwd(x: np.ndarray, params: list, graph, caches=None):
    a = x
    ci = 0
    for li, op in enumerate(graph):
        c = caches[li] if caches is not None else None
        if op[0] == "conv":
            a = conv_fwd(a, params[ci]["W"], params[ci]["b"], c)
            if op[3]:                                   # relu
                m = a > 0
                if c is not None:
                    c["relu"] = m
                a = np.where(m, a, 0)
            ci += 1
        elif op[0] == "pool":
            a = pool_fwd(a, c)
        else:
            a = up_fwd(a, c)
    return a


def net_bwd(dy: np.ndarray, params: list, graph, caches) -> list:
    grads = [{"W": np.zeros_like(p["W"]), "b": np.zeros_like(p["b"])}
             for p in params]
    ci = len(params) - 1
    a = dy
    for li in range(len(graph) - 1, -1, -1):
        op = graph[li]
        c = caches[li]
        if op[0] == "conv":
            if op[3]:
                a = a * c["relu"]
            dx, dW, db = conv_bwd(a, params[ci]["W"], c)
            grads[ci]["W"] += dW
            grads[ci]["b"] += db
            a = dx
            ci -= 1
        elif op[0] == "pool":
            a = pool_bwd(a, c)
        else:
            a = up_bwd(a, c)
    return grads


def init_params(graph, rng) -> list:
    params = []
    for op in graph:
        if op[0] != "conv":
            continue
        ic, oc, relu = op[1], op[2], op[3]
        k = 3
        fan_in = ic * k * k
        std = np.sqrt(2.0 / fan_in) if relu else np.sqrt(1.0 / fan_in)
        params.append({
            "W": rng.normal(0, std, (oc, ic, k, k)).astype(np.float32),
            "b": np.zeros(oc, np.float32),
        })
    return params


class Adam:
    def __init__(self, params, lr=LR):
        self.lr, self.b1, self.b2, self.eps = lr, 0.9, 0.999, 1e-8
        self.t = 0
        self.m = [{"W": np.zeros_like(p["W"]), "b": np.zeros_like(p["b"])}
                  for p in params]
        self.v = [{"W": np.zeros_like(p["W"]), "b": np.zeros_like(p["b"])}
                  for p in params]

    def step(self, params, grads):
        self.t += 1
        b1t = 1 - self.b1 ** self.t
        b2t = 1 - self.b2 ** self.t
        for i, p in enumerate(params):
            for k in ("W", "b"):
                g = grads[i][k]
                self.m[i][k] = self.b1 * self.m[i][k] + (1 - self.b1) * g
                self.v[i][k] = self.b2 * self.v[i][k] + (1 - self.b2) * g * g
                p[k] -= (self.lr * (self.m[i][k] / b1t)
                         / (np.sqrt(self.v[i][k] / b2t) + self.eps))


# ------------------------------------------------------------ dev: gradcheck
def grad_check() -> bool:
    """Central finite differences vs analytic backprop on a tiny net."""
    rng = np.random.default_rng(0)
    g = [("conv", 3, 4, True), ("pool",), ("conv", 4, 6, True),
         ("up",), ("conv", 6, 3, False)]
    params = init_params(g, rng)
    for p in params:
        p["W"] = rng.normal(0, 0.3, p["W"].shape).astype(np.float64)
        p["b"] = rng.normal(0, 0.1, p["b"].shape).astype(np.float64)
    x = rng.normal(0, 1, (2, 3, 8, 8)).astype(np.float64)

    def loss():
        caches = [{} for _ in g]
        y = net_fwd(x, params, g, caches)
        d = y - x
        return float((d * d).mean()), caches, y

    L0, caches, y0 = loss()
    dy = 2.0 * (y0 - x) / x.size
    grads = net_bwd(dy, params, g, caches)

    errs = []
    rng2 = np.random.default_rng(1)
    for li in range(len(params)):
        for k in ("W", "b"):
            arr, garr = params[li][k], grads[li][k]
            for _ in range(6):
                idx = np.unravel_index(
                    int(rng2.integers(0, arr.size)), arr.shape)
                eps = 1e-6
                old = arr[idx]
                arr[idx] = old + eps
                Lp, _, _ = loss()
                arr[idx] = old - eps
                Lm, _, _ = loss()
                arr[idx] = old
                num = (Lp - Lm) / (2 * eps)
                ana = garr[idx]
                errs.append(abs(num - ana) / max(abs(num), abs(ana), 1e-8))
    worst = max(errs)
    print(f"[CHECK] loss={L0:.6f}  worst relative grad error = {worst:.3e} "
          f"({len(errs)} probes)")
    ok = worst < 1e-5
    print("[CHECK]", "PASS - analytic gradients match finite differences"
          if ok else "FAIL - fix backprop before training")
    return ok


# ----------------------------------------------------------------- training
def main() -> None:
    if "--check" in sys.argv:
        sys.exit(0 if grad_check() else 1)

    print("=" * 78)
    print("CRYOGUARD-PK | STEP 16 - Deep CNN autoencoder (NumPy from scratch)")
    print(f"seed={SEED} | patch={PATCH} | train_cells={TRAIN_CELLS} | "
          f"epochs={EPOCHS} | lr={LR} (Adam)")
    print("=" * 78)

    rng = np.random.default_rng(SEED)
    enc, ranges = build_features()                 # (5, 234, 784) uint8
    C, dh, dw = enc.shape
    print(f"[FEAT] {C} ch @ {dh}x{dw} (1/{FSTEP} res), ranges="
          + str([(r["lo"], r["hi"]) for r in ranges]))

    an = np.load(PROC / "anomaly.npz", allow_pickle=True)
    valid, cat = an["valid"], an["category"]
    val_dl = any_pool(valid)                       # cell scored if ANY px valid
    base_dl = any_pool((cat == 1) & valid)         # "stable" cells for training
    cells = np.argwhere(base_dl)
    sel = rng.choice(len(cells), size=min(TRAIN_CELLS, len(cells)), replace=False)
    tr = cells[sel]
    print(f"[CELL] val_dl={int(val_dl.sum())}  baseline_cells={len(cells)}  "
          f"train={len(tr)}")

    def dequant(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(n,C,P,P) uint8 -> float32 physical values; 255 = missing flag."""
        P = raw.astype(np.float32)
        miss = P == 255
        for c in range(C):
            rg = ranges[c]
            P[:, c] = rg["lo"] + (P[:, c] / 254.0) * (rg["hi"] - rg["lo"])
        return P, miss

    half = PATCH // 2
    ys = np.clip(tr[:, 0][:, None] + np.arange(-half, half)[None, :], 0, dh - 1)
    xs = np.clip(tr[:, 1][:, None] + np.arange(-half, half)[None, :], 0, dw - 1)
    raw = enc[:, ys[:, :, None], xs[:, None, :]].transpose(1, 0, 2, 3)
    dq, miss = dequant(raw)                        # (n,C,P,P)
    mean, std = np.zeros(C), np.zeros(C)
    for c in range(C):
        v = dq[:, c][~miss[:, c]]
        mean[c], std[c] = v.mean(), v.std() + 1e-6
    mean, std = np.round(mean, 6), np.round(std, 6)
    print("[NORM] mean=" + str(mean.tolist()))
    print("[NORM] std =" + str(std.tolist()))
    Xtr = np.where(miss, 0.0,
                   (dq - mean[None, :, None, None]) / std[None, :, None, None]
                   ).astype(np.float32)

    # --- train -------------------------------------------------------------
    params = init_params(GRAPH, rng)
    n_params = int(sum(p["W"].size + p["b"].size for p in params))
    print("[MODEL] conv autoencoder | params=%s | graph=%s" % (
        f"{n_params:,}",
        " > ".join(f"{o[1]}->{o[2]}{'r' if o[3] else ''}" if o[0] == "conv"
                   else o[0] for o in GRAPH)))
    opt = Adam(params, LR)
    n = len(Xtr)
    for ep in range(EPOCHS):
        perm = rng.permutation(n)
        tot, nb = 0.0, 0
        for i in range(0, n, BATCH):
            xb = Xtr[perm[i:i + BATCH]]
            caches = [{} for _ in GRAPH]
            y = net_fwd(xb, params, GRAPH, caches)
            diff = y - xb
            loss = float((diff * diff).mean())
            grads = net_bwd((2.0 / diff.size) * diff, params, GRAPH, caches)
            opt.step(params, grads)
            tot += loss
            nb += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep + 1:2d}/{EPOCHS} | train MSE = {tot / nb:.5f}")

    MODELS.mkdir(exist_ok=True)
    np.savez_compressed(MODELS / "deep_cnn.npz",
                        **{f"w{i}": p["W"] for i, p in enumerate(params)},
                        **{f"b{i}": p["b"] for i, p in enumerate(params)})
    print(f"[SAVED] models/deep_cnn.npz ({n_params:,} params)")

    # --- score the full grid (per-cell forward, clamped patches) -----------
    print("\n[SCORE] forward pass over all cells...")
    cy, cx = np.nonzero(val_dl)
    mse = np.full(val_dl.shape, np.nan, np.float32)
    for i in range(0, len(cy), SCORE_BATCH):
        ys_b, xs_b = cy[i:i + SCORE_BATCH], cx[i:i + SCORE_BATCH]
        ys_p = np.clip(ys_b[:, None] + np.arange(-half, half)[None, :], 0, dh - 1)
        xs_p = np.clip(xs_b[:, None] + np.arange(-half, half)[None, :], 0, dw - 1)
        raw_b = enc[:, ys_p[:, :, None], xs_p[:, None, :]].transpose(1, 0, 2, 3)
        dq_b, miss_b = dequant(raw_b)
        xb = np.where(miss_b, 0.0,
                      (dq_b - mean[None, :, None, None]) / std[None, :, None, None]
                      ).astype(np.float32)
        y = net_fwd(xb, params, GRAPH, None)
        mse[ys_b, xs_b] = ((y - xb) ** 2).mean(axis=(1, 2, 3))
        if (i // SCORE_BATCH) % 20 == 0:
            print(f"  {i + len(ys_b):7d}/{len(cy)} cells")

    mselo, mshi = [round(float(v), 6)
                   for v in np.nanpercentile(mse[val_dl], [1, 99])]
    score = np.clip((mse - mselo) / (mshi - mselo + 1e-9), 0, 1).astype(np.float32)
    print(f"[MSE ] p1={mselo}  p99={mshi}  mean={float(np.nanmean(mse)):.4f}")
    print(f"[SCORE] mean={float(np.nanmean(score)):.4f} "
          f"p50={float(np.nanpercentile(score, 50)):.4f} "
          f"p99={float(np.nanpercentile(score, 99)):.4f}")

    # pixel-level expansion (same basis as IF / AE scores)
    full = np.repeat(np.repeat(score, FSTEP, 0), FSTEP, 1
                     )[:valid.shape[0], :valid.shape[1]]
    flat_dl = full[valid].astype(np.float32)

    # --- agreement with the baselines --------------------------------------
    if_score = an["score"]
    idx = rng.choice(len(if_score), size=min(300_000, len(if_score)), replace=False)
    rho_if, _ = stats.spearmanr(flat_dl[idx], if_score[idx])
    ae_all = np.load(PROC / "anomaly_ae.npz", allow_pickle=True)["score"][valid]
    rho_ae, _ = stats.spearmanr(flat_dl[idx], ae_all[idx])
    k = max(1, int(0.01 * len(if_score)))
    top_dl = set(np.argsort(flat_dl)[-k:].tolist())
    top_if = set(np.argsort(if_score)[-k:].tolist())
    jacc = len(top_dl & top_if) / len(top_dl | top_if)
    thr_dl = [round(float(v), 6) for v in np.percentile(flat_dl, [70, 90, 99])]
    cat_dl = np.digitize(flat_dl, thr_dl) + 1
    urg_dl, urg_if = cat_dl >= 4, cat[valid] >= 4
    uj = float((urg_dl & urg_if).sum()) / max(float((urg_dl | urg_if).sum()), 1)
    print("\n--- Deep CNN vs baselines (pixel level, 300k sample) ---")
    print(f"  Spearman rho vs IF   : {rho_if:.4f}")
    print(f"  Spearman rho vs AE   : {rho_ae:.4f}")
    print(f"  Top-1% Jaccard vs IF : {jacc:.4f}")
    print(f"  Urgent Jaccard vs IF : {uj:.4f}")

    # --- save ---------------------------------------------------------------
    np.savez_compressed(
        PROC / "anomaly_dl.npz",
        score=np.where(val_dl, score, np.nan).astype(np.float32),
        valid=val_dl,
        mse=np.where(val_dl, mse, np.nan).astype(np.float32),
        mse_lo=mselo, mse_hi=mshi, mean=mean, std=std, thr=thr_dl)

    def b64f32(a: np.ndarray) -> str:
        return base64.b64encode(
            np.ascontiguousarray(a, np.float32).tobytes()).decode("ascii")

    wjson = {
        "patch": PATCH,
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
        "mse_lo": mselo, "mse_hi": mshi,
        "ranges": ranges,
        "layers": [{"ic": op[1], "oc": op[2], "relu": bool(op[3]),
                    "k": 3, "w": b64f32(p["W"]), "b": b64f32(p["b"])}
                   for op, p in zip([o for o in GRAPH if o[0] == "conv"], params)],
        "params_n": n_params,
    }
    wpath = PROC / "deep_cnn_weights.json"
    wpath.write_text(json.dumps(wjson, separators=(",", ":")), encoding="utf-8")
    print(f"[SAVED] data/processed/deep_cnn_weights.json "
          f"({wpath.stat().st_size / 1024:.0f} KB)")

    with open(OUT / "dl_vs_baselines_metrics.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["spearman_dl_if", round(float(rho_if), 4)])
        w.writerow(["spearman_dl_ae", round(float(rho_ae), 4)])
        w.writerow(["top1pct_jaccard_dl_if", round(float(jacc), 4)])
        w.writerow(["urgent_jaccard_dl_if", round(uj, 4)])
        w.writerow(["params", n_params])
        w.writerow(["train_cells", int(len(tr))])
        w.writerow(["epochs", EPOCHS])
        w.writerow(["patch", PATCH])
    print("[SAVED] outputs/dl_vs_baselines_metrics.csv")

    print("\n" + "=" * 78)
    print("STEP 16 DONE - deep CNN trained, scored, exported for live replay")
    print("=" * 78)


if __name__ == "__main__":
    main()
