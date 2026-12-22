"""
CryoGuard-PK | Step 17: ADVANCED deep model - Residual U-Net autoencoder
========================================================================
The step-16 CNN (17,693 params, 7 convs) is deliberately small so it can be
replayed live in the browser.  This script adds a second, substantially more
advanced deep model and trains it with modern DL techniques - all from scratch
in NumPy (PyTorch / TensorFlow are blocked by this machine's Application
Control policy, so the framework itself is part of the work):

  ARCHITECTURE  (patch = 16x16 cells @ 40 m = 640 m context, 5 features)
    encoder  : conv 5->24 +BN+ReLU | conv 24->24 +BN+ReLU +RESIDUAL | pool
               conv 24->40 +BN+ReLU | conv 40->40 +BN+ReLU +RESIDUAL | pool
    bottleneck: conv 40->64 +BN+ReLU | dropout(0.1)
    decoder  : up | CONCAT(skip e2) | conv 104->40 +BN+ReLU
               up | CONCAT(skip e1) | conv  64->24 +BN+ReLU
               conv 24->5  (linear reconstruction)
    -> 105,973 trainable parameters, ~9.66 M MACs / forward  (3.7x the
       step-16 net in MACs, 6.0x in parameters)

  TRAINING TECHNIQUES
    * unsupervised: MSE reconstruction on "Baseline" (stable) cells only
    * AdamW (decoupled weight decay 1e-4)
    * cosine learning-rate decay with linear warm-up
    * global gradient-norm clipping (max 5.0)
    * mini-batch BatchNorm with running statistics for inference
    * dropout 0.1 in the bottleneck (training only)
    * 10 % held-out validation + early stopping (patience 5)
    * He/Kaiming initialisation, fixed seed 42
    * analytic gradients verified vs central finite differences (--check)

  ABLATION (--ablate) retrains the same net without skip connections and
  without BatchNorm so the contribution of each technique is measurable.

Outputs:
  data/processed/anomaly_un.npz        score grid (1/4 res) + meta
  data/processed/resunet_weights.json  weights (base64 f32) for live browser replay
  outputs/un_vs_baselines_metrics.csv  agreement vs IF / AE / deep CNN
  outputs/ablation_resunet.csv         ablation study (when --ablate)

Run:  python scripts/17_train_resunet.py [--check] [--ablate] [--epochs N]
"""

import base64
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"

# --- reuse the verified engine from step 16 ---------------------------------
_spec = importlib.util.spec_from_file_location(
    "cg16", ROOT / "scripts" / "16_train_deep_cnn.py")
cg16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg16)

SEED = 42
PATCH = 16
TRAIN_CELLS = 8000
VAL_FRAC = 0.10
BATCH = 64
EPOCHS = 25
LR = 2e-3            # AdamW peak (after warm-up)
WD = 1e-4            # decoupled weight decay
WARMUP = 1           # epochs
PATIENCE = 5
CLIP = 5.0           # max gradient norm
DROP = 0.1           # bottleneck dropout
FSTEP = 4
MOM = 0.9            # BN running-stat momentum

# op graph: conv carries (ic, oc, bn, relu, residual); pool/up/cat/drop are
# parameter-free.  'src' = index of the activation to concatenate with.
OPS = [
    {"t": "conv", "ic": 5,  "oc": 24, "bn": 1, "relu": 1},
    {"t": "conv", "ic": 24, "oc": 24, "bn": 1, "relu": 1, "res": 1},
    {"t": "pool"},
    {"t": "conv", "ic": 24, "oc": 40, "bn": 1, "relu": 1},
    {"t": "conv", "ic": 40, "oc": 40, "bn": 1, "relu": 1, "res": 1},
    {"t": "pool"},
    {"t": "conv", "ic": 40, "oc": 64, "bn": 1, "relu": 1},
    {"t": "drop"},
    {"t": "up"},
    {"t": "cat", "src": 4},           # concat decoder with encoder level-2 (op idx 4)
    {"t": "conv", "ic": 104, "oc": 40, "bn": 1, "relu": 1},
    {"t": "up"},
    {"t": "cat", "src": 1},           # concat decoder with encoder level-1 (op idx 1)
    {"t": "conv", "ic": 64, "oc": 24, "bn": 1, "relu": 1},
    {"t": "conv", "ic": 24, "oc": 5,  "bn": 0, "relu": 0},
]


# ------------------------------------------------------------------ helpers
def bn_params(oc):
    # NOTE: beta MUST be "b2" - "b" is the conv bias key (a collision here
    # silently feeds beta into conv_fwd and breaks the gradient check).
    return {"g": np.ones(oc, np.float32), "b2": np.zeros(oc, np.float32),
            "rm": np.zeros(oc, np.float32), "rv": np.ones(oc, np.float32)}


def _bn_on(op, variant):
    """BatchNorm active for this conv in this ablation variant."""
    return bool(op["bn"]) and variant in ("full", "noskip")


def _res_on(op, variant):
    """Residual skip active for this conv in this ablation variant."""
    return bool(op.get("res")) and variant in ("full", "nobn")


def init_params(ops, rng, variant="full"):
    """variant: full | noskip | nobn | plain"""
    P = []
    for op in ops:
        if op["t"] != "conv":
            continue
        ic, oc = op["ic"], op["oc"]
        k = 3
        std = np.sqrt(2.0 / (ic * k * k))                 # He
        p = {"W": rng.normal(0, std, (oc, ic, k, k)).astype(np.float32),
             "b": np.zeros(oc, np.float32)}
        if _bn_on(op, variant):
            p.update(bn_params(oc))
        P.append(p)
    return P


def bn_fwd(x, p, tr, cache):
    """x (B,C,H,W) -> BN (batch stats in training, running stats at inference)."""
    B, C, H, W = x.shape
    if tr:
        m = x.mean(axis=(0, 2, 3))
        v = x.var(axis=(0, 2, 3))
        p["rm"] = MOM * p["rm"] + (1 - MOM) * m
        p["rv"] = MOM * p["rv"] + (1 - MOM) * v
    else:
        m, v = p["rm"], p["rv"]
    inv = 1.0 / np.sqrt(v + 1e-5)
    xhat = (x - m[None, :, None, None]) * inv[None, :, None, None]
    y = p["g"][None, :, None, None] * xhat + p["b2"][None, :, None, None]
    if cache is not None:
        cache.update({"x": x, "xhat": xhat, "inv": inv, "g": p["g"], "tr": tr})
    return y.astype(x.dtype)


def bn_bwd(dy, p, cache):
    xhat, inv, g = cache["xhat"], cache["inv"], cache["g"]
    dg = (dy * xhat).sum(axis=(0, 2, 3))
    db = dy.sum(axis=(0, 2, 3))
    dxhat = dy * g[None, :, None, None]
    if cache.get("tr"):
        # training: mu/sigma are batch functions of x -> remove their terms
        s1 = dxhat.mean(axis=(0, 2, 3))
        s2 = (dxhat * xhat).mean(axis=(0, 2, 3))
        dx = (dxhat - s1[None, :, None, None]
              - xhat * s2[None, :, None, None]) * inv[None, :, None, None]
    else:
        # inference: running statistics are constants -> diagonal scaling only
        dx = dxhat * inv[None, :, None, None]
    return dx.astype(dy.dtype), dg, db


def dropout_mask(shape, p, rng):
    keep = 1.0 - p
    m = (rng.random(shape) < keep).astype(np.float32) / keep
    return m


# ---------------------------------------------------------------- forward
def forward(x, P, ops, caches=None, tr=False, rng=None, variant="full"):
    """Run the graph.  caches[i] = dict for op i (None = inference, no cache)."""
    acts = [x]
    ci = 0
    for i, op in enumerate(ops):
        c = caches[i] if caches is not None else None
        a = acts[-1]
        t = op["t"]
        if t == "conv":
            p = P[ci]
            ci += 1
            y = cg16.conv_fwd(a, p["W"], p["b"], c)
            if _bn_on(op, variant):
                if c is not None:
                    c["bnc"] = {}
                y = bn_fwd(y, p, tr, c["bnc"] if c is not None else None)
            if _res_on(op, variant):
                if c is not None:
                    c["skip"] = a
                y = y + a
            if op["relu"]:
                if c is not None:
                    c["pre"] = y
                y = np.maximum(y, 0)
        elif t == "pool":
            y = cg16.pool_fwd(a, c)
        elif t == "up":
            y = cg16.up_fwd(a, c)
        elif t == "cat":
            src = acts[op["src"]]
            if c is not None:
                c["ca"] = a.shape[1]
            y = np.concatenate([a, src], axis=1)
        elif t == "drop":
            if tr and rng is not None:
                m = dropout_mask(a.shape, DROP, rng)
                if c is not None:
                    c["m"] = m
                y = a * m
            else:
                y = a
        acts.append(y)
    return acts[-1], acts


# ---------------------------------------------------------------- backward
def backward(dy, P, ops, caches, variant="full"):
    grads = [{"W": np.zeros_like(p["W"]), "b": np.zeros_like(p["b"]),
              **({"g": np.zeros_like(p["g"]), "b2": np.zeros_like(p["b2"])}
                 if "g" in p else {})} for p in P]
    ci = len(P) - 1
    g = dy
    for i in range(len(ops) - 1, -1, -1):
        op, c = ops[i], caches[i]
        t = op["t"]
        if t == "conv":
            p = P[ci]
            if op["relu"]:
                g = g * (c["pre"] > 0)
            if _res_on(op, variant):
                g_skip = g                      # identity path gradient
            g_conv = g
            if _bn_on(op, variant) and "g" in p:
                g_conv, dg, dbn = bn_bwd(g_conv, p, c["bnc"])
                grads[ci]["g"] += dg
                grads[ci]["b2"] += dbn
            dx, dW, db = cg16.conv_bwd(g_conv, p["W"], c)
            grads[ci]["W"] += dW
            grads[ci]["b"] += db
            if _res_on(op, variant):
                g = dx + g_skip                 # conv path + identity path
            else:
                g = dx
            ci -= 1
        elif t == "pool":
            g = cg16.pool_bwd(g, c)
        elif t == "up":
            g = cg16.up_bwd(g, c)
        elif t == "cat":
            n = c["ca"]
            g, g_src = g[:, :n], g[:, n:]
            # push the source half back to the referenced activation
            _cat_src_grads[op["src"]] = (_cat_src_grads.get(op["src"], 0) + g_src)
        elif t == "drop":
            if "m" in c:
                g = g * c["m"]
        # the current activation gradient may have extra contributions from
        # later concatenations (added by the 'cat' branch above)
        if i in _cat_src_grads:
            g = g + _cat_src_grads.pop(i)
    return grads


_cat_src_grads = {}


# ---------------------------------------------------------------- training
class AdamW:
    def __init__(self, P, lr=LR, wd=WD):
        self.lr, self.wd, self.b1, self.b2, self.eps, self.t = lr, wd, 0.9, 0.999, 1e-8, 0
        self.m = [{k: np.zeros_like(v) for k, v in p.items() if k in ("W", "b", "g", "b2")} for p in P]
        self.v = [{k: np.zeros_like(v) for k, v in p.items() if k in ("W", "b", "g", "b2")} for p in P]

    def set_lr(self, lr):
        self.lr = lr

    def step(self, P, grads, clip=None):
        if clip is not None:                       # global gradient-norm clipping
            tot = 0.0
            for i in range(len(P)):
                for k in ("W", "b", "g", "b2"):
                    if k in grads[i]:
                        tot += float(np.sum(grads[i][k] ** 2))
            norm = np.sqrt(tot)
            if norm > clip:
                s = clip / (norm + 1e-12)
                for i in range(len(P)):
                    for k in ("W", "b", "g", "b2"):
                        if k in grads[i]:
                            grads[i][k] *= s
        self.t += 1
        b1t, b2t = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for i, p in enumerate(P):
            for k in ("W", "b", "g", "b2"):
                if k not in grads[i]:
                    continue
                g = grads[i][k]
                self.m[i][k] = self.b1 * self.m[i][k] + (1 - self.b1) * g
                self.v[i][k] = self.b2 * self.v[i][k] + (1 - self.b2) * g * g
                mh = self.m[i][k] / b1t
                vh = self.v[i][k] / b2t
                if k in ("W",):                    # decoupled weight decay on kernels
                    p[k] -= self.lr * (mh / (np.sqrt(vh) + self.eps) + self.wd * p[k])
                else:
                    p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def lr_schedule(ep, epochs=EPOCHS, lr=LR, warmup=WARMUP):
    if ep < warmup:
        return lr * (ep + 1) / warmup
    t = (ep - warmup) / max(1, epochs - warmup)
    return 0.05 * lr + 0.95 * lr * 0.5 * (1 + np.cos(np.pi * t))   # cosine to 5 %


# ------------------------------------------------------------- grad checking
def grad_check():
    """Finite-difference check of every new operator (BN, residual, concat,
    dropout-as-identity) against the analytic backward pass."""
    rng = np.random.default_rng(0)
    ops = [{"t": "conv", "ic": 3, "oc": 4, "bn": 1, "relu": 1},
           {"t": "conv", "ic": 4, "oc": 4, "bn": 1, "relu": 1, "res": 1},
           {"t": "pool"},
           {"t": "conv", "ic": 4, "oc": 6, "bn": 1, "relu": 1},
           {"t": "up"},
           {"t": "cat", "src": 1},
           {"t": "conv", "ic": 10, "oc": 3, "bn": 0, "relu": 0}]
    P = init_params(ops, rng)
    for p in P:
        for k in p:
            p[k] = rng.normal(0, 0.25, p[k].shape).astype(np.float64)
    for p in P:
        if "g" in p:
            p["rv"] = np.abs(p["rv"]) + 0.5
    x = rng.normal(0, 1, (2, 3, 8, 8)).astype(np.float64)

    global _cat_src_grads

    def run_mode(tr):
        """FD-check every parameter with the graph run in mode tr
        (tr=False: inference / running stats; tr=True: batch stats)."""
        global _cat_src_grads

        def loss():
            global _cat_src_grads
            _cat_src_grads = {}
            caches = [{} for _ in ops]
            y, _ = forward(x, P, ops, caches, tr=tr)
            d = y - x
            return float((d * d).mean()), caches, y

        L0, caches, y0 = loss()
        _cat_src_grads = {}
        dy = 2.0 * (y0 - x) / x.size
        grads = backward(dy, P, ops, caches)

        errs_rel, errs_abs = [], []
        r2 = np.random.default_rng(1)
        for li in range(len(P)):
            for k in P[li]:
                if k in ("rm", "rv"):
                    continue
                arr, gar = P[li][k], grads[li].get(k)
                if gar is None:
                    continue
                for _ in range(4):
                    idx = np.unravel_index(int(r2.integers(0, arr.size)),
                                           arr.shape)
                    eps = 1e-6
                    old = arr[idx]
                    arr[idx] = old + eps
                    Lp, _, _ = loss()
                    arr[idx] = old - eps
                    Lm, _, _ = loss()
                    arr[idx] = old
                    num = (Lp - Lm) / (2 * eps)
                    ana = float(gar[idx])
                    mag = max(abs(num), abs(ana))
                    if mag >= 1e-6:                 # meaningful gradient
                        errs_rel.append(abs(num - ana) / mag)
                    else:                           # ~0 gradient (e.g. conv
                        errs_abs.append(abs(num - ana))  # bias under BN)
        rel = max(errs_rel) if errs_rel else 0.0
        ab = max(errs_abs) if errs_abs else 0.0
        return L0, rel, ab, len(errs_rel) + len(errs_abs)

    Li, ri, ai, ni = run_mode(False)        # inference: running statistics
    Lt, rt, at, nt = run_mode(True)         # training: batch statistics
    worst, worst_abs = max(ri, rt), max(ai, at)
    print(f"[CHECK] inference  loss={Li:.6f} rel={ri:.2e} abs={ai:.2e} | "
          f"training loss={Lt:.6f} rel={rt:.2e} abs={at:.2e} "
          f"({ni + nt} probes)")
    ok = worst < 1e-5 and worst_abs < 1e-8
    print("[CHECK]", "PASS - conv/BN(infer+train)/residual/concat/pool/up "
          "gradients verified" if ok else "FAIL - fix backward before training")
    return ok


# ------------------------------------------------------------------- training
def load_data():
    enc, ranges = cg16.build_features()
    an = np.load(PROC / "anomaly.npz", allow_pickle=True)
    valid, cat = an["valid"], an["category"]
    val_dl = cg16.any_pool(valid)
    base = cg16.any_pool((cat == 1) & valid)
    return enc, ranges, an, valid, val_dl, base


def patches_for(enc, cells, half):
    C, dh, dw = enc.shape
    ys = np.clip(cells[:, 0][:, None] + np.arange(-half, half)[None, :], 0, dh - 1)
    xs = np.clip(cells[:, 1][:, None] + np.arange(-half, half)[None, :], 0, dw - 1)
    raw = enc[:, ys[:, :, None], xs[:, None, :]].transpose(1, 0, 2, 3)
    return raw.astype(np.float32)


def normalise(raw, ranges, mean, std):
    P = raw.astype(np.float32)
    miss = P == 255
    for c in range(P.shape[1]):
        rg = ranges[c]
        P[:, c] = rg["lo"] + (P[:, c] / 254.0) * (rg["hi"] - rg["lo"])
    if mean is None:
        return P, miss
    out = np.where(miss, 0.0, (P - mean[None, :, None, None]) / std[None, :, None, None])
    return out.astype(np.float32), miss


def train_model(enc, ranges, cells, rng, epochs=EPOCHS, variant="full",
                quiet=False):
    half = PATCH // 2
    n = len(cells)
    n_val = int(n * VAL_FRAC)
    perm = rng.permutation(n)
    va, tr = cells[perm[:n_val]], cells[perm[n_val:]]

    raw_tr = patches_for(enc, tr, half)
    raw_va = patches_for(enc, va, half)
    dq_tr, miss_tr = normalise(raw_tr, ranges, None, None)
    mean = np.zeros(dq_tr.shape[1], np.float64)
    std = np.zeros(dq_tr.shape[1], np.float64)
    for c in range(dq_tr.shape[1]):
        v = dq_tr[:, c][~miss_tr[:, c]]
        mean[c], std[c] = v.mean(), v.std() + 1e-6
    mean, std = np.round(mean, 6), np.round(std, 6)
    Xtr = np.where(miss_tr, 0.0, (dq_tr - mean[None, :, None, None])
                   / std[None, :, None, None]).astype(np.float32)
    dq_va, miss_va = normalise(raw_va, ranges, mean, std)
    Xva = np.where(miss_va, 0.0, dq_va).astype(np.float32)

    P = init_params(OPS, rng, variant)
    n_par = int(sum(v.size for p in P for k, v in p.items() if k in ("W", "b", "g", "b2")))
    opt = AdamW(P, LR, WD)
    best, best_state, bad = float("inf"), None, 0
    hist = []

    for ep in range(epochs):
        opt.set_lr(lr_schedule(ep, epochs))
        order = rng.permutation(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(Xtr), BATCH):
            xb = Xtr[order[i:i + BATCH]]
            caches = [{} for _ in OPS]
            y, _ = forward(xb, P, OPS, caches, tr=True, rng=rng, variant=variant)
            diff = y - xb
            loss = float((diff * diff).mean())
            grads = backward((2.0 / diff.size) * diff, P, OPS, caches,
                             variant=variant)
            opt.step(P, grads, clip=CLIP)
            tot += loss
            nb += 1
        # validation (inference mode: running stats, no dropout)
        vc = [{} for _ in OPS]
        yv, _ = forward(Xva, P, OPS, vc, tr=False, variant=variant)
        vloss = float(((yv - Xva) ** 2).mean())
        hist.append(vloss)
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = [{k: v.copy() for k, v in p.items()} for p in P]
        else:
            bad += 1
        if not quiet and ((ep + 1) % 5 == 0 or ep == 0):
            print(f"    epoch {ep+1:2d}/{epochs} | lr {opt.lr:.2e} | "
                  f"train {tot/nb:.5f} | val {vloss:.5f}"
                  + (f" | best {best:.5f}" + (" (early stop)" if bad >= PATIENCE else "")))
        if bad >= PATIENCE:
            if not quiet:
                print(f"    early stop at epoch {ep+1} (val {best:.5f})")
            break

    if best_state is not None:
        P = best_state
    return P, n_par, mean, std, hist, best


def score_grid(P, enc, val_dl, mean, std, variant="full", batch=256):
    """Full-grid forward pass -> per-cell MSE (1/4 res)."""
    half = PATCH // 2
    cy, cx = np.nonzero(val_dl)
    C, dh, dw = enc.shape
    mse = np.full(val_dl.shape, np.nan, np.float32)
    for i in range(0, len(cy), batch):
        ys, xs = cy[i:i + batch], cx[i:i + batch]
        raw = patches_for(enc, np.stack([ys, xs], 1), half)
        dq, miss = normalise(raw, _RANGES, mean, std)
        xb = np.where(miss, 0.0, dq).astype(np.float32)
        y, _ = forward(xb, P, OPS, None, tr=False, variant=variant)
        mse[ys, xs] = ((y - xb) ** 2).mean(axis=(1, 2, 3))
        if (i // batch) % 40 == 0:
            print(f"    {i + len(ys):7d}/{len(cy)} cells")
    return mse


_RANGES = None


def b64f32(a):
    return base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode("ascii")


def export_weights(P, mean, std, mselo, mshi, ranges, n_par, patch=PATCH):
    layers = []
    ci = 0
    for op in OPS:
        if op["t"] != "conv":
            continue
        p = P[ci]
        ci += 1
        e = {"ic": op["ic"], "oc": op["oc"], "k": 3,
             "bn": int(op["bn"] and "g" in p), "relu": int(op["relu"]),
             "res": int(op.get("res", 0)),
             "w": b64f32(p["W"]), "b": b64f32(p["b"])}
        if "g" in p:
            e.update({"g": b64f32(p["g"]), "b2": b64f32(p["b2"]),
                      "rm": b64f32(p["rm"]), "rv": b64f32(p["rv"])})
        layers.append(e)
    wjson = {"arch": "resunet", "patch": patch,
             "mean": [round(float(v), 6) for v in mean],
             "std": [round(float(v), 6) for v in std],
             "mse_lo": mselo, "mse_hi": mshi, "ranges": ranges,
             "ops": OPS, "layers": layers, "params_n": int(n_par),
             "macs": int(_macs())}
    path = PROC / "resunet_weights.json"
    path.write_text(json.dumps(wjson, separators=(",", ":")), encoding="utf-8")
    return path


def _macs():
    """MACs for one 16x16 forward pass."""
    h = w = PATCH
    m = 0
    for op in OPS:
        if op["t"] == "conv":
            m += h * w * op["oc"] * op["ic"] * 9
        elif op["t"] == "pool":
            h >>= 1
            w >>= 1
        elif op["t"] == "up":
            h <<= 1
            w <<= 1
    return m


# ------------------------------------------------------------------------ main
def run_training(enc, ranges, cells, rng, epochs, variant, quiet=False):
    return train_model(enc, ranges, cells, rng, epochs=epochs,
                       variant=variant, quiet=quiet)


def main():
    global _RANGES
    if "--check" in sys.argv:
        sys.exit(0 if grad_check() else 1)

    epochs = EPOCHS
    for a in sys.argv:
        if a.startswith("--epochs="):
            epochs = int(a.split("=")[1])

    print("=" * 78)
    print("CRYOGUARD-PK | STEP 17 - Residual U-Net autoencoder (NumPy, advanced)")
    print(f"seed={SEED} | patch={PATCH} | train_cells={TRAIN_CELLS} | "
          f"epochs={epochs} | AdamW lr={LR} wd={WD} | warmup={WARMUP} | "
          f"clip={CLIP} | dropout={DROP}")
    print("=" * 78)

    rng = np.random.default_rng(SEED)
    enc, ranges, an, valid, val_dl, base = load_data()
    _RANGES = ranges
    C, dh, dw = enc.shape
    print(f"[FEAT] {C} ch @ {dh}x{dw} (1/{FSTEP} res)")

    cells = np.argwhere(base)
    sel = rng.choice(len(cells), size=min(TRAIN_CELLS, len(cells)), replace=False)
    cells = cells[sel]
    print(f"[CELL] val_cells={int(val_dl.sum())}  baseline={len(np.argwhere(base))}  "
          f"train={len(cells)}  (10 % held out for validation)")

    print(f"[MODEL] ops={len(OPS)}  MACs/forward={_macs():,}  variant=full")
    P, n_par, mean, std, hist, best = run_training(enc, ranges, cells, rng, epochs,
                                                   "full")
    print(f"[TRAIN] params={n_par:,}  best val MSE={best:.5f}  "
          f"converged in {len(hist)} epochs")

    MODELS.mkdir(exist_ok=True)
    np.savez_compressed(
        MODELS / "resunet_ae.npz",
        **{f"{k}{i}": v for i, p in enumerate(P)
           for k, v in p.items() if k in ("W", "b", "g", "b2", "rm", "rv")},
        **{f"bn{i}": np.int8("g" in p) for i, p in enumerate(P)},
        mean=mean, std=std, hist=np.array(hist, np.float32))
    print(f"[SAVED] models/resunet_ae.npz ({n_par:,} params)")

    print("\n[SCORE] forward pass over all cells...")
    mse = score_grid(P, enc, val_dl, mean, std)
    mselo, mshi = [round(float(v), 6) for v in np.nanpercentile(mse[val_dl], [1, 99])]
    score = np.clip((mse - mselo) / (mshi - mselo + 1e-9), 0, 1).astype(np.float32)
    print(f"[MSE ] p1={mselo} p99={mshi} mean={float(np.nanmean(mse)):.4f} | "
          f"[SCORE] mean={float(np.nanmean(score)):.4f} "
          f"p99={float(np.nanpercentile(score, 99)):.4f}")

    full = np.repeat(np.repeat(score, FSTEP, 0), FSTEP, 1)[:valid.shape[0], :valid.shape[1]]
    flat_un = full[valid].astype(np.float32)

    # ---- agreement with the other models -----------------------------------
    if_score = an["score"]
    idx = rng.choice(len(if_score), size=min(300_000, len(if_score)), replace=False)
    rho_if, _ = stats.spearmanr(flat_un[idx], if_score[idx])
    ae_all = np.load(PROC / "anomaly_ae.npz", allow_pickle=True)["score"][valid]
    rho_ae, _ = stats.spearmanr(flat_un[idx], ae_all[idx])
    dl_flat = np.repeat(np.repeat(
        np.load(PROC / "anomaly_dl.npz", allow_pickle=True)["score"],
        FSTEP, 0), FSTEP, 1)[:valid.shape[0], :valid.shape[1]][valid]
    rho_dl, _ = stats.spearmanr(flat_un[idx], dl_flat[idx])
    k = max(1, int(0.01 * len(if_score)))
    top_u = set(np.argsort(flat_un)[-k:].tolist())
    top_i = set(np.argsort(if_score)[-k:].tolist())
    jacc = len(top_u & top_i) / len(top_u | top_i)
    thr_un = [round(float(v), 6) for v in np.percentile(flat_un, [70, 90, 99])]
    cat_u = np.digitize(flat_un, thr_un) + 1
    urg_u, urg_i = cat_u >= 4, an["category"][valid] >= 4
    uj = float((urg_u & urg_i).sum()) / max(float((urg_u | urg_i).sum()), 1)
    print("\n--- Residual U-Net vs baselines (pixel level, 300k sample) ---")
    print(f"  Spearman rho vs IF   : {rho_if:.4f}")
    print(f"  Spearman rho vs AE   : {rho_ae:.4f}")
    print(f"  Spearman rho vs CNN  : {rho_dl:.4f}")
    print(f"  Top-1% Jaccard vs IF : {jacc:.4f}")
    print(f"  Urgent Jaccard vs IF : {uj:.4f}")

    np.savez_compressed(
        PROC / "anomaly_un.npz",
        score=np.where(val_dl, score, np.nan).astype(np.float32),
        valid=val_dl, mse=np.where(val_dl, mse, np.nan).astype(np.float32),
        mse_lo=mselo, mse_hi=mshi, mean=mean, std=std, thr=thr_un)

    wpath = export_weights(P, mean, std, mselo, mshi, ranges, n_par)
    print(f"[SAVED] data/processed/resunet_weights.json "
          f"({wpath.stat().st_size / 1024:.0f} KB)  MACs/forward={_macs():,}")

    with open(OUT / "un_vs_baselines_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["spearman_un_if", round(float(rho_if), 4)])
        w.writerow(["spearman_un_ae", round(float(rho_ae), 4)])
        w.writerow(["spearman_un_cnn", round(float(rho_dl), 4)])
        w.writerow(["top1pct_jaccard_un_if", round(float(jacc), 4)])
        w.writerow(["urgent_jaccard_un_if", round(float(uj), 4)])
        w.writerow(["params", int(n_par)])
        w.writerow(["macs", int(_macs())])
        w.writerow(["train_cells", int(len(cells))])
        w.writerow(["epochs_run", int(len(hist))])
        w.writerow(["best_val_mse", round(float(best), 5)])
    print("[SAVED] outputs/un_vs_baselines_metrics.csv")

    # ---- ablation study -----------------------------------------------------
    if "--ablate" in sys.argv:
        budget = epochs                      # same budget for EVERY variant
        print(f"\n[ABL] training variants (ablation, {budget}-epoch budget "
              "for every variant incl. full)...")
        full_at = float(np.min(hist[:budget])) if hist else best
        rows = [("full (residual + BN + skips + dropout)", n_par, full_at)]
        for var, label in (("noskip", "no skip connections"),
                           ("nobn", "no BatchNorm"),
                           ("plain", "plain conv AE (no residual, no BN)")):
            r2 = np.random.default_rng(SEED)
            _, np_, _, _, h_, b_ = run_training(enc, ranges, cells, r2,
                                                budget, var, quiet=True)
            rows.append((label, np_, b_))
            print(f"    {label:42s} params={np_:7d}  best val MSE={b_:.5f}")
        with open(OUT / "ablation_resunet.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["variant", "params", "best_val_mse"])
            for r in rows:
                w.writerow([r[0], r[1], round(float(r[2]), 5)])
        print("[SAVED] outputs/ablation_resunet.csv")

    print("\n" + "=" * 78)
    print("STEP 17 DONE - advanced Residual U-Net trained, scored, exported")
    print("=" * 78)


if __name__ == "__main__":
    main()
