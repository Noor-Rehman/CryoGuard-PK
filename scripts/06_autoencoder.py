"""
CryoGuard-PK | Step 6: CNN Autoencoder (Deep Learning) + Baseline Comparison
---------------------------------------------------------------------------
Proposal Sec 7.3/8.2:
  - "Compare with simple baselines so any deep-learning improvement
     is measurable."
  - "no labels ... anomaly detection" -> unsupervised DL approach

Idea:
  Autoencoder ko SIRF "Baseline" (stable) areas par train karte hain.
  Model normal reconstruction learn karta hai.
  Anomaly score = reconstruction error (MSE).
  Jo area reconstruction nahi kar pata = unusual evidence = review candidate.

Inputs : 2020 (7 bands) + 2022 (7 bands) + terrain (2) = 16 channels, 32x32 patches
Trained on: category == Baseline (from Step 5, IsolationForest)
Compared with: IsolationForest score (agreement = Spearman + top-k IoU)

Outputs:
  models/shisper_ae.pt
  data/processed/anomaly_ae.npz
  outputs/ae_vs_iforest_metrics.csv
  outputs/maps/ae_vs_iforest.png
"""

from pathlib import Path

import csv
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- Config ----------------
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
MAPS = ROOT / "outputs" / "maps"
MODELS.mkdir(exist_ok=True)
MAPS.mkdir(parents=True, exist_ok=True)

SEED = 42
PATCH = 32          # 32x32 (divisible by 4 - two pools)
STRIDE = 16         # inference grid (50% overlap)
TRAIN_PATCHES = 8000
BATCH = 64
EPOCHS = 15
LR = 1e-3
N_CHANNELS = 16     # 7 (2020) + 7 (2022) + 2 (terrain)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------- Data ----------------
def load_channels() -> tuple[np.ndarray, list[str]]:
    """16-channel stack: 2020 + 2022 + terrain."""
    out, names = [], []
    for year in ["2020", "2022"]:
        z = np.load(PROC / f"Shisper_{year}_Cube.npz", allow_pickle=True)
        bands = list(z["bands"])
        for n in ["S2_B4", "S2_B3", "S2_B2", "S2_NDWI", "S2_NDSI", "S1_VV", "S1_VH"]:
            out.append(z["data"][bands.index(n)])
            names.append(f"{year}_{n}")
    z = np.load(PROC / "Shisper_2020_Cube.npz", allow_pickle=True)
    bands = list(z["bands"])
    for n in ["DEM_Slope", "DEM_Elevation"]:
        out.append(z["data"][bands.index(n)])
        names.append(n)
    return np.stack(out).astype("float32"), names


def norm_stats(ch: np.ndarray, mask: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std from masked pixels (Baseline only)."""
    ys, xs = np.where(mask)
    sel = rng.choice(len(ys), size=min(200_000, len(ys)), replace=False)
    px = ch[:, ys[sel], xs[sel]]                     # (C, n)
    px = px[:, np.isfinite(px).all(axis=0)]          # NaN pixels hatao
    return px.mean(axis=1), px.std(axis=1) + 1e-6


# ---------------- Model ----------------
class AutoEncoder(nn.Module):
    """Lightweight conv AE: 16 -> 32 -> 64 -> bottleneck 8 -> back."""

    def __init__(self, c_in: int = N_CHANNELS):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(c_in, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                       # /2
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                       # /4
            nn.Conv2d(64, 8, 3, padding=1), nn.ReLU(),   # bottleneck
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(8, 64, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, c_in, 1),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def sample_patches(ch, mask, rng, n, mean, std):
    """Random patches centred on masked (Baseline) pixels."""
    ys, xs = np.where(mask)
    sel = rng.choice(len(ys), size=n, replace=True)
    py, px = ys[sel], xs[sel]
    half = PATCH // 2
    ok = (py >= half) & (py < ch.shape[1] - half) & (px >= half) & (px < ch.shape[2] - half)
    py, px = py[ok], px[ok]
    batch = np.empty((len(py), N_CHANNELS, PATCH, PATCH), dtype="float32")
    for i, (y, x) in enumerate(zip(py, px)):
        batch[i] = ch[:, y - half:y + half, x - half:x + half]
    batch = (batch - mean[None, :, None, None]) / std[None, :, None, None]
    batch = np.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)  # edge NaN -> mean(0)
    return torch.from_numpy(batch)


def score_grid(model, ch, mean, std, device):
    """Sliding-window inference -> per-pixel reconstruction MSE map."""
    h, w = ch.shape[1], ch.shape[2]
    acc = np.zeros((h, w), dtype="float32")
    cnt = np.zeros((h, w), dtype="float32")
    half = PATCH // 2

    ys = list(range(half, h - half, STRIDE))
    xs = list(range(half, w - half, STRIDE))
    if ys[-1] != h - half - 1:
        ys.append(h - half - 1)
    if xs[-1] != w - half - 1:
        xs.append(w - half - 1)

    model.eval()
    with torch.no_grad():
        for i in range(0, len(ys), 16):                     # batch rows
            jobs = [(y, x) for y in ys[i:i + 16] for x in xs]
            arr = np.empty((len(jobs), N_CHANNELS, PATCH, PATCH), dtype="float32")
            for j, (y, x) in enumerate(jobs):
                arr[j] = ch[:, y - half:y + half, x - half:x + half]
            arr = (arr - mean[None, :, None, None]) / std[None, :, None, None]
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            t = torch.from_numpy(arr).to(device)
            rec = model(t).cpu().numpy()
            mse = ((rec - arr) ** 2).mean(axis=1)           # (n, P, P)
            for j, (y, x) in enumerate(jobs):
                acc[y - half:y + half, x - half:x + half] += mse[j]
                cnt[y - half:y + half, x - half:x + half] += 1
    return acc / np.maximum(cnt, 1)


# ---------------- Main ----------------
def main() -> None:
    print("=" * 78)
    print("CRYOGUARD-PK | CNN AUTOENCODER (unsupervised DL) + baseline comparison")
    print(f"seed={SEED} | patch={PATCH} stride={STRIDE} | "
          f"train={TRAIN_PATCHES} epochs={EPOCHS}")
    print("=" * 78)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(SEED)

    ch, names = load_channels()
    an = np.load(PROC / "anomaly.npz")
    valid, cat = an["valid"], an["category"]
    baseline = (cat == 1) & valid                 # "normal" training areas
    print(f"\nChannels ({len(names)}): {names}")

    mean, std = norm_stats(ch, baseline, rng)
    model = AutoEncoder().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} | device: {device}")

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.MSELoss()

    print("\nTraining on Baseline (stable) pixels...")
    model.train()
    for ep in range(EPOCHS):
        tot, nb = 0.0, 0
        perm = rng.permutation(TRAIN_PATCHES)
        for i in range(0, len(perm), BATCH):
            # fresh random patches each batch (regenerates variation)
            xb = sample_patches(ch, baseline, rng, BATCH, mean, std).to(device)
            rec = model(xb)
            loss = lossf(rec, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep + 1:2d}/{EPOCHS} | train MSE = {tot / nb:.4f}")

    torch.save(model.state_dict(), MODELS / "shisper_ae.pt")
    print(f"\n[SAVED] models/shisper_ae.pt")

    # ---------------- Score ----------------
    print("\nScoring full AOI (sliding window)...")
    mse = score_grid(model, ch, mean, std, device)
    s = np.where(valid, mse, np.nan)
    lo, hi = np.nanpercentile(s, 1), np.nanpercentile(s, 99)
    score_ae = np.clip((mse - lo) / (hi - lo + 1e-9), 0, 1)
    score_ae[~valid] = 0

    # same documented quantile rule as Step 5
    t1, t2, t3 = np.nanpercentile(score_ae[valid], [70, 90, 99])
    cat_ae = np.zeros(valid.shape, dtype="uint8")
    cat_ae[valid] = np.digitize(score_ae[valid], [t1, t2, t3]) + 1

    for i, nm in enumerate(["Baseline", "Watch", "Elevated", "Urgent Review"], start=1):
        n = int((cat_ae == i).sum())
        print(f"  AE {nm:14s}: {n * 1e-4:8.2f} km2 ({100 * n / valid.sum():5.1f}%)")

    # ---------------- Comparison with IsolationForest ----------------
    if_score = np.load(PROC / "anomaly.npz")["score"]
    idx = rng.choice(int(valid.sum()), size=min(300_000, int(valid.sum())), replace=False)
    v = valid
    a_flat = score_ae[v][idx]
    b_flat = np.zeros(int(v.sum()), dtype="float32")
    # anomaly.npz score is stored flattened over valid pixels
    b_flat[:] = np.load(PROC / "anomaly.npz")["score"][:len(b_flat)]
    rho, pval = stats.spearmanr(a_flat, b_flat[idx])

    # top-1% overlap (Jaccard)
    k = max(1, int(0.01 * valid.sum()))
    top_a = set(np.argsort(score_ae[v])[-k:].tolist())
    top_b = set(np.argsort(b_flat)[-k:].tolist())
    jacc = len(top_a & top_b) / len(top_a | top_b)

    # urgent-category overlap
    urg_a = cat_ae >= 4
    urg_b = cat >= 4
    inter = (urg_a & urg_b).sum()
    union = (urg_a | urg_b).sum()

    print("\n--- AE vs IsolationForest agreement ---")
    print(f"  Spearman rho (score)      : {rho:.3f} (p={pval:.1e})")
    print(f"  Top-1% Jaccard            : {jacc:.3f}")
    print(f"  Urgent category Jaccard   : {inter / max(union, 1):.3f}")

    with open(ROOT / "outputs" / "ae_vs_iforest_metrics.csv", "w",
              newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["spearman_rho", round(float(rho), 4)])
        w.writerow(["spearman_p", float(f"{pval:.3e}")])
        w.writerow(["top1pct_jaccard", round(float(jacc), 4)])
        w.writerow(["urgent_jaccard", round(float(inter / max(union, 1)), 4)])
        w.writerow(["train_patches", TRAIN_PATCHES])
        w.writerow(["epochs", EPOCHS])
        w.writerow(["params", n_params])

    np.savez_compressed(PROC / "anomaly_ae.npz",
                        score=score_ae, category=cat_ae, mse=mse)

    # ---------------- Comparison map ----------------
    step = 3
    rgb = np.stack([ch[0], ch[1], ch[2]])       # 2020 B4,B3,B2
    disp = np.empty((*rgb.shape[1:], 3), dtype="float32")
    for i in range(3):
        b = rgb[i][np.isfinite(rgb[i])]
        l, h_ = np.percentile(b, (2, 98))
        disp[..., i] = np.clip((rgb[i] - l) / (h_ - l + 1e-6), 0, 1)

    fig, axes = plt.subplots(2, 1, figsize=(15, 9))
    for ax, (title, cats) in zip(axes, [
        ("IsolationForest (Step 5 baseline)", cat),
        ("CNN Autoencoder (deep model)", cat_ae),
    ]):
        ax.imshow(disp[::step, ::step])
        ov = np.zeros((*cats.shape, 4), dtype="float32")
        for i, col in enumerate(["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"], start=1):
            c = matplotlib.colors.to_rgb(col)
            m = cats == i
            ov[m] = [c[0], c[1], c[2], 0.9 if i >= 3 else 0.5]
        ax.imshow(ov[::step, ::step])
        ax.set_title(f"{title} | Spearman={rho:.3f} | top1% Jaccard={jacc:.3f}",
                     fontsize=11)
        ax.axis("off")
    fig.suptitle("CryoGuard-PK: deep model vs lightweight baseline "
                 "(agreement + disagreement = model uncertainty)", fontsize=12)
    fig.tight_layout()
    png = MAPS / "ae_vs_iforest.png"
    fig.savefig(png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[SAVED] {png}")

    print("\n" + "=" * 78)
    print("DL STEP DONE - proposal Sec 8.2: deep vs baseline comparison measured")
    print("=" * 78)


if __name__ == "__main__":
    main()
