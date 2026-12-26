"""Final imputation: fill every missing hour of one station with BRITS or GRIN (one training run = one seed).
    python scripts/imputation/final_impute.py --method brits --station 0032 --seed 1 [--quick]
Training uses all of 2022-2023 except the Option B validation days (days ~22-24 of every month), which keep their role
of early stopping on the same validation gaps as in the tested runs. Settings are identical to the tested runs.
Every hour is then predicted from 336-h windows every 168 h; each hour takes the window in which it sits farthest from
the edges. Only hours that are missing (EPA missing code or removed by the +-3 SD screening) are filled later.
-> results/final/raw/<method>_<station>_s<seed>.csv  (t, pred for every hour, original units)
"""
import argparse
import os
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, hide, load, load_gaps, split_labels, station_frame  # noqa: E402
import models as M  # noqa: E402

OUT = os.path.join(RESULTS, "final", "raw")


def predict_all(impute, A, T=M.T_WIN, step=168):
    """Prediction (standardised, target channel) for every hour of A."""
    n = len(A)
    starts = sorted(set(list(range(0, n - T + 1, step)) + [n - T]))
    pred, best = np.full(n, np.nan), np.full(n, -1)
    P = impute(np.stack([A[w:w + T] for w in starts]).astype("float32"))
    for p, w in zip(P, starts):
        pos = np.arange(T)
        dist = np.minimum(pos, T - 1 - pos)                     # distance to the nearer window edge
        better = dist > best[w:w + T]
        pred[w:w + T][better] = p[better]
        best[w:w + T][better] = dist[better]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["brits", "grin"])
    ap.add_argument("--station", required=True, choices=["0032", "0059", "1069"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)
    tag = f"{a.method}_{a.station}_s{a.seed}" + ("_quick" if a.quick else "")
    log(f"final run {tag}")

    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load()
    X, _ = station_frame(d, a.station)
    lab, _ = split_labels(X.index)["B"]
    tr = lab != "valid"                                          # all hours except the Option B validation days
    mu, sd = X[tr].mean(), X[tr].std()
    A = ((X - mu) / sd).to_numpy("float32")
    gaps = load_gaps("B", a.station)
    vg = gaps[gaps.set == "valid"]
    vruns = list(zip(vg.start, vg.length_h))
    Av = A.copy(); Av[:, 0] = hide(A[:, 0], vruns)
    val_W, vstarts = M.run_windows(Av, vruns)
    val_true, _ = M.run_windows(A, vruns)
    log(f"{int(tr.sum()):,} training hours ({tr.mean():.0%}), {len(vruns)} validation gaps, "
        f"{int(np.isnan(X.pm).sum()):,} hours to fill, device {device}")

    if a.method == "brits":
        starts = M.train_window_starts(tr)
        W_train = np.stack([A[s:s + M.T_WIN] for s in starts[::48 if a.quick else 12]]).astype("float32")
        if a.quick:
            W_train = W_train[:64]
        log(f"training brits on {len(W_train)} windows")
        model = M.build_pypots("brits", A.shape[1], a.quick, device)
        model.fit(train_set={"X": W_train}, val_set={"X": val_W, "X_ori": val_true})
        impute = lambda W: np.concatenate([M.pypots_impute(model, W[i:i + 64]) for i in range(0, len(W), 64)])
    else:
        vhide = np.zeros(val_W.shape[:2], bool)
        for i, ((s, l), w) in enumerate(zip(vruns, vstarts)):
            vhide[i, s - w:s - w + l] = True
        vhide &= ~np.isnan(val_true[..., 0])
        xy = d.groupby("site_number")[["latitude", "longitude"]].first()
        nodes = [a.station] + [c[3:] for c in X.columns[1:3]]
        adj, _ = M.station_adjacency([tuple(xy.loc[n]) for n in nodes])
        model, best = M.train_torch("grin", A, tr, val_W, val_true, vhide, a.seed, a.quick, device, None, adj, log=log)
        log(f"best validation MSE {best:.4f} after {M.LAST_EPOCHS[0]} epochs")
        impute = lambda W: M.torch_impute("grin", model, W, device)

    pred = predict_all(impute, A) * sd.iloc[0] + mu.iloc[0]
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame({"t": X.index, "pred": pred}).to_csv(os.path.join(OUT, f"{tag}.csv"), index=False)
    miss = np.isnan(X.pm.to_numpy())
    log(f"done: {np.isnan(pred).sum()} hours without a prediction; fills of missing hours: mean {np.nanmean(pred[miss]):.2f}, "
        f"min {np.nanmin(pred[miss]):.2f}, max {np.nanmax(pred[miss]):.2f}; observed mean {np.nanmean(X.pm):.2f}")


if __name__ == "__main__":
    main()
