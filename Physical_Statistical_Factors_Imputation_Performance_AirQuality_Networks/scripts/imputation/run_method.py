"""Step 2: run one imputation method for one split option, one station and one seed.
    python scripts/imputation/run_method.py --method saits --split B --station 0032 --seed 1 [--quick]
methods: linear, kalman, regression, brits, saits, timexer, exformer, grin
  (regression, timexer, exformer and grin: full inputs and PM2.5 target only)
-> results/metrics/<method>_<split>_<station>_s<seed>.csv      (one row per scenario: L001 ... L144, SD3)
   results/predictions/<method>_<split>_<station>_s<seed>.csv  (hour-level truth and prediction)
--no-neighbours (deep methods): single-station test without the neighbours' PM2.5 -> results/single_station/...
--target ws10|t2m_c|rh_pct: fill a weather variable instead of PM2.5 (same gaps and metrics, no SD3) -> results/met/<target>/...
  The variables it is computed from (or computes) are removed, so the fill cannot be copied from them.
--features own|nb|met|cal|nb_met|nb_cal|met_cal (deep methods): feature-set test, the target's own PM2.5 plus the named
  groups only (nb = neighbours' PM2.5, met = weather incl. BLH and rain, cal = hour/day-of-year/weekend)
  -> results/features/<set>/...  (all = the main runs, met_cal = --no-neighbours)
--window 24 (brits, saits): window-length test, 24-h windows instead of 336 h, scored on the 1-12 h test gaps only
  (longer gaps do not fit in the window); validation gaps <= 12 h -> results/window24/...
--mask block (timexer, exformer, grin): training also hides one target-station gap (1-144 h) per window, like the test
  gaps; everything else unchanged -> results/blockmask/...
--raw: sensitivity test without the +-3 SD screening: PM2.5 of all stations = the raw EPA values (pm25_original), so the
  727 screened hours are observed and used in training; same gaps and settings. SD3 still hides those hours in the test
  split and scores them against their raw values -> results/raw/...
"""
import argparse
import os
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, WEATHER, hide, load, load_gaps, metrics, scenarios, split_labels, station_frame  # noqa: E402
import models as M  # noqa: E402

DEEP = ("brits", "saits", "timexer", "exformer", "grin")
FULL_ONLY = ("regression", "timexer", "exformer", "grin")   # built for the 3 PM2.5 channels + 14 drivers
# weather targets: inputs removed because the target is an exact function of them (or they of it).
# The neighbours' weather is never an input (0032 and 1069 share one ERA5 grid cell).
RELATED = {"ws10": ["u10", "v10"], "t2m_c": ["d2m_c", "rh_pct"], "rh_pct": ["t2m_c", "d2m_c"]}
# feature groups for --features (the target's own PM2.5 is always kept)
GROUPS = {"nb": lambda c: c.startswith("pm_"),
          "met": lambda c: c in WEATHER or c in ("log_blh", "log_rain"),
          "cal": lambda c: c.startswith(("hour_", "doy_")) or c == "weekend"}
FEATURE_SETS = ["own", "nb", "met", "cal", "nb_met", "nb_cal", "met_cal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["linear", "kalman", "regression", *DEEP])
    ap.add_argument("--split", required=True, choices=["A", "B"])
    ap.add_argument("--station", required=True, choices=["0032", "0059", "1069"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny settings to test that everything runs")
    ap.add_argument("--no-neighbours", action="store_true",
                    help="single-station test: drop the two neighbouring stations' PM2.5 (results/single_station/)")
    ap.add_argument("--target", default="pm", choices=["pm", *RELATED],
                    help="variable to fill: pm (default) or a weather variable (results/met/<target>/)")
    ap.add_argument("--features", choices=FEATURE_SETS,
                    help="feature-set test: own PM2.5 plus these groups only (results/features/<set>/)")
    ap.add_argument("--window", type=int, default=M.T_WIN, choices=[24, M.T_WIN],
                    help="window length in hours for brits / saits: 336 (default) or 24 (results/window24/)")
    ap.add_argument("--mask", default="random", choices=["random", "block"],
                    help="training masks for timexer / exformer / grin: random hours (default) or random hours + one "
                         "target-station gap per window (results/blockmask/)")
    ap.add_argument("--raw", action="store_true",
                    help="sensitivity test: raw EPA PM2.5 without the +-3 SD screening (results/raw/)")
    a = ap.parse_args()
    if a.raw and (a.mask == "block" or a.window != M.T_WIN or a.features or a.no_neighbours or a.target != "pm"):
        ap.error("--raw is only run with the main settings")
    if a.mask == "block" and a.method not in ("timexer", "exformer", "grin"):
        ap.error("--mask block is only for timexer / exformer / grin")
    if a.window != M.T_WIN and (a.method not in ("brits", "saits") or a.no_neighbours or a.features or a.target != "pm"):
        ap.error("--window 24 is only for brits / saits with the full inputs")
    if a.method in FULL_ONLY and (a.no_neighbours or a.features or a.target != "pm"):
        ap.error(f"--method {a.method} is only run with the full inputs and the PM2.5 target")
    if (a.no_neighbours or a.features) and a.method not in DEEP:
        ap.error("--no-neighbours / --features are only for the deep methods (linear and kalman never use neighbours)")
    if (a.no_neighbours or a.features) and a.target != "pm":
        ap.error("--no-neighbours / --features and --target cannot be combined")
    if a.no_neighbours and a.features:
        ap.error("--no-neighbours is --features met_cal; use one of them")
    t0 = time.time()
    tag = f"{a.method}_{a.split}_{a.station}_s{a.seed}" + ("_quick" if a.quick else "")
    T = a.window
    out = (os.path.join(RESULTS, "raw") if a.raw else
           os.path.join(RESULTS, "blockmask") if a.mask == "block" else
           os.path.join(RESULTS, f"window{T}") if T != M.T_WIN else
           os.path.join(RESULTS, "features", a.features) if a.features else
           os.path.join(RESULTS, "single_station") if a.no_neighbours else
           os.path.join(RESULTS, "met", a.target) if a.target != "pm" else RESULTS)
    log = lambda s: print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)
    log(f"run {tag}")

    d = load()
    if a.raw:                                                    # no +-3 SD screening: raw EPA values at every station
        d["sample_measurement"] = d["pm25_original"]
        log("raw data: +-3 SD screening not applied")
    X, extra = station_frame(d, a.station)
    lab, _ = split_labels(X.index)[a.split]
    gaps = load_gaps(a.split, a.station)
    scen = scenarios(X, extra, lab, gaps)
    if T != M.T_WIN:                                             # a gap must fit inside the window with real hours around it
        scen = {k: v for k, v in scen.items() if k.startswith("L") and int(k[1:]) <= T // 2}
        gaps = gaps[(gaps.set != "valid") | (gaps.length_h <= T // 2)]
        log(f"window test: {T}-h windows, scenarios {list(scen)}")
    if a.no_neighbours:
        X = X.drop(columns=[c for c in X if c.startswith("pm_")])
        log(f"single-station test: neighbours removed, {X.shape[1]} features left")
    if a.features:
        keep = [] if a.features == "own" else a.features.split("_")
        X = X[[X.columns[0]] + [c for c in X.columns[1:] if any(GROUPS[g](c) for g in keep)]]
        log(f"feature set {a.features}: {X.shape[1]} features {list(X.columns)}")
    if a.target != "pm":                                         # same gap positions, target moved to column 0
        X = X.drop(columns=RELATED[a.target])
        X = X[[a.target] + [c for c in X if c != a.target]]
        yt = X[a.target].to_numpy()
        scen = {k: (runs, [yt[s:s + l] for s, l in runs]) for k, (runs, _) in scen.items() if k != "SD3"}
        log(f"target {a.target}: removed {RELATED[a.target]}, {X.shape[1]} features left")
    y = X.iloc[:, 0].to_numpy()
    preds = {}
    info = dict(device="cpu", n_train_windows=0, epochs_run=0, best_val_mae_std=float("nan"))

    if a.method == "regression":                                 # same-hour inputs, never the station's own PM2.5
        full = M.fill_regression(X, M.fit_regression(X, lab == "train"))
        log("regression fitted on the training split")
        for name, (runs, _) in scen.items():
            preds[name] = [full[s:s + l] for s, l in runs]
    elif a.method in ("linear", "kalman"):
        params = M.fit_kalman(y, lab == "train", maxiter=20 if a.quick else 200) if a.method == "kalman" else None
        if params is not None:
            log("kalman parameters fitted on the training split")
        for name, (runs, _) in scen.items():
            ym = hide(y, runs)
            full = M.fill_linear(ym, X.index) if a.method == "linear" else M.fill_kalman(ym, params)
            preds[name] = [full[s:s + l] for s, l in runs]
    else:
        import torch
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        info["device"] = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
        log(f"device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
        tr = lab == "train"
        mu, sd = X[tr].mean(), X[tr].std()                       # scaling from the training split only
        A = ((X - mu) / sd).to_numpy("float32")
        unscale = lambda z: z * sd.iloc[0] + mu.iloc[0]
        vg = gaps[gaps.set == "valid"]
        vruns = list(zip(vg.start, vg.length_h))
        Av = A.copy(); Av[:, 0] = hide(A[:, 0], vruns)
        val_W, vstarts = M.run_windows(Av, vruns, T)
        val_true, _ = M.run_windows(A, vruns, T)
        ext_thr = float(np.nanpercentile(A[tr, 0], 90)) if a.method == "exformer" else None

        if a.method in ("brits", "saits"):
            starts = M.train_window_starts(tr, T)
            step = 48 if a.quick else 12 if T == M.T_WIN else 1          # each training hour sits in about 24-28 windows
            W_train = np.stack([A[s:s + T] for s in starts[::step]]).astype("float32")
            if a.quick:
                W_train = W_train[:64]
            log(f"training {a.method} on {len(W_train)} windows x {T} h x {A.shape[1]} features")
            model = M.build_pypots(a.method, A.shape[1], a.quick, device, T)
            model.fit(train_set={"X": W_train}, val_set={"X": val_W, "X_ori": val_true})
            info["n_train_windows"] = len(W_train)
            info["best_val_mae_std"] = float(getattr(model, "best_loss", float("nan")))
            impute = lambda W: M.pypots_impute(model, W)
        else:
            vhide = np.zeros(val_W.shape[:2], bool)
            for i, ((s, l), w) in enumerate(zip(vruns, vstarts)):
                vhide[i, s - w:s - w + l] = True
            vhide &= ~np.isnan(val_true[..., 0])
            adj = None
            if a.method == "grin":                                   # graph: target first, then neighbours (column order)
                xy = d.groupby("site_number")[["latitude", "longitude"]].first()
                nodes = [a.station] + [c[3:] for c in X.columns[1:3]]
                adj, dist = M.station_adjacency([tuple(xy.loc[n]) for n in nodes])
                log(f"graph nodes {nodes}, distances (miles) {np.round(dist[0, 1:], 1).tolist()} / {dist[1, 2]:.1f}, "
                    f"edge weights {np.round(adj[0, 1:], 3).tolist()} / {adj[1, 2]:.3f}")
            model, best = M.train_torch(a.method, A, tr, val_W, val_true, vhide, a.seed, a.quick, device, ext_thr, adj, log=log,
                                       mask=a.mask)
            log(f"training masks: {a.mask}")
            info.update(n_train_windows=len(M.train_window_starts(tr)[::48 if a.quick else 12]), epochs_run=M.LAST_EPOCHS[0],
                        best_val_mae_std=best)
            impute = lambda W: M.torch_impute(a.method, model, W, device, ext_thr)

        for name, (runs, _) in scen.items():
            if not runs:
                continue
            Am = A.copy(); Am[:, 0] = hide(A[:, 0], runs)
            W, starts = M.run_windows(Am, runs, T)
            preds[name] = [unscale(p) for p in M.extract(impute(W), starts, runs)]

    rows, prow = [], []
    for name, (runs, truth) in scen.items():
        if name not in preds or not runs:
            continue
        r = dict(method=a.method, split=a.split, station=a.station, seed=a.seed, scenario=name, n_gaps=len(runs),
                 **metrics(truth, preds[name]), runtime_s=round(time.time() - t0, 1), quick=a.quick, **info)
        rows.append(r)
        for (s, l), t_, p_ in zip(runs, truth, preds[name]):
            prow += [dict(scenario=name, gap_start=s, t=str(X.index[s + k]), true=t_[k], pred=p_[k]) for k in range(l)]
    for sub in ("metrics", "predictions"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "metrics", f"{tag}.csv"), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(out, "predictions", f"{tag}.csv"), index=False)
    log("done: " + " | ".join(f"{r['scenario']} MAE {r['MAE']:.2f}" for r in rows))


if __name__ == "__main__":
    main()
