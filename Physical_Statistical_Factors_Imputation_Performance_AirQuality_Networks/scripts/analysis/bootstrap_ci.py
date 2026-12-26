"""Paper Table 12, last columns: paired difference in MAE relative to BRITS with 95% bootstrap confidence intervals.
    python scripts/analysis/bootstrap_ci.py [--n 2000] [--seed 1]
Paired: every method is scored on exactly the same artificial-gap hours as BRITS (scenarios L001-L144, SD3 excluded).
Delta MAE follows the definition of the overall MAE in Table 12: MAE is computed for every station x gap-length stratum
and the strata are averaged with equal weight. Bootstrap: within every stratum, whole gaps are resampled with
replacement (2,000 resamples); the 2.5th and 97.5th percentiles of the resampled Delta MAE give the 95% interval.
Deep models: training seed 1; linear, Kalman and regression are deterministic (s0).
The random generator (numpy default_rng, seed 1) is restarted for every method; this reproduces the paper values
exactly. Other seeds change the interval ends by at most +-0.01 ug/m3.
Inputs: results/predictions/*.csv  ->  results/manuscript/delta_mae_ci.csv
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, STATIONS  # noqa: E402

METHODS = ["saits", "grin", "regression", "timexer", "exformer", "kalman", "linear"]
DEEP = {"brits", "saits", "grin", "timexer", "exformer"}
SPLITS = {"B": "month-blocked", "A": "chronological"}
KEY = ["station", "scenario", "gap_start", "t"]

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()


def errors(method, split):
    seed = "s1" if method in DEEP else "s0"
    parts = []
    for st in STATIONS:
        p = pd.read_csv(os.path.join(RESULTS, "predictions", f"{method}_{split}_{st}_{seed}.csv"))
        parts.append(p[p.scenario != "SD3"].assign(station=st))
    p = pd.concat(parts)
    return p.assign(err=(p.pred - p.true).abs())[KEY + ["err"]]


rows = []
for split, name in SPLITS.items():
    ref = errors("brits", split)
    for m in METHODS:
        rng = np.random.default_rng(args.seed)
        q = errors(m, split).merge(ref, on=KEY, suffixes=("", "_brits"))
        q["d"] = q.err - q.err_brits
        g = q.groupby(["station", "scenario", "gap_start"]).agg(s=("d", "sum"), n=("d", "size")).reset_index()
        strata = [s for _, s in g.groupby(["station", "scenario"])]
        point = np.mean([s.s.sum() / s.n.sum() for s in strata])
        boot = np.zeros(args.n)
        for s in strata:
            idx = rng.integers(0, len(s), (args.n, len(s)))
            boot += s.s.values[idx].sum(1) / s.n.values[idx].sum(1)
        boot /= len(strata)
        rows.append({"split": split, "partition": name, "method": m, "delta_MAE": point,
                     "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                     "n_hours": len(q), "n_gaps": len(g), "resamples": args.n, "seed": args.seed})
T = pd.DataFrame(rows)
T.to_csv(os.path.join(RESULTS, "manuscript", "delta_mae_ci.csv"), index=False)
for _, r in T.iterrows():
    print(f"{r.partition:14s} {r.method:10s} {r.delta_MAE:+.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]")
