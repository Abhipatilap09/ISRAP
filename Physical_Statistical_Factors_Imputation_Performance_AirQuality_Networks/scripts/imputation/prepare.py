"""Step 1 (run once): build the fixed validation and test gaps for both split options and all three stations.
    python scripts/imputation/prepare.py
-> results/gaps/gaps_<A|B>_<station>.csv  and  results/gaps/gap_counts.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import GAP_SEED, GAPS_DIR, N_TEST, N_VAL, SPLITS, STATIONS, TEST_LENGTHS, VAL_LENGTHS, gaps_path, load, make_gaps, \
    sd3_runs, split_labels, station_frame


def main():
    os.makedirs(GAPS_DIR, exist_ok=True)
    d = load()
    counts = []
    for st in STATIONS:
        X, extra = station_frame(d, st)
        obs = X["pm"].notna().to_numpy()
        lh = np.asarray((X.index - pd.Timedelta(hours=6)).hour)
        for sp, (lab, buf) in split_labels(X.index).items():
            rng = np.random.default_rng([GAP_SEED, STATIONS.index(st), SPLITS.index(sp)])
            g = pd.concat([make_gaps(obs, lab, buf, "valid", VAL_LENGTHS, N_VAL, rng, lh),
                           make_gaps(obs, lab, buf, "test", TEST_LENGTHS, N_TEST, rng, lh)], ignore_index=True)
            g.to_csv(gaps_path(sp, st), index=False)
            c = g.groupby(["set", "length_h"]).size().rename("n_gaps").reset_index()
            c.insert(0, "split", sp); c.insert(0, "station", st)
            counts.append(c)
            runs = sd3_runs(extra, lab)
            counts.append(pd.DataFrame([dict(station=st, split=sp, set="test", length_h="SD3", n_gaps=len(runs))]))
            print(f"station {st} split {sp}: train {np.mean(lab == 'train'):.1%}  valid {np.mean(lab == 'valid'):.1%}  "
                  f"test {np.mean(lab == 'test'):.1%}  | gaps {len(g)} | SD3 runs in test {len(runs)}")
    pd.concat(counts, ignore_index=True).to_csv(os.path.join(GAPS_DIR, "gap_counts.csv"), index=False)
    print("wrote", GAPS_DIR)


if __name__ == "__main__":
    main()
