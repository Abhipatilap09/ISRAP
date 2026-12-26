"""Numbers and figures for the Results section of the manuscript.
    python scripts/imputation/manuscript_results.py
Reads results/metrics (all seeds, all methods), results/predictions (seed 1 for deep models, seed 0 = the single run of the
deterministic methods) and results/final/PM25_filled_{BRITS,GRIN}.csv.
-> results/manuscript/*.csv and figures/fig18_mae_by_gap.png, fig19_longest_gap.png
"""
import glob
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # repository src/
from data import RESULTS, STATIONS  # noqa: E402

OUT = os.path.join(RESULTS, "manuscript")
FIG = os.environ.get("FIG_DIR") or os.path.join(os.path.dirname(RESULTS), "figures")   # repository figures/
os.makedirs(OUT, exist_ok=True)
ORDER = ["brits", "saits", "grin", "regression", "timexer", "exformer", "kalman", "linear"]
NAME = dict(brits="BRITS", saits="SAITS", grin="GRIN", regression="Regression", timexer="TimeXer", exformer="Exformer",
            kalman="Kalman", linear="Linear")
# Okabe-Ito colours (colour-blind safe); deterministic baselines in grey, dashed / dotted
STYLE = dict(brits=("#0072B2", "-", "o"), saits=("#009E73", "-", "s"), grin=("#E69F00", "-", "D"),
             regression=("#000000", "-.", "^"), timexer=("#CC79A7", "-", "v"), exformer=("#D55E00", "-", "P"),
             kalman=("#7f7f7f", "--", "x"), linear=("#7f7f7f", ":", "*"))
pd.set_option("display.width", 220)

# ------------------------------------------------------------------ test-gap metrics (mean over seeds and stations)
m = pd.concat(pd.read_csv(f, dtype={"station": str}) for f in glob.glob(os.path.join(RESULTS, "metrics", "*.csv"))
              if not f.endswith("_quick.csv"))
L = m[m.scenario.str.startswith("L")].copy()
L["length"] = L.scenario.str[1:].astype(int)
overall = L.groupby(["method", "split"])[["MAE", "RMSE", "bias", "R2"]].mean().unstack("split").reindex(ORDER)
bylen = L.pivot_table(index=["split", "method"], columns="length", values="MAE")
bystation = L.pivot_table(index="method", columns=["split", "station"], values="MAE").reindex(ORDER)
seedsd = L.groupby(["method", "split", "seed"]).MAE.mean().groupby(["method", "split"]).std().unstack().reindex(ORDER)
sd3 = m[m.scenario == "SD3"].groupby(["method", "split"])[["MAE", "bias"]].mean().unstack("split").reindex(ORDER)
sd3_hours = m[(m.scenario == "SD3") & (m.method == "linear")].groupby("split").n_hours.sum()
for name, t in [("overall", overall), ("by_length", bylen), ("by_station", bystation), ("seed_sd", seedsd), ("sd3", sd3)]:
    t.to_csv(os.path.join(OUT, f"{name}.csv"))
    print(f"\n== {name}\n{t.round(3)}")
print("\nSD3 test hours (all stations):", sd3_hours.to_dict())

long_ = [24, 48, 72, 144]
for sp in ["A", "B"]:
    lin = bylen.loc[(sp, "linear"), long_].mean()
    print(f"\nsplit {sp}: mean MAE over 24-144 h gaps, reduction vs linear "
          + ", ".join(f"{NAME[k]} {bylen.loc[(sp, k), long_].mean():.2f} ({1 - bylen.loc[(sp, k), long_].mean() / lin:.0%})"
                      for k in ORDER))

# ------------------------------------------------------------------ hours within a tolerance (pooled hours)
rows = []
for k in ORDER:
    for sp in ["A", "B"]:
        seed = "s0" if k in ("linear", "kalman", "regression") else "s1"
        p = pd.concat(pd.read_csv(os.path.join(RESULTS, "predictions", f"{k}_{sp}_{st}_{seed}.csv")) for st in STATIONS)
        p = p[p.scenario.str.startswith("L")].dropna(subset=["true", "pred"])
        e = (p.pred - p.true).abs()
        rows.append(dict(method=k, split=sp, hours=len(e), **{f"within_{t}": (e <= t).mean() for t in (1, 2, 3, 5)}))
hits = pd.DataFrame(rows)
hits.to_csv(os.path.join(OUT, "hits.csv"), index=False)
print("\n== hours within tolerance (seed 1 / single run)\n", hits.round(3).to_string(index=False))

# ------------------------------------------------------------------ figure: MAE by gap length, both splits
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
lens = sorted(L.length.unique())
for ax, sp, title in [(axes[0], "B", "Month-blocked split (main)"), (axes[1], "A", "Chronological split")]:
    for k in ORDER:
        c, ls, mk = STYLE[k]
        ax.plot(lens, bylen.loc[(sp, k), lens], color=c, ls=ls, marker=mk, ms=5, lw=1.8, label=NAME[k])
    ax.set_xscale("log")
    ax.set_xticks(lens)
    ax.set_xticklabels([str(x) for x in lens])
    ax.minorticks_off()
    ax.set_xlabel("Gap length (h)")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"MAE ($\mu$g m$^{-3}$)")
axes[1].legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig18_mae_by_gap.png"), dpi=200, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ figure: longest real gap (1069, Jan-Feb 2023)
fin = {}
for lab in ["BRITS", "GRIN"]:
    d = pd.read_csv(os.path.join(RESULTS, "final", f"PM25_filled_{lab}.csv"), dtype={"site_number": str})
    d["t"] = pd.to_datetime(d.datetime_utc).dt.tz_convert(None) - pd.Timedelta(hours=6)       # local standard time
    fin[lab] = d
d = fin["BRITS"]
meas = d.pivot(index="t", columns="site_number", values="sample_measurement")
t0, t1 = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-02-22")
sel = (meas.index >= t0) & (meas.index < t1)
day = lambda s: s[sel].resample("D").mean()
fig, ax = plt.subplots(figsize=(10, 3.6))
g = fin["BRITS"].query("site_number == '1069'").sort_values("t")
f = g.is_filled.to_numpy().astype(bool)
run = np.cumsum(np.r_[True, f[1:] != f[:-1]])                    # id of each run of filled / measured hours
longest = pd.Series(run[f]).value_counts().idxmax()
gap = g.t[f & (run == longest)]
g0, g1 = gap.min(), gap.max()
ax.axvspan(g0, g1, color="#f0f0f0", lw=0)
ax.text(g0 + (g1 - g0) / 2, 0.80, "1069 missing (1,008 h)", transform=ax.get_xaxis_transform(), ha="center", va="top",
        fontsize=9, color="#555555")
ax.plot(day(meas["0032"]).index, day(meas["0032"]), color="#9e9e9e", lw=1.2, label="0032 measured")
ax.plot(day(meas["0059"]).index, day(meas["0059"]), color="#9e9e9e", lw=1.2, ls="--", label="0059 measured")
for lab, c in [("BRITS", "#0072B2"), ("GRIN", "#E69F00")]:
    s = fin[lab].query("site_number == '1069'").set_index("t").pm25_filled
    ax.plot(day(s).index, day(s), color=c, lw=2, label=f"1069 measured + {lab} fill")
ax.set_ylabel(r"Daily mean PM$_{2.5}$ ($\mu$g m$^{-3}$)")
ax.set_ylim(0, 32)                                                # room for the legend above the data
ax.grid(axis="y", color="#e5e5e5", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig19_longest_gap.png"), dpi=200, facecolor="white")
plt.close(fig)
print(f"\nlongest gap {g0} -> {g1} (local); wrote figures to {FIG}")
