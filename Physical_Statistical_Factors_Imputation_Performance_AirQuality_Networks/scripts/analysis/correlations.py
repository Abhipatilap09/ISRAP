"""Expanded PM2.5-weather correlation analysis (Pearson, Spearman, partial, lagged, conditional).

Paper Table 6 (Pearson and partial correlations) and Fig. 14 (fig_C_conditional.png: conditional correlations).
Usage (from the repository root):
    python scripts/analysis/correlations.py [data.csv] [out_folder]
Defaults: data/processed/aqs_era5_hourly_UTC_2022_2023.csv (the 3-SD screen is applied below) -> results/correlations/

Outputs (in out_folder):
    table_pearson_spearman_partial.csv   one row per station x weather variable
    table_lagged.csv                     Spearman rho of PM2.5(t) vs weather(t - lag), lag 0..24 h
    table_conditional.csv                Spearman rho for all hours / day / night / low wind / high wind
    fig_A_pearson_spearman_partial.png
    fig_B_lagged.png
    fig_C_conditional.png
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]                       # repository root
DATA = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "processed" / "aqs_era5_hourly_UTC_2022_2023.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "results" / "correlations")
os.makedirs(OUT, exist_ok=True)

STATIONS = ["0032", "0059", "1069"]
LABELS = {"0032": "Station 1", "0059": "Station 2", "1069": "Station 3"}
WEATHER = [("t2m_c", "Temperature"), ("d2m_c", "Dew point"), ("rh_pct", "Relative humidity"),
           ("sp_hpa", "Surface pressure"), ("ws10", "Wind speed"), ("u10", "u10 (eastward)"),
           ("v10", "v10 (northward)"), ("blh_m", "Boundary-layer height"), ("tp_next_hour_mm", "Precipitation")]
WCOLS = [c for c, _ in WEATHER]
WNAME = dict(WEATHER)
DAY_HOURS = list(range(10, 17))                         # midday, local hours 10-16 (as in the manuscript)
NIGHT_HOURS = [19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5]    # night, local hours 19-05 (as in the manuscript)
ALL_HOURS = list(range(24))
MAX_LAG = 24                    # hours

# ------------------------------------------------------------------ data
d = pd.read_csv(DATA, dtype={"site_number": str})
d["t"] = pd.to_datetime(d["datetime_utc"], utc=True)
d["pm"] = d["sample_measurement"]
m = d.groupby("site_number")["pm"].transform("mean")
s = d.groupby("site_number")["pm"].transform("std")
d.loc[(d["pm"] < m - 3 * s) | (d["pm"] > m + 3 * s), "pm"] = np.nan     # same 3-SD screen as the paper


def station_frame(st):
    g = d[d["site_number"] == st].set_index("t").sort_index()
    g = g[~g.index.duplicated()]
    full = pd.date_range(g.index.min(), g.index.max(), freq="h", tz="UTC")
    g = g.reindex(full)                                             # regular hourly grid, needed for the lags
    g["local_hour"] = (g.index - pd.Timedelta(hours=6)).hour      # local standard time, UTC-6 (as in the manuscript)
    return g[["pm"] + WCOLS + ["local_hour"]]


def partial_corr(df, x, y, controls, rank):
    """Correlation of x and y after removing the linear effect of the controls from both."""
    z = df[[x, y] + controls].dropna()
    if rank:
        z = z.rank()
    Z = np.column_stack([np.ones(len(z)), z[controls].values])
    rx = z[x].values - Z @ np.linalg.lstsq(Z, z[x].values, rcond=None)[0]
    ry = z[y].values - Z @ np.linalg.lstsq(Z, z[y].values, rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]


rows, lag_rows, cond_rows = [], [], []
for st in STATIONS:
    g = station_frame(st)
    for c in WCOLS:
        others = [o for o in WCOLS if o != c]
        rows.append({"station": LABELS[st], "variable": WNAME[c],
                     "pearson": g["pm"].corr(g[c], method="pearson"),
                     "spearman": g["pm"].corr(g[c], method="spearman"),
                     "partial_pearson": partial_corr(g, "pm", c, others, rank=False),
                     "partial_spearman": partial_corr(g, "pm", c, others, rank=True),
                     "n_hours": int(g[["pm", c]].dropna().shape[0])})
        for lag in range(MAX_LAG + 1):
            lag_rows.append({"station": LABELS[st], "variable": WNAME[c], "lag_h": lag,
                             "spearman": g["pm"].corr(g[c].shift(lag), method="spearman")})
    wmed = g["ws10"].median()
    # Conditional correlations are computed hour by hour (only 10:00 with 10:00, etc.) and then averaged,
    # so the shared daily cycle of PM2.5 and weather does not distort them (same method as the manuscript).
    # "All hours" is the ordinary correlation over all hours (same as Fig. A and the manuscript).
    conds = {"All hours": (None, None),
             "Day (10-16 local)": (DAY_HOURS, None),
             "Night (19-05 local)": (NIGHT_HOURS, None),
             "Low wind (< median)": (ALL_HOURS, g["ws10"] < wmed),
             "High wind (>= median)": (ALL_HOURS, g["ws10"] >= wmed)}
    for name, (hours, mask) in conds.items():
        sub = g if mask is None else g[mask]
        for c in WCOLS:
            if hours is None:
                rho = sub["pm"].corr(sub[c], method="spearman")
            else:
                rho = np.mean([sub.loc[sub["local_hour"] == h, "pm"].corr(sub.loc[sub["local_hour"] == h, c],
                                                                          method="spearman") for h in hours])
            n = sub if hours is None else sub[sub["local_hour"].isin(hours)]
            cond_rows.append({"station": LABELS[st], "condition": name, "variable": WNAME[c],
                              "spearman": rho, "n_hours": int(n[["pm", c]].dropna().shape[0])})
    print(f"{LABELS[st]}: median wind speed = {wmed:.2f} m/s")

T = pd.DataFrame(rows); T.round(4).to_csv(f"{OUT}/table_pearson_spearman_partial.csv", index=False)
L = pd.DataFrame(lag_rows); L.round(4).to_csv(f"{OUT}/table_lagged.csv", index=False)
C = pd.DataFrame(cond_rows); C.round(4).to_csv(f"{OUT}/table_conditional.csv", index=False)

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.family": "Arial", "font.size": 8})
cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#5e9fe9", "#f0efec", "#f08a6c", "#b8232f"])
norm = TwoSlopeNorm(0, -0.6, 0.6)
vnames = [n for _, n in WEATHER]


def heat(ax, M, xlabels, title, show_y):
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
                    fontsize=6, color="white" if abs(M[i, j]) > .4 else "#1f1e1c")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(xlabels, fontsize=6.5, rotation=30, ha="right")
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(vnames if show_y else [""] * len(vnames), fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=8, fontweight="bold", loc="left")
    return im


# A: Pearson / Spearman / partial
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.3))
kinds = ["pearson", "spearman", "partial_pearson", "partial_spearman"]
klab = ["Pearson r", "Spearman ρ", "Partial r", "Partial ρ"]
for k, st in enumerate(STATIONS):
    M = T[T.station == LABELS[st]].set_index("variable").loc[vnames, kinds].values
    im = heat(axs[k], M, klab, LABELS[st], k == 0)
cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=.05, pad=.25, aspect=40)
cb.set_label("Correlation with PM2.5 (hourly, 2022–2023). Partial = other 8 weather variables held fixed", fontsize=7)
cb.outline.set_visible(False)
fig.savefig(f"{OUT}/fig_A_pearson_spearman_partial.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# B: lagged, one panel per weather variable, one line per station
colors = {"Station 1": "#2a78d6", "Station 2": "#e8730c", "Station 3": "#1b9e6b"}
fig, axs = plt.subplots(3, 3, figsize=(7.4, 6.2), sharex=True)
for ax, v in zip(axs.flat, vnames):
    for stl, col in colors.items():
        z = L[(L.station == stl) & (L.variable == v)]
        ax.plot(z.lag_h, z.spearman, color=col, lw=1.6, label=stl)
        i = z.spearman.abs().idxmax()
        ax.plot(z.lag_h[i], z.spearman[i], "o", color=col, ms=4, mec="white", mew=.8)
    ax.axhline(0, color="#999", lw=.6)
    ax.set_title(v, fontsize=7.5, fontweight="bold", loc="left")
    ax.tick_params(labelsize=6.5); ax.grid(alpha=.25, lw=.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
for ax in axs[-1]:
    ax.set_xlabel("Lag: weather leads PM2.5 by (h)", fontsize=7); ax.set_xticks(range(0, 25, 6))
for ax in axs[:, 0]:
    ax.set_ylabel("Spearman ρ", fontsize=7)
axs[0, 0].legend(fontsize=6.5, frameon=False, loc="best")
fig.suptitle("Lagged correlation: PM2.5(t) vs weather(t − lag). Dot = strongest lag", fontsize=8, x=.01, ha="left")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_B_lagged.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# C: conditional
cond_names = list(conds.keys())
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.5))
for k, st in enumerate(STATIONS):
    M = C[C.station == LABELS[st]].pivot(index="variable", columns="condition", values="spearman").loc[vnames, cond_names].values
    im = heat(axs[k], M, ["All", "Midday", "Night", "Low wind", "High wind"], LABELS[st], k == 0)
cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=.05, pad=.22, aspect=40)
cb.set_label("Spearman ρ with PM2.5, computed for each local hour (UTC−6) and averaged. midday = 10–16 h, night = 19–05 h;\n"
             "low/high wind = below/above each station's median wind speed. All = all hours together",
             fontsize=7)
cb.outline.set_visible(False)
fig.savefig(f"{OUT}/fig_C_conditional.png", dpi=220, bbox_inches="tight"); plt.close(fig)
print("saved to", OUT)
