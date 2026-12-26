"""Final versions of Fig. 2 (preprocessing flowchart) and Fig. 11 (coloured data-gap figure). Must run AFTER
collect_figures.py, which would otherwise overwrite them with earlier versions.
    python scripts/figures/feedback_figures.py
-> figures/fig02_preprocessing.png, figures/fig09b_gaps_met.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                     # repository root
FIG = os.environ.get("FIG_DIR") or str(ROOT / "figures")
os.makedirs(FIG, exist_ok=True)
SRC = str(ROOT / "data" / "processed" / "aqs_era5_hourly_UTC_2022_2023_3SD_screened.csv")
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.edgecolor": "#b8b8b0",
                     "legend.frameon": False})

# ------------------------------------------------------------------ Fig. 2: five steps in one row
steps = [("1", "Download", "EPA hourly PM$_{2.5}$\n(3 stations)\n+ ERA5 weather", "#dbe8f8"),
         ("2", "Merge", "UTC time,\nnearest weather cell,\n52,560 station-hours", "#dbe8f8"),
         ("3", "Check", "19 quality tests,\nall passed", "#dff2e7"),
         ("4", "Screen", "±3 SD rule:\n727 very high hours\nflagged, set missing", "#fff1c9"),
         ("5", "Final data", "screened: main study\nraw: sensitivity test", "#dff2e7")]
fig, ax = plt.subplots(figsize=(7.4, 1.75))
ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off"); ax.grid(False)
w, gap = 16.4, 3.7
for i, (n, title, text, col) in enumerate(steps):
    x = i * (w + gap) + .5
    ax.add_patch(FancyBboxPatch((x, 1.5), w, 21, boxstyle="round,pad=0.3,rounding_size=1.5", fc=col, ec="#8f8f88", lw=.9))
    ax.text(x + w / 2, 19.8, f"{n}  {title}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#1f1f1f")
    ax.text(x + w / 2, 13.2, text, ha="center", va="top", fontsize=7.2, color="#333333", linespacing=1.4)
    if i < len(steps) - 1:
        ax.annotate("", (x + w + gap - .4, 12), (x + w + .7, 12),
                    arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.3))
fig.savefig(os.path.join(FIG, "fig02_preprocessing.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ Fig. 11: missing hours by weather class, in colour
d = pd.read_csv(SRC, dtype={"site_number": str})
d["rain"] = d.tp_next_hour_mm.clip(lower=0)
code = d.qualifier.fillna("").str.split(" ").str[0]
cause = code.map({"BA": "m", "AZ": "m", "AF": "m", "AN": "f", "AM": "f", "AI": "f"})
missing = d.pm25_original.isna()                                   # hours missing in the EPA record
groups = [("m", "maintenance, audit (BA, AZ, AF)", "#2a78d6"), ("f", "malfunction, void (AN, AM, AI)", "#eb6834")]
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.2), sharey=True)
for ax, (v, nm, u, edges, labs) in zip(axes, [
        ("t2m_c", "Temperature", "°C", [-20, 10, 20, 30, 50], ["<10", "10–20", "20–30", ">30"]),
        ("rh_pct", "Relative humidity", "%", [0, 40, 60, 80, 101], ["<40", "40–60", "60–80", ">80"]),
        ("ws10", "Wind speed", "m/s", [0, 2, 4, 6, 20], ["<2", "2–4", "4–6", ">6"]),
        ("rain", "Precipitation", "mm/h", [-1, .1, 100], ["dry", "wet"])]):
    k = np.arange(len(labs))
    cls = pd.cut(d[v], edges)
    for j, (g, lab, col) in enumerate(groups):
        r = (missing & (cause == g)).groupby(cls, observed=False).mean() * 100
        bars = ax.bar(k + (j - .5) * .38, r.values, .36, color=col, label=lab)
        ax.bar_label(bars, fmt="%.1f", fontsize=5.6, padding=1, color="#444444")
    ax.set_xticks(k); ax.set_xticklabels(labs, fontsize=6.6); ax.set_xlabel(f"{nm} ({u})", fontsize=6.8)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("% of hours missing")
axes[0].set_ylim(0, 7.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(.5, 1.08))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig09b_gaps_met.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", FIG)
