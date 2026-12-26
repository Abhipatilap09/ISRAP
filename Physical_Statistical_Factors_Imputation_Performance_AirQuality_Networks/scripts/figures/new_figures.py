"""Manuscript v2: new figures and tables requested in the review.
    python scripts/figures/new_figures.py   (outputs in results/eda/)
  fig02_preprocessing.png   flowchart of the preprocessing pipeline
  fig03a_screening.png      +-3 SD screening, one panel per station, axis cut at 80, removed hours (outliers) in grey
  fig03b_removed_month.png  removed hours by month (as before, no heading)
  fig_peaks_timing.png      when peak PM2.5 hours (raw value > station mean + 3 SD) occur: month and local hour
  fig_scatter_met.png       hourly PM2.5 versus each meteorological variable (all stations, raw values)
  fig_gaps_met.png          share of hours missing in the EPA record versus meteorology (superseded in the paper by the
                            coloured version from feedback_figures.py)
  T_peaks_met.csv, T_gaps_met.csv, T_gaps_met_short.csv, T_scatter_spearman.csv
Station labels: 0032 = Station 1, 0059 = Station 2, 1069 = Station 3. Local standard time = UTC-6.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]                     # repository root
HERE = os.environ.get("EDA_OUT_DIR") or str(ROOT / "results" / "eda")   # output folder
os.makedirs(HERE, exist_ok=True)
SRC = str(ROOT / "data" / "processed" / "aqs_era5_hourly_UTC_2022_2023_3SD_screened.csv")
ST = ["0032", "0059", "1069"]
LAB = {"0032": "Station 1", "0059": "Station 2", "1069": "Station 3"}
COL = {"0032": "#2a78d6", "0059": "#eb6834", "1069": "#1baf7a"}          # same colours as the other figures
GREY, INK, MUTED = "#8c8c8c", "#222222", "#6b6b6b"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "font.family": "Arial", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": .6, "axes.edgecolor": "#b8b8b0", "axes.titlesize": 8, "legend.frameon": False})

d = pd.read_csv(SRC, dtype={"site_number": str})
d["t"] = pd.to_datetime(d.datetime_utc).dt.tz_convert(None)
d["tl"] = d.t - pd.Timedelta(hours=6)
d["pm"] = d.pm25_original                                              # raw EPA value (before screening)
d["removed"] = d.removed_3sd.astype(bool)
d["rain"] = d.tp_next_hour_mm.clip(lower=0)
d["wdir"] = (np.degrees(np.arctan2(-d.u10, -d.v10)) + 360) % 360
stat = d.groupby("site_number").pm.agg(["mean", "std"])
d["upper"] = d.site_number.map(stat["mean"] + 3 * stat["std"])
save = lambda fig, n: (fig.savefig(os.path.join(HERE, n), facecolor="white"), plt.close(fig))

# ================================================================== Fig 2: preprocessing flowchart
fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")


def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#9a9a92", lw=.8))
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=7.4, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 5.6, sub, ha="center", va="top", fontsize=6.1, color="#444444", linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=.9, shrinkA=0, shrinkB=0))


box(1, 31, 21, 13, "1  EPA AQS API", "hourly PM$_{2.5}$, 3 stations\n2022-01-01 to 2023-12-31\nincl. missing hours + codes", "#e3edf9")
box(1, 13, 21, 13, "2  ERA5 reanalysis", "0.25° hourly grid\nwind, T, dew point, pressure,\nBLH, precipitation", "#fdeadf")
box(27, 31, 21, 13, "3  Time alignment", "local standard time\n(UTC−6) → UTC\nrain at t+1 → hour [t, t+1)", "#f2f2ee")
box(27, 13, 21, 13, "4  Station matching", "nearest ERA5 cell\nderived: wind speed, wind\ndirection, relative humidity", "#f2f2ee")
box(53, 22, 21, 13, "5  Merge + validation", "52,560 station-hours\nno duplicates, no missing weather\nrange checks, 19 audit checks", "#e5f4ec")
box(53, 2, 21, 15, "6  ±3 SD screening", "per station: |PM − mean| > 3 SD\n→ 727 high hours set missing\noriginal value kept + flagged\nmissing: 2,760 → 3,487 h", "#fff3cd")
box(78, 22, 21, 13, "7a  Screened data", "main pipeline:\nEDA, imputation (8 methods),\nfinal BRITS / GRIN fills", "#e5f4ec")
box(78, 2, 21, 15, "7b  Raw data", "sensitivity pipeline:\nsame methods and gaps,\nwithout the ±3 SD rule\n(Section 5.7)", "#f2f2ee")
arrow(22.8, 37.5, 26.2, 37.5); arrow(22.8, 19.5, 26.2, 19.5)
arrow(48.8, 37.5, 52.2, 30.5); arrow(48.8, 19.5, 52.2, 26.5)
arrow(63.5, 21.2, 63.5, 18.0); arrow(74.8, 9.5, 77.2, 9.5)
arrow(74.8, 28.5, 77.2, 28.5)
ax.annotate("", (77.2, 26), (74.8, 13), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=.9))
save(fig, "fig02_preprocessing.png")

# ================================================================== Fig 3a: screening per station, axis cut at 80
cut = 80
fig, axes = plt.subplots(3, 1, figsize=(7.4, 5.0), sharex=True)
n_above = {}
for ax, s in zip(axes, ST):
    g = d[(d.site_number == s) & d.pm.notna()]
    n_above[s] = int((g.pm > cut).sum())
    k, o = g[~g.removed], g[g.removed & (g.pm <= cut)]
    ax.scatter(k.tl, k.pm, s=.5, color=COL[s], alpha=.55, rasterized=True, lw=0, label=f"{LAB[s]}: kept hours")
    ax.scatter(o.tl, o.pm, s=5, color=GREY, zorder=3, lw=0,
               label=f"removed by ±3 SD rule (> {g.upper.iloc[0]:.1f} µg/m³): {int(g.removed.sum())} h")
    ax.axhline(g.upper.iloc[0], color=INK, lw=.7, ls="--")
    ax.set_ylim(-12, cut); ax.set_ylabel("PM$_{2.5}$ (µg/m³)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, .98), fontsize=6.4, markerscale=3, ncol=2, borderaxespad=0)
axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
axes[-1].xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
fig.tight_layout(h_pad=1.6)
save(fig, "fig03a_screening.png")

# ================================================================== Fig 3b: removed hours by month (no heading)
fig, ax = plt.subplots(figsize=(3.6, 2.3))
mc = d[d.removed].groupby([d.tl.dt.month, "site_number"]).size().unstack(fill_value=0).reindex(range(1, 13), fill_value=0)
bot = np.zeros(12)
for s in ST:
    ax.bar(range(1, 13), mc[s], bottom=bot, color=COL[s], width=.75, label=LAB[s]); bot += mc[s].values
ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND")); ax.set_xlabel("Month (local)")
ax.set_ylabel("Hours removed"); ax.legend(fontsize=6.4)
save(fig, "fig03b_removed_month.png")

# ================================================================== peak hours: timing and meteorology
pk = d[d.removed]                                                       # raw value above station mean + 3 SD
obs = d[d.pm.notna()]
MET = [("t2m_c", "Temperature", "°C"), ("d2m_c", "Dew point", "°C"), ("rh_pct", "Relative humidity", "%"),
       ("ws10", "Wind speed", "m/s"), ("v10", "v10 (northward wind)", "m/s"), ("blh_m", "Boundary-layer height", "m"),
       ("sp_hpa", "Surface pressure", "hPa"), ("rain", "Precipitation", "mm/h")]
rows = []
for v, nm, u in MET:
    a, b = pk[v], obs.loc[~obs.removed, v]
    rows.append(dict(variable=nm, unit=u, peak_mean=a.mean(), peak_median=a.median(), other_mean=b.mean(), other_median=b.median(),
                     p=mannwhitneyu(a, b).pvalue))
south = lambda x: ((x >= 112.5) & (x < 247.5)).mean() * 100                  # wind from SE, S or SW
rows.append(dict(variable="Wind from SE-S-SW", unit="% of hours", peak_mean=south(pk.wdir), other_mean=south(obs.loc[~obs.removed, "wdir"])))
rows.append(dict(variable="Wet hours (≥0.1 mm)", unit="% of hours", peak_mean=(pk.rain >= .1).mean() * 100,
                 other_mean=(obs.loc[~obs.removed, "rain"] >= .1).mean() * 100))
TP = pd.DataFrame(rows); TP.to_csv(os.path.join(HERE, "T_peaks_met.csv"), index=False)
pd.set_option("display.width", 200)
print("peak hours", len(pk), "by station", pk.site_number.value_counts().to_dict())
print(TP.round(3).to_string(index=False))
mon = pk.tl.dt.month.value_counts().sort_index()
print("peak hours by month", mon.to_dict())
hr = pk.tl.dt.hour.value_counts().sort_index(); print("peak hours by local hour", hr.to_dict())
multi = pk.groupby("t").size(); print("peak hours with >=2 stations at the same hour:", int((multi >= 2).sum()), "of", multi.size, "time stamps")
day = pk.groupby(pk.tl.dt.date).agg(hours=("pm", "size"), stations=("site_number", "nunique"), max=("pm", "max"))
print("top peak days\n", day.sort_values("hours", ascending=False).head(10))
fw = pk.tl.apply(lambda x: (x.month == 12 and x.day in (24, 25, 31)) or (x.month == 1 and x.day == 1))
print("holiday-night peak hours:", int(fw.sum()), "| May-Jul share %.1f%%" % (100 * pk.tl.dt.month.isin([5, 6, 7]).mean()))
# compare May-Jul peaks with other May-Jul hours (removes the seasonal effect)
mj = obs[obs.tl.dt.month.isin([5, 6, 7])]
for v, nm, u in MET:
    a, b = mj.loc[mj.removed, v], mj.loc[~mj.removed, v]
    print(f"  May-Jul {nm:22s} peak {a.mean():8.2f} other {b.mean():8.2f}  p={mannwhitneyu(a, b).pvalue:.1e}")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.3))
bot = np.zeros(12)
for s in ST:
    v = pk[pk.site_number == s].tl.dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    axes[0].bar(range(1, 13), v, bottom=bot, color=COL[s], width=.75, label=LAB[s]); bot += v.values
axes[0].set_xticks(range(1, 13)); axes[0].set_xticklabels(list("JFMAMJJASOND")); axes[0].set_xlabel("Month (local)")
axes[0].set_ylabel("Peak hours"); axes[0].legend(fontsize=6.4); axes[0].text(-.12, 1.02, "(a)", transform=axes[0].transAxes, fontweight="bold")
bot = np.zeros(24)
for s in ST:
    v = pk[pk.site_number == s].tl.dt.hour.value_counts().reindex(range(24), fill_value=0)
    axes[1].bar(range(24), v, bottom=bot, color=COL[s], width=.8); bot += v.values
axes[1].set_xticks([0, 6, 12, 18, 23]); axes[1].set_xlabel("Local hour (UTC−6)"); axes[1].set_ylabel("Peak hours")
axes[1].text(-.12, 1.02, "(b)", transform=axes[1].transAxes, fontweight="bold")
fig.tight_layout()
save(fig, "fig_peaks_timing.png")

# ================================================================== scatter plots: PM2.5 versus meteorology
fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.9), sharey=True)
srows = []
for ax, (v, nm, u) in zip(axes.flat, MET):
    x, y = obs[v].to_numpy(float), obs.pm.to_numpy(float)
    xs = np.log10(np.clip(x, 10, None)) if v == "blh_m" else x
    ax.hexbin(xs, y, gridsize=38, bins="log", cmap="Greys", mincnt=1, linewidths=0, extent=None)
    q = pd.qcut(pd.Series(xs).rank(method="first"), 20, labels=False)
    med = pd.DataFrame({"x": xs, "y": y, "q": q}).groupby("q").agg(x=("x", "median"), y=("y", "median"))
    ax.plot(med.x, med.y, color="#c0392b", lw=1.6, label="median in 20 bins")
    rho = spearmanr(x, y).correlation
    srows.append(dict(variable=nm, spearman_rho=rho))
    ax.text(.04, .95, f"ρ = {rho:+.2f}", transform=ax.transAxes, va="top", fontsize=6.8, color=INK,
            bbox=dict(fc="white", ec="none", alpha=.8, pad=1))
    ax.set_xlabel(f"{nm} ({u})" + (", log axis" if v == "blh_m" else ""), fontsize=6.6); ax.set_ylim(-12, 80)
    if v == "blh_m":
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["10", "100", "1000"])
    if v == "rain":
        ax.set_xlim(-.2, 6)
for ax in axes[:, 0]:
    ax.set_ylabel("PM$_{2.5}$ (µg/m³)")
axes[0, 0].legend(loc="upper right", fontsize=6)
fig.tight_layout(h_pad=.8, w_pad=.4)
save(fig, "fig_scatter_met.png")
SR = pd.DataFrame(srows); SR.to_csv(os.path.join(HERE, "T_scatter_spearman.csv"), index=False); print(SR.round(3).to_string(index=False))
print("scatter: hours", len(obs), "values above 80 not shown:", int((obs.pm > 80).sum()))

# ================================================================== data gaps versus meteorology
d["epa_missing"] = d.pm.isna()                                         # missing in the EPA record (2,760 h), not the screened hours
d["code"] = d.qualifier.fillna("").str.split(" ").str[0]
grp = {"BA": "maintenance / audit", "AZ": "maintenance / audit", "AF": "maintenance / audit",
       "AN": "malfunction / void", "AM": "malfunction / void", "AI": "malfunction / void"}
d["cause"] = d.code.map(grp)
grows = []
for v, nm, u in MET:
    a, b = d.loc[d.epa_missing, v], d.loc[~d.epa_missing, v]
    smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    grows.append(dict(variable=nm, unit=u, missing_mean=a.mean(), observed_mean=b.mean(), SMD=smd, p=mannwhitneyu(a, b).pvalue))
TG = pd.DataFrame(grows); TG.to_csv(os.path.join(HERE, "T_gaps_met.csv"), index=False)
print("EPA-missing hours", int(d.epa_missing.sum()), "by cause", d.loc[d.epa_missing, "cause"].value_counts(dropna=False).to_dict())
print(TG.round(3).to_string(index=False))
# same comparison without the long outages (gaps > 72 h), which dominate by volume
run = (d.epa_missing != d.epa_missing.shift()) | (d.site_number != d.site_number.shift())
d["run"] = run.cumsum()
rl = d[d.epa_missing].groupby("run").size()
d["gap_len"] = d.run.map(rl).where(d.epa_missing)
short = d.epa_missing & (d.gap_len <= 24)
print("short gaps (<=24 h): hours", int(short.sum()))
srows_ = []
for v, nm, u in MET:
    a, b = d.loc[short, v], d.loc[~d.epa_missing, v]
    print(f"  short-gap {nm:22s} missing {a.mean():8.2f} observed {b.mean():8.2f} SMD {(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2):+.2f}")
    srows_.append(dict(variable=nm, unit=u, short_gap_hours=int(short.sum()), missing_mean=a.mean(), observed_mean=b.mean(),
                       SMD=(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)))
pd.DataFrame(srows_).to_csv(os.path.join(HERE, "T_gaps_met_short.csv"), index=False)   # short-gap columns of Table gapsmet
# missing rate by weather class, within the same local hour band (08-16 h, when short gaps occur)
day_ = d[d.tl.dt.hour.between(8, 16)]
for v, nm, edges in [("rain", "rain", [-1, .1, 100]), ("rh_pct", "RH", [0, 40, 60, 80, 101]), ("ws10", "WS", [0, 2, 4, 6, 20]),
                     ("t2m_c", "T", [-20, 10, 20, 30, 50])]:
    r = day_.groupby(pd.cut(day_[v], edges), observed=True).epa_missing.agg(["mean", "size"])
    print(f"  08-16 h missing rate by {nm}:", {str(k): f"{100*m:.1f}% (n={n})" for k, (m, n) in r.iterrows()})

fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.1), sharey=True)
for ax, (v, nm, u, edges, labs) in zip(axes, [
        ("t2m_c", "Temperature", "°C", [-20, 10, 20, 30, 50], ["<10", "10–20", "20–30", ">30"]),
        ("rh_pct", "Relative humidity", "%", [0, 40, 60, 80, 101], ["<40", "40–60", "60–80", ">80"]),
        ("ws10", "Wind speed", "m/s", [0, 2, 4, 6, 20], ["<2", "2–4", "4–6", ">6"]),
        ("rain", "Precipitation", "mm/h", [-1, .1, 100], ["dry", "wet"])]):
    k = np.arange(len(labs))
    for j, (c, cname) in enumerate([("maintenance / audit", "maintenance, audit (BA, AZ, AF)"),
                                    ("malfunction / void", "malfunction, void (AN, AM, AI)")]):
        r = d.groupby(pd.cut(d[v], edges), observed=False).apply(lambda g: 100 * (g.cause == c).mean(), include_groups=False)
        ax.bar(k + (j - .5) * .38, r.values, .38, color=["#4d4d4d", "#b3b3b3"][j], label=cname)
    ax.set_xticks(k); ax.set_xticklabels(labs, fontsize=6.4); ax.set_xlabel(f"{nm} ({u})", fontsize=6.6)
axes[0].set_ylabel("% of hours missing")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=2, fontsize=6.6, bbox_to_anchor=(.5, 1.1))
fig.tight_layout()
save(fig, "fig_gaps_met.png")
print("figures written to", HERE, "| hours above 80 per station (not drawn in Fig 3a):", n_above)
