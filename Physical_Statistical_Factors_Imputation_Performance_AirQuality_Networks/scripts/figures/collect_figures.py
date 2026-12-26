"""Draw the results figures (paper Figs. 17-18; files fig18_*, fig19_*) and collect every figure under its manuscript file name in figures/.
    python scripts/figures/collect_figures.py
Needs the outputs of eda_relabelled.py and new_figures.py in results/eda/. Figures are flattened onto white (no
transparency) and scaled to at most 2000 px wide. Run feedback_figures.py afterwards: it writes the final Figs. 2 and 11.
"""
import os
import runpy
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EDA = Path(os.environ.get("EDA_OUT_DIR") or ROOT / "results" / "eda").resolve()
DST = Path(os.environ.get("FIG_DIR") or ROOT / "figures").resolve()
DST.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import labels  # noqa: E402

labels.patch()

# results figures (fig18, fig19) written straight into DST
res = ROOT / "scripts" / "imputation" / "manuscript_results.py"
cwd = os.getcwd(); os.chdir(res.parent)
os.environ["FIG_DIR"] = str(DST)
runpy.run_path(str(res), run_name="__collect__")
os.chdir(cwd)

M = {  # manuscript file name : source in results/eda
    "fig01_study_area.png": "R2_study_area_map.png",
    "fig02_preprocessing.png": "fig02_preprocessing.png",            # replaced by feedback_figures.py
    "fig03a_screening.png": "fig03a_screening.png",
    "fig03b_removed_month.png": "fig03b_removed_month.png",
    "fig04_pm25_pdf.png": "V2_pdf_pm25.png",
    "fig05_weather_pdf.png": "V2_pdf_all_weather.png",
    "fig06_peaks_timing.png": "fig_peaks_timing.png",
    "fig07_scatter_met.png": "fig_scatter_met.png",
    "fig08_missing_by_month.png": "R3_missing_heatmap.png",
    "fig09_missing_timing.png": "step2_missing_data/F4_missing_timing.png",
    "fig09b_gaps_met.png": "fig_gaps_met.png",                       # replaced by feedback_figures.py
    "fig10_diurnal_seasonal.png": "step3_temporal_patterns/F3_diurnal_cycle.png",
    "fig11_autocorrelation.png": "step3_temporal_patterns/F5_autocorrelation_spectrum.png",
    "fig12_station_agreement.png": "step4_station_relationships/F4_agreement_conditions.png",
    "fig13_neighbour_vs_interpolation.png": "step4_station_relationships/F5_neighbour_vs_interpolation.png",
    "fig14_pollution_roses.png": "step5_wind_dispersion/F2_pollution_roses.png",
    "fig15_urban_outflow.png": "step5_wind_dispersion/F5_urban_outflow.png",
    "fig16_correlation_matrix.png": "V2_correlation_matrix_by_station.png",
    "fig17_correlation_by_hour.png": "V2_pm_weather_correlation_by_hour.png",
}
for dst, src in M.items():
    if dst == "fig02_preprocessing.png" and not (EDA / src).exists():
        continue                                                      # the early flowchart is not produced any more
    shutil.copyfile(EDA / src, DST / dst)
for f in list(M) + ["fig18_mae_by_gap.png", "fig19_longest_gap.png"]:
    p = DST / f
    if not p.exists():
        continue
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3])
    if bg.size[0] > 2000:
        bg = bg.resize((2000, round(bg.size[1] * 2000 / bg.size[0])), Image.LANCZOS)
    bg.save(p, optimize=True)
print(sorted(os.listdir(DST)))
