# Physical and Statistical Factors Governing Imputation Performance in Air Quality Monitoring Networks

This folder holds the data, code and results needed to reproduce the paper of the same title (Patil, Bhaganagar and
Yang, The University of Texas at San Antonio; submitted).

The paper studies hourly PM2.5 at three EPA monitors in Bexar County (San Antonio), Texas, in 2022–2023, together with
ERA5 meteorology. It compares eight imputation methods on identical artificial gaps of 1–144 h:

- **Single-station methods:** linear interpolation and a Kalman smoother.
- **Regression:** a same-hour regression on the neighbors' PM2.5, the weather and the calendar.
- **Deep-learning models:** BRITS, SAITS, GRIN, TimeXer and Exformer.

It also releases two **complete hourly PM2.5 datasets** in which every missing or screened hour is filled (BRITS and
GRIN), and includes physics-based analyses of PM2.5 and ERA5 meteorology.

## What is available

| What | File(s) |
|---|---|
| **Raw data:** EPA AQS PM2.5 downloads and ERA5 NetCDF files as downloaded (see `data/README.md`) | `data/raw/aqs_api/`, `data/raw/aqs_combined/`, `data/raw/era5/` |
| **Observed data:** hourly EPA AQS PM2.5 merged with ERA5 meteorology, 3 stations, 2022–2023 (52,560 station-hours) | `data/processed/aqs_era5_hourly_UTC_2022_2023.csv` |
| The same data after the ±3 SD screening (used by all imputation experiments) | `data/processed/aqs_era5_hourly_UTC_2022_2023_3SD_screened.csv` |
| **ERA5 meteorology as one CSV:** all 4 grid points, every hour, original ERA5 units | `data/processed/era5_hourly_UTC_2022_2023.csv` |
| **Imputed (completed) data:** every missing and screened hour filled, with the SD over five training runs | `results/final/PM25_filled_BRITS.csv`, `results/final/PM25_filled_GRIN.csv` |
| Train / validation / test label of every station-hour (both split designs) | `results/splits/split_labels.csv` |
| The fixed artificial test and validation gaps | `results/gaps/` |
| Predictions of every method for every test hour | `results/predictions/`, `results/raw/predictions/` |
| Every number reported in the paper | `results/` (see the table below) |

Columns, sources, licences and the download steps of the data are described in [`data/README.md`](data/README.md).
In the completed datasets, `pm25_filled` is the final series, `is_filled` marks filled hours, `fill_reason` says why
(`missing_in_EPA` or `removed_3sd`) and `fill_sd_runs` is the standard deviation over the five training runs.

## Contents

| Folder | Contents |
|---|---|
| `data/` | The merged EPA AQS + ERA5 dataset and the ±3 SD-screened dataset. |
| `src/` | `data.py`: features, the two split designs, artificial gaps and metrics. `models.py`: the eight methods. `eda_figures.py`: the exploratory figures. `labels.py`: the station labels. |
| `notebooks/` | The exploratory analysis, run by `scripts/figures/eda_relabelled.py`: `00` interpolation error (unscreened data, feeds Fig. 8), `01` missing data, `02` temporal patterns, `03` station relationships, `04` wind and dispersion. |
| `scripts/data/` | Download, merge, screening and validation of the dataset (steps 01–06). |
| `scripts/imputation/` | Imputation experiments, final filled datasets, physics regression and the main results tables. |
| `scripts/analysis/` | Correlations (Table 6, Fig. 14), ΔMAE confidence intervals (Table 12), upper-tail errors (Table 16), filled-data summary (Table 17), split labels. |
| `scripts/slurm/` | The Slurm jobs and run lists used on the UTSA Arc cluster (GPU). |
| `scripts/figures/`, `scripts/make_figures.py` | Rebuild all paper figures. |
| `results/` | Every number the paper reports, as CSV files. |
| `figures/` | The 18 figures of the paper (file names as in the LaTeX source; see the table below). |

## Installation

Two environments were used: the imputation runs on a GPU cluster, and everything else on a laptop.

```
# data, screening, EDA, figures, analysis scripts, physics regression (Python 3.14)
pip install -r requirements.txt

# imputation experiments (Python 3.11, CUDA 12.1 GPU for the deep models)
pip install -r requirements-imputation.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

All commands below are run from this folder.

## Split codes used in the files

The code and file names use **A** and **B** for the two split designs of the paper:

| Code | Paper name | Use |
|---|---|---|
| **B** | Month-blocked split (70/10/20 inside every month) | main results |
| **A** | Chronological split (70/10/20 in time order) | secondary results |

## Reproducing the paper

Every table and figure can be rebuilt from the committed data and results without a GPU. Retraining the imputation
models from scratch needs a GPU (see the next section).

### Tables

| Paper | Content | Result file | Script |
|---|---|---|---|
| Tables 1–2 | Literature and method families | — | (text) |
| Table 3 | Monitoring stations | `data/README.md` | (AQS site metadata) |
| Table 4 | PM2.5 statistics before screening | `results/eda/T_v2_pdf_summary.csv` | `scripts/figures/eda_relabelled.py` |
| Table 5 | Effect of the ±3 SD screening | `results/eda/T_v2_3SD_screening.csv`, `T_v2_3SD_descriptive_before_after.csv` | `scripts/figures/eda_relabelled.py` |
| Table 6 | Pearson and partial correlations with ERA5 variables | `results/correlations/table_pearson_spearman_partial.csv` | `scripts/analysis/correlations.py` |
| Table 7 | Meteorology of elevated hours | `results/eda/T_peaks_met.csv` | `scripts/figures/new_figures.py` |
| Table 8 | Missing intervals by duration | `results/eda/step2_missing_data/T2_gap_length_by_station_year.csv`, `T2b_gap_length_overall.csv` | `scripts/figures/eda_relabelled.py` |
| Tables 9–10 | Methods and model settings | `src/models.py` | (text) |
| Table 11 | Number of test gaps | `results/gaps/gap_counts.csv` | `scripts/imputation/prepare.py` |
| Table 12 | Overall accuracy (MAE, RMSE, bias, R²) | `results/manuscript/overall.csv` | `scripts/imputation/manuscript_results.py` |
| Table 12 | ΔMAE vs BRITS with 95% bootstrap intervals | `results/manuscript/delta_mae_ci.csv` | `scripts/analysis/bootstrap_ci.py` |
| Table 13 | MAE by station | `results/manuscript/by_station.csv` | `scripts/imputation/manuscript_results.py` |
| Table 14 | Percentage of errors within tolerance | `results/manuscript/hits.csv` | `scripts/imputation/manuscript_results.py` |
| Table 15 | Sensitivity to the ±3 SD screening | `results/raw/comparison.csv` | `scripts/imputation/compare_raw.py` |
| Table 16 | MAE above the 90th and 95th percentiles | `results/manuscript/upper_tail.csv` | `scripts/analysis/upper_tail.py` |
| Table 17 | Summary of the completed datasets | `results/manuscript/filled_summary.csv` | `scripts/analysis/filled_summary.py` |
| Table 18 | Regression forms (physics analysis) | `results/physics_regression/forms.csv`, `raw/forms.csv` | `scripts/imputation/physics_regression.py` (`--raw`) |
| Table 19 | Box-model dilution law | `results/physics_regression/ventilation.csv`, `raw/ventilation.csv` | `scripts/imputation/physics_regression.py` (`--raw`) |
| Table 20 | Reason codes of missing hours | `results/eda/step2_missing_data/T3_missing_hours_by_code.csv` | `scripts/figures/eda_relabelled.py` |
| Table 21 | Notation | — | (text) |
| Text | Variability of MAE over the five training runs | `results/manuscript/seed_sd.csv` | `scripts/imputation/manuscript_results.py` |

### Figures

Figs. 2–18: `python scripts/make_figures.py` (about 5 minutes, no GPU). The file names are those used in the LaTeX source.

| Paper | File in `figures/` | Paper | File in `figures/` |
|---|---|---|---|
| Fig. 1 | `conceptual_figure_v2.png` (drawing, not rebuilt) | Fig. 10 | `fig14_pollution_roses.png` |
| Fig. 2 | `fig01_study_area.png` | Fig. 11 | `fig15_urban_outflow.png` |
| Fig. 3 | `fig04_pm25_pdf.png` | Fig. 12 | `fig16_correlation_matrix.png` |
| Fig. 4 | `fig03a_screening.png` | Fig. 13 | `fig17_correlation_by_hour.png` |
| Fig. 5 | `fig10_diurnal_seasonal.png` | Fig. 14 | `fig_C_conditional.png` |
| Fig. 6 | `fig11_autocorrelation.png` | Fig. 15 | `fig06_peaks_timing.png` |
| Fig. 7 | `fig12_station_agreement.png` | Fig. 16 | `fig09_missing_timing.png` |
| Fig. 8 | `fig13_neighbour_vs_interpolation.png` | Fig. 17 | `fig18_mae_by_gap.png` |
| Fig. 9 | `fig05_weather_pdf.png` | Fig. 18 | `fig19_longest_gap.png` |

### Imputation experiments from scratch (Slurm)

Submit the jobs from this folder. The module and conda lines in the `.sbatch` files are those of UTSA Arc; change them
for your cluster.

```
mkdir -p logs
sbatch scripts/slurm/prepare.sbatch          # 1. fixed splits and artificial gaps -> results/gaps/
sbatch scripts/slurm/baselines.sbatch        # 2. linear, Kalman (12 CPU tasks)
sbatch scripts/slurm/regression.sbatch       #    regression (6 CPU tasks)
sbatch scripts/slurm/deep.sbatch             # 3. BRITS, SAITS (60 GPU tasks)
sbatch scripts/slurm/new_deep.sbatch         #    GRIN, TimeXer, Exformer (90 GPU tasks)
python scripts/imputation/manuscript_results.py   # 4. Tables 12-14, Figs. 16-17
python scripts/analysis/bootstrap_ci.py           #    Table 12 confidence intervals
python scripts/analysis/upper_tail.py             #    Table 16
sbatch scripts/slurm/raw.sbatch              # 5. sensitivity: BRITS, GRIN on unscreened data (60 GPU tasks) -> results/raw/
python scripts/imputation/compare_raw.py     #    Table 15
sbatch scripts/slurm/final.sbatch            # 6. final fills: BRITS, GRIN, 5 seeds (30 GPU tasks)
sbatch scripts/slurm/final_datasets.sbatch   #    -> results/final/PM25_filled_{BRITS,GRIN}.csv
python scripts/imputation/check_final.py
python scripts/analysis/filled_summary.py    #    Table 17
```

You can also run a single run without Slurm, for example
`python scripts/imputation/run_method.py --method brits --split B --station 0032 --seed 1`.
Add `--quick` for a fast smoke test.

What to expect when you rerun:
- **Deep models:** trained on a GPU, so retrained runs can differ slightly from the committed per-seed metrics.
- **Linear, Kalman and regression:** deterministic. They reproduce the committed predictions to within 1e-7 µg/m³ in the
  imputation environment.
- **Bootstrap intervals:** `bootstrap_ci.py` uses a fixed seed (1) and reproduces the paper values exactly.
- **Physics regression:** reproduces the committed results exactly with `requirements.txt`. With newer pandas and
  scikit-learn, the boosted-tree scores move by up to 0.02 in R². The box-model exponent of Station 2 also changes,
  because one day whose mean is 0 is kept or dropped by floating-point rounding.

## Design in brief

- **Splits:** month-blocked (main, code B): 70/10/20 inside every month, with 12-h buffers at the boundaries;
  chronological (code A): 70/10/20 in time order.
- **Artificial test gaps:** 1, 3, 6, 12, 24, 48, 72 and 144 h. They are the same for every method and seed
  (`results/gaps/`). The 727 screened hours are scored separately (scenario `SD3`) against the original EPA values.
- **Inputs (17 channels):**
  - the target's and both neighbors' PM2.5;
  - ERA5 wind (u, v, speed), temperature, dew point, relative humidity, pressure, log boundary-layer height and
    log(1 + rain);
  - hour and day-of-year (sine/cosine) and weekend.
- **Deep models:** 336-h windows, early stopping on validation gaps, and 5 training runs (seeds 1–5) each.

## Station labels

The paper calls the monitors Station 1, 2 and 3. The data and code use their AQS site numbers: 0032 = Station 1,
0059 = Station 2, 1069 = Station 3.

## Citation and licence

See [`CITATION.cff`](CITATION.cff). The journal, year and DOI will be added on publication.
Code: MIT licence. Data and results: CC BY 4.0. See [`../LICENSE`](../LICENSE).

## Data credits

- PM2.5: U.S. EPA Air Quality System. The monitors are operated by TCEQ.
- Weather: Copernicus Climate Change Service, ERA5 hourly data on single levels (doi:10.24381/cds.adbb2d47).
  Contains modified Copernicus Climate Change Service information (2022–2023).

## Questions

For questions about the data or code, contact Abhishek Patil: abhipatil3515@gmail.com
