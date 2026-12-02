# Lightweight explainable ML for IoT botnet detection (N-BaIoT)

Code for the BICT Honours minor dissertation *Evaluating Lightweight Explainable Machine
Learning Models for IoT Botnet Detection in Resource-Constrained Environments*
(Gift Onwusaka, University of Mpumalanga). It implements the methodology in Chapter 3
and produces every number and figure that Chapters 4 and 5 report.

## Running on Google Colab

Open `run_on_colab.ipynb` in Colab and follow its cells. It installs the extra libraries,
downloads and extracts N-BaIoT, and runs every stage, saving results to Google Drive. Colab
cannot run Docker, so the efficiency stage uses `--backend colab` (see `06_run_constrained.py`).
Run the whole efficiency stage in a single Colab session: Colab assigns different CPU types to
different sessions, and timings from different sessions should not be mixed.

## 1. Set up (own computer)

```bash
# Python 3.11 or newer (tested with 3.13)
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download N-BaIoT from the UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/442) into `data/raw/`. On UCI each device folder
holds `benign_traffic.csv`, `gafgyt_attacks.rar` and (for seven of the nine devices)
`mirai_attacks.rar`. Extract each RAR into a folder with the archive's name, for example
with 7-Zip's "Extract to gafgyt_attacks\\", so you end up with
`Danmini_Doorbell/gafgyt_attacks/combo.csv` and `Danmini_Doorbell/mirai_attacks/udp.csv`.
The folder name matters because `scan.csv` and `udp.csv` exist in both botnets.
The flat Kaggle layout (`1.benign.csv`, `1.mirai.udp.csv`, ...) also works.
Expect 89 traffic files and 7,062,606 rows in total.

For the constrained measurements install Docker Desktop (Windows/macOS) or Docker
Engine (Linux) and build the image once: `docker build -t nbaiot-xai .`

## 2. Run, in order

| Step | Command | What it does | Chapter 3 section |
|---|---|---|---|
| 0 | `python 00_environment.py` | Records hardware, OS and library versions | 3.12 |
| 1 | `python 01_data_understanding.py` | Records SHA-256 checksums, class counts, missing values, global exact duplicates | 3.5.4, 3.6.1, 3.6.2 |
| 1b | `python 01_data_understanding.py --verify` | Run before every later session: stops if any file changed | 3.5.4 |
| 2 | `python 02_prepare_splits.py` | Class-proportional sample of deduplicated rows, stratified 70/15/15 split | 3.5.5 |
| 3 | `python 03_train_models.py` | RFE feature count, Grid Search, holdout check, test evaluation, serialized models | 3.6.3 to 3.7, 3.10 |
| 4 | `python 04_statistics.py` | Friedman, Wilcoxon with Holm, effect sizes | 3.11 |
| 5 | `python 06_run_constrained.py --backend docker` | Size, training time, latency, memory, SHAP and LIME cost at 1 core / 512 MB | 3.9 |
| 6 | `python 07_explainability.py` | Global importance, LIME/SHAP stability, SHAP-LIME agreement | 3.8 |
| 7 | `python 08_figures.py` | Figures and `results/chapter4_values.md` | 4, 5 |

`05_measure_worker.py` is not run by hand: step 5 starts it once per configuration in
a fresh, limited container. Linux users without Docker can use `--backend systemd`;
on Google Colab use `--backend colab`.
`--backend none` removes the limits and is only for testing the code.

## 3. Settings you may need to change

All settings are in `config.py`. The two that matter most:

* `SAMPLE_FRACTION` (default 0.05). N-BaIoT has about seven million rows. Grid Search
  with RFE and SMOTE inside every fold is not feasible on the full data on a laptop,
  so a class-proportional sample of the deduplicated rows is used. Raise it if your
  machine allows. Report the value you used in Section 4.3.
* `STAT_CV_REPEATS` (default 2). With five folds the exact Wilcoxon test can never give
  p < 0.05, so the five-fold procedure is repeated to give ten paired scores.

## 4. Outputs

`results/` holds CSV and JSON files for every table in Chapters 4 and 5;
`results/figures/` holds the figures; `artifacts/` holds the serialized models.

## 5. Testing the code without the real data

```bash
python tests/make_synthetic.py /tmp/nbaiot_synth
NBAIOT_RAW_DIR=/tmp/nbaiot_synth NBAIOT_SAMPLE_FRACTION=1.0 python 01_data_understanding.py
```
then continue with the other steps (use `--backend none`). Synthetic numbers are
meaningless; delete `results/`, `artifacts/`, `data/processed/` and `.cache/` before the
real run.
