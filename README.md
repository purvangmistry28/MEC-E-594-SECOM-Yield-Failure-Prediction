# SECOM Yield Guard: predicting semiconductor run failures

**Group 4 · MEC E 594 Applied Machine Learning for Engineers · University of Alberta · v1.0.0**

A semiconductor fab records 590 sensor signals for every production run but only learns whether a run failed at the final line test. This project asks whether those in-process signals can rank runs by failure risk, so engineers can review the riskiest ones first.

The repository contains a reusable Python library (`src/secom`) for data validation, feature engineering, training, evaluation and SHAP explanations; a command-line interface; automated tests; and the research notebooks.

| Document | What it covers |
|---|---|
| [README.md](README.md) | Overview, repository layout, how to run training and evaluation |
| [MODEL_CARD.md](MODEL_CARD.md) | Model card for the selected model (Random forest, correlation-filtered) |
| [ARCHITECTURE_AND_NEXT_STEPS.md](ARCHITECTURE_AND_NEXT_STEPS.md) | How the pipeline works, a deployment vision, and next steps |

## Results at a glance

![Model comparison on later runs](reports/figures/model_comparison.png)

| | Selected model (RF, 271 sensors) | Compact model (RF, 10 sensors) |
|---|---|---|
| Failures caught when reviewing 20% of later runs | **8 / 26 (31%)** | 7 / 26 (27%) |
| Average precision (no-skill = 0.055) | 0.064 | 0.106 |
| ROC AUC (chance = 0.5) | 0.53 | 0.60 |

- **Random cross-validation looks promising** (RF ROC AUC 0.73), but it mixes past and future runs.
- **On later, unseen runs, performance drops to near chance.** The process changes over time (failure rate went from 22% in July to 3% in September), and this drift is the main obstacle.
- **The 60% recall target is not met.** The goal of using fewer than 50 sensors is met by the 10-sensor compact model.
- **Conclusion:** sensor data alone, from three months of one fab, is not yet enough for a dependable early-warning system. The [next steps](ARCHITECTURE_AND_NEXT_STEPS.md#4-next-steps) describe what would be needed.

## Repository layout

```text
.
├── src/secom/                 # Reusable library (graded code)
│   ├── data.py                # Workbook loading, schema checks, chronological splits
│   ├── core.py                # Sensor filtering, model factory, metrics, review policies
│   ├── experiment.py          # Training/model selection, evaluation, random CV, data audit
│   ├── explain.py             # Tree SHAP explanations (global + individual runs)
│   ├── reporting.py           # ROC/PR curves, confusion matrix, drift diagnostics
│   └── cli.py                 # Command-line entry point
├── tests/test_pipeline.py     # Leakage, split, policy, serialization and SHAP checks
├── research/                  # Notebooks (exploration; not part of the graded library)
│   ├── SECOM_Final_Clean.ipynb  # Full analysis with saved outputs
│   └── run_pipeline.ipynb       # Runs the library from Jupyter/Colab
├── reports/                   # Results produced by the library
│   ├── figures/               # Evaluation plots used in the model card
│   ├── shap/                  # SHAP plots and contribution tables
│   └── notebook_run/          # Outputs of the research notebook (for cross-checking)
├── data/raw/                  # Put SECOM_data.xlsx here (not committed)
├── .github/workflows/checks.yml  # Runs the tests on every push
├── pyproject.toml
└── requirements-lock.txt
```

## Data

- **Source:** [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom), McCann & Johnston (2008), [DOI 10.24432/C54305](https://doi.org/10.24432/C54305), licensed CC BY 4.0.
- **Size:** 1,567 production runs, 590 anonymous sensors, 104 failures (6.6%), 19 July to 17 October 2008.
- **Format expected:** an Excel workbook with a sheet named `SECOM` containing `Timestamp`, `Label` (-1 = pass, +1 = fail) and `Sensor_1` … `Sensor_590`.
- Place the file at `data/raw/SECOM_data.xlsx`. Raw data and trained models are not committed (see `.gitignore`).

## Quick start

Requires Python 3.12 or newer.

```bash
git clone <this-repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
```

## Training and evaluation

Run the steps in this order. Each one writes its results to the folder given by `--out`.

```bash
# 1. Check the input file (schema, fingerprints, package versions)
python -m secom.cli audit --data data/raw/SECOM_data.xlsx --out reports

# 2. Train: compare 18 configurations on 3 chronological windows, select and save models
python -m secom.cli train --data data/raw/SECOM_data.xlsx --out artifacts

# 3. Evaluate the saved models on the later (held-out) runs
python -m secom.cli evaluate --data data/raw/SECOM_data.xlsx --artifacts artifacts --out reports

# 4. Optional: random 5-fold cross-validation benchmark
python -m secom.cli benchmark --data data/raw/SECOM_data.xlsx --out reports

# 5. Explain the selected model with SHAP
python -m secom.cli explain --data data/raw/SECOM_data.xlsx --artifacts artifacts --out reports/shap
```

| Step | What it does |
|---|---|
| `train` | Sorts runs by time. The earliest 70% (1,096 runs) are for development; the rest (471 runs) are held out. Compares logistic regression and random forest across 9 feature sets on 3 expanding time windows (54 fits). Picks the best overall model and the best compact (<50 sensor) model by average precision, refits them on all development data and saves them to `artifacts/`. |
| `evaluate` | Loads the saved models without refitting and scores the 471 later runs. Flags the riskiest 20% of runs and reports recall, precision, ROC AUC, average precision, confusion matrix and drift diagnostics. |
| `benchmark` | Random stratified 5-fold CV for comparison only. It is not used for model selection. |
| `explain` | Tree SHAP for 80 later runs plus one caught failure, one false alarm and one missed failure. Checks that SHAP values add up to the model's scores. |
| `audit` | Records file hash, sensor order and package versions for reproducibility. |

**In a notebook or Colab:** open `research/run_pipeline.ipynb` from the repository root. It runs the same commands and imports the library, so no logic is duplicated in the notebook.

## How the pipeline avoids data leakage

- **Time-ordered splits.** Runs are sorted by timestamp, and runs with the same timestamp always stay on the same side of a split.
- **Fitted on training data only.** Sensor filtering (more than 50% missing, constant, or correlation above 0.95), median imputation, scaling and top-k selection are all scikit-learn pipeline steps, fitted only on the training window.
- **Model chosen before testing.** Model selection uses development windows only. The later runs are used once, after both models are frozen.
- **Not used as predictors:** labels, timestamps and run IDs.

The tests in `tests/` check these rules automatically.

## Reproducibility

- Recorded environment: Python 3.12, with package versions in `requirements-lock.txt`. Fixed random seed: 42.
- Reference workbook SHA-256: `c32faa52d41f2272f227d2377c504e10c5e47a793e038d85040f149abe3d178e`.
- `reports/training_metadata.json` stores the selected features, model parameters and data fingerprints.
- `reports/final_verification.json` confirms that the research notebook and the library produce the same results.

## Team

Harshit Kanwar · Purvang Mistry · Balaji Mohan · Yiwei Peng

## License and attribution

Dataset: UCI SECOM, CC BY 4.0, with attribution to McCann & Johnston (2008). Code and model license: not yet chosen by the team. Questions: please open a GitHub Issue on this repository.
