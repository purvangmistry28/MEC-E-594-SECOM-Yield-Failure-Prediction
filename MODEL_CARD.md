# Model card: SECOM run-failure risk model

This card follows the format of [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) (Mitchell et al., 2019). It describes the single model chosen during development: a **random forest on correlation-filtered sensors**.

> **Summary:** this model ranks production runs by failure risk. On 471 later runs it caught 8 of 26 failures (31%) when reviewing the riskiest 20%, which is above random review (20%) but well short of the 60% target. It is a research result, not a production model.

---

## Model details

| | |
|---|---|
| **Model name** | SECOM Yield Guard: random forest, correlation-filtered sensors |
| **Model version** | 1.0.0 (repository version) |
| **Model type** | Binary classification (1 = run fails the line test, 0 = run passes). The output is a risk score used to rank runs. |
| **Developers** | Group 4, MEC E 594, University of Alberta: Harshit Kanwar, Purvang Mistry, Balaji Mohan, Yiwei Peng |
| **Release date** | 4 December 2026 (research release; not deployed) |
| **Framework** | Python 3.12, scikit-learn 1.8, SHAP 0.54 |
| **Selection rule** | Highest mean average precision across three chronological development windows. Later runs were not used to choose it. |

## Intended use

**Primary use:** rank production runs by estimated failure risk, so process engineers can review the highest-risk runs first, and explain each ranking with SHAP. In this project the model is used for a retrospective feasibility study.

**Intended users:** process and quality engineers, the course team and instructors.

**Out-of-scope uses:**

- Automatically scrapping, stopping or re-routing production. A person must make every decision.
- Safety-critical control.
- Diagnosing the physical cause of failures. SHAP shows association, not cause.
- Use as a calibrated probability, because the scores are not calibrated.
- Use in other fabs, products or time periods without new validation.
- Real-time early warning. When each sensor is measured, and how much lead time the model would give, is unknown.

## Model / data description

### Data used

- **Source:** [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), McCann & Johnston (2008), CC BY 4.0.
- **Size:** 1,567 production runs, 590 anonymous numeric sensors, 104 failures (6.6%), 19 July to 17 October 2008.
- **Split by time:**
  - Development: the earliest 1,096 runs (78 failures).
  - Later evaluation: 471 runs (26 failures, 5.5%) from 26 September 2008 onwards.
- **Preprocessing** (all fitted on training data only):
  - drop sensors with more than 50% missing values or only one distinct value;
  - drop one sensor of each pair with absolute correlation above 0.95;
  - fill remaining gaps with the median;
  - standardize.
- **Known biases in the data:**
  - Failures are rare (about 1 in 15 runs).
  - The failure rate changes strongly over time: 22% in July, 9% in August, 3% in September, 6% in October.
  - Missing-value patterns change between periods.
  - The data come from one fab over three months.
  - Sensors are anonymous, and failure types are merged into one label.

### Features

- **271 sensor readings** (continuous, standardized), kept after training-only filtering. Each one is a separate input. The full list is in `reports/training_metadata.json`.
- **Not used as inputs:** timestamp, label and run ID.
- **Most influential sensors** (mean absolute SHAP value on later runs): Sensor_60, Sensor_206, Sensor_130, Sensor_104 and Sensor_469. Their physical meaning is unknown.
- **Alternatives compared during development:** missing-value indicator features and top-k feature selection (k = 10, 20, 25, 40, 49). Neither was chosen for this model.
- **Compact model:** Sensor_22, 29, 60, 104, 431, 432, 435, 436, 437 and 511.

### Model architecture

A scikit-learn `Pipeline`:

```text
SensorFilter(max_missing=0.5, corr_threshold=0.95)
  → SimpleImputer(strategy="median")
  → StandardScaler()
  → RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                           class_weight="balanced_subsample",
                           max_features="sqrt", random_state=42)
```

`class_weight="balanced_subsample"` gives the rare failures more weight in every tree. All parameters are listed in `reports/shap/manifest.json`.

## Training and evaluation

### Training procedure

```mermaid
flowchart LR
  A["1,567 runs sorted by time"] --> B["Development: first 1,096 runs"]
  A --> C["Later evaluation: last 471 runs"]
  B --> D["3 expanding time windows<br/>2 models × 9 feature sets = 54 fits"]
  D --> E["Select by mean average precision"]
  E --> F["Refit on all development runs and save"]
  F --> G["Score later runs once"]
  C --> G
```

- **Configurations compared:** 18 (logistic regression and random forest × 9 feature sets), each scored on 3 expanding chronological windows.
- **Leakage control:** filtering, imputation, scaling and feature selection are fitted inside each training window.
- **Winner:** the random forest on correlation-filtered sensors had the highest mean development average precision (0.132).
- **Final fit:** the winner was refitted on all 1,096 development runs and saved with its metadata.
- **Environment:** Python 3.12, seed 42; versions in `requirements-lock.txt`.
- **Reproduce with:** `python -m secom.cli train` (see README).

### Evaluation metrics

Failures are rare, so plain accuracy is misleading. A model that always says "pass" is 94% accurate on the later runs.

**Main metric: recall when reviewing the top 20% of runs.** Rank the 471 later runs by score, review the riskiest 20% (95 runs), and count how many of the 26 real failures are in that group.

**Supporting metrics:**

- Average precision, compared with the no-skill level (the failure rate, 0.055).
- ROC AUC.
- Precision and F2.
- The confusion matrix.

**Results on the 471 later runs:**

| Metric | Selected model | Reference |
|---|---:|---|
| Recall when reviewing the top 20% | **30.8%** (8 / 26) | Random review: 20% · target: 60% |
| Precision of flagged runs | 8.4% | Failure rate: 5.5% |
| Average precision | 0.064 | No skill: 0.055 |
| ROC AUC | 0.534 | Chance: 0.5 |
| F2 | 0.201 | |
| Runs flagged | 95 / 471 (20.2%) | A strict 20% cap (94 runs) gives the same recall |
| TN / FP / FN / TP | 358 / 87 / 18 / 8 | |

![Later evaluation ROC and precision-recall curves](reports/figures/later_curves.png)

![Confusion matrix for the selected model](reports/figures/confusion_matrix.png)

**Review budget sensitivity:**

| Share of runs reviewed | 5% | 10% | 20% |
|---|---:|---:|---:|
| Failures caught | 0 / 26 | 2 / 26 | 8 / 26 |

### Baseline comparison

![Selected model vs baselines and compact model](reports/figures/model_comparison.png)

| Model (later runs) | Sensors | ROC AUC | Avg. precision | Recall @ 20% | Precision |
|---|---:|---:|---:|---:|---:|
| Logistic regression, cleaned (baseline) | 444 | 0.594 | 0.070 | 23.1% | 6.3% |
| Random forest, cleaned (baseline) | 444 | 0.555 | 0.064 | 26.9% | 7.4% |
| **Random forest, correlation-filtered (selected)** | **271** | 0.534 | 0.064 | **30.8%** | **8.4%** |
| Random forest, top-10 (compact) | 10 | 0.604 | 0.106 | 26.9% | 7.4% |

**Random 5-fold CV vs chronological testing:**

| Model | Random 5-fold CV | Later runs |
|---|---:|---:|
| Random forest | ROC AUC 0.734 ± 0.018, recall 48% | ROC AUC 0.555 |
| Logistic regression | ROC AUC 0.662 ± 0.042 | ROC AUC 0.594 |

Random CV mixes past and future runs, so it overstates how the model would perform on future production.

**How to read these results:**

- **Selected model:** it catches the most failures on later runs, but its ranking quality (AUC and average precision) is close to chance.
- **Compact model:** it has better ranking scores and needs only 10 sensors.
- **Differences between models:** with only 26 failures, small differences are not statistically meaningful.
- **No switching after testing:** we did not swap models based on the later results, because that would bias the evaluation.

### Explainability (SHAP)

Tree SHAP explains the saved model without retraining it. The SHAP values plus the base value were checked numerically to reproduce the model's failure scores.

![Global SHAP summary](reports/shap/global_summary.png)

| Caught failure | False alarm | Missed failure |
|---|---|---|
| ![](reports/shap/caught_failure.png) | ![](reports/shap/false_alert.png) | ![](reports/shap/missed_failure.png) |

The plots show values after preprocessing (standardized units). Contributions describe what the model relies on, not physical causes.

## Ethical considerations

**Fairness and bias**

- The data contain no people, so demographic fairness does not apply.
- The main bias is time: the model learns from a period whose failure rate and sensor behaviour differ from later periods.
- **Mitigations so far:**
  - chronological evaluation;
  - class-weighted training;
  - metrics that account for rare failures;
  - reporting drift diagnostics.
- **When metadata are available,** performance should be checked by product, tool and failure type.

**Privacy**

- The data contain no personal information.
- However, real sensor data are confidential process know-how, so access to data, models and reports should be restricted. Raw data are not committed to this repository.

**Security**

- The workbook loader rejects malformed schemas, non-numeric values and infinite readings.
- Models are saved with `joblib`, which can run code when a file is loaded, so load only trusted model files.
- In production, data and models should be versioned with access control and audit logs, so that tampering cannot hide real defects.

**Accountability**

- The model only prioritizes runs for review, and an engineer makes every decision.
- False alarms cost review time, and missed failures still reach the end of the line.

## Limitations and recommendations

### Known limitations

- **Weak performance on later runs:** ROC AUC is about 0.53, and recall at 20% review is 31%, compared with the 60% target.
- **Small evaluation set:** only 26 later failures, so all later metrics are uncertain.
- **Drift:** the failure rate and sensor behaviour change over time, and the model does not adapt.
- **Later runs not fully independent:** they were looked at during earlier project phases, so they are not a perfectly untouched test set.
- **Scores are not calibrated probabilities.** The 20% review rule ranks a batch of runs; it is not a fixed threshold for live use.
- **Anonymous sensors:** results cannot be linked to physical process steps.
- **Unknown timing:** it is unknown whether each sensor is available early enough to act on.

### Recommendations for use

- Use it only as a research tool or in a **read-only shadow trial** where engineers see the rankings and the decisions stay manual.
- Before any real use:
  - collect new, independent later data;
  - check sensor timing;
  - retrain on recent windows;
  - calibrate the scores;
  - monitor drift and review workload.
- Always show the SHAP explanation with each flag, and never use the score to scrap material automatically.
- Consider the 10-sensor compact model where collecting many sensors is costly.

## Additional information

**References**

- McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305
- Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAT\* '19*. https://arxiv.org/abs/1810.03993
- Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

**License:** the dataset is CC BY 4.0 (UCI, attribution required). The code and model license has not yet been chosen by the team.

**Contact:** Group 4, MEC E 594, University of Alberta. Please open an issue on this GitHub repository.
