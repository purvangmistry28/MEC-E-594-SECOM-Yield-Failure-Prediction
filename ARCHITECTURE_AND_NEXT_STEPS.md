# Architecture and next steps

This document covers:

- how the current research pipeline works;
- how the model could be deployed in a fab: where data come from, how runs are scored, and how results reach engineers;
- what should happen next.

The deployment part is a vision only; no factory integration is built.

## 1. Current research pipeline (implemented)

```mermaid
flowchart TD
  A[("SECOM_data.xlsx<br/>1,567 runs × 590 sensors")] --> B["data.py<br/>Schema checks · sort by time · fingerprints"]
  B --> C["Development runs<br/>(earliest 1,096)"]
  B --> D["Later runs<br/>(last 471, held out)"]
  C --> E["experiment.train<br/>3 expanding time windows<br/>18 configurations"]
  E --> F["core.py pipeline<br/>filter → impute → scale → model<br/>(fitted on training window only)"]
  F --> G["Select best overall + best compact<br/>by development average precision"]
  G --> H[("artifacts/<br/>model.joblib · compact_model.joblib · metadata.json")]
  H --> I["experiment.evaluate<br/>score later runs once"]
  D --> I
  I --> J["reporting.py<br/>metrics · curves · confusion matrix · drift"]
  H --> K["explain.py<br/>Tree SHAP global + per-run"]
  D --> K
  J --> L[("reports/")]
  K --> L
```

| Module | Responsibility |
|---|---|
| `data.py` | Loads and validates the workbook; makes chronological splits that keep equal timestamps together |
| `core.py` | `SensorFilter`, model factory, metrics, top-20% review policies |
| `experiment.py` | Development comparison, model selection, saving, later evaluation, random-CV benchmark, input audit |
| `reporting.py` | ROC/PR curves, confusion matrix, drift diagnostics |
| `explain.py` | Tree SHAP with an additivity check |
| `cli.py` | `audit`, `train`, `evaluate`, `benchmark`, `explain` commands |

The notebooks in `research/` import this library rather than copying its logic.

## 2. Deployment vision (not implemented)

### 2.1 System overview

```mermaid
flowchart TB
  subgraph FAB["Fab data sources"]
    S1["Tool sensors / FDC"]
    S2["Process historian"]
    S3["MES<br/>(run ID, lot, product, tool)"]
    S4["Final line test<br/>(pass / fail, delayed)"]
  end

  subgraph DATA["Data layer"]
    I["Ingestion job<br/>(read-only)"]
    V["Schema & availability checks"]
    FS[("Feature store<br/>run × sensor table")]
    LB[("Label store")]
  end

  subgraph ML["Model layer"]
    R[("Model registry<br/>versioned pipeline + metadata")]
    SC["Scoring service<br/>risk score + SHAP"]
    MON["Monitoring<br/>drift · recall · workload"]
    TR["Retraining pipeline<br/>(same library: secom.cli train)"]
  end

  subgraph USERS["Delivery to end users"]
    Q["Engineer review queue<br/>top-risk runs + top sensors"]
    N["Alert<br/>(email / Teams)"]
    D["Weekly report<br/>for quality managers"]
  end

  S1 --> I
  S2 --> I
  S3 --> I
  I --> V --> FS
  S4 --> LB
  FS --> SC
  R --> SC
  SC --> Q
  SC --> N
  SC --> D
  Q -->|"engineer decision + notes"| LB
  LB --> MON
  SC --> MON
  MON -->|"drift or recall drop"| TR
  FS --> TR
  LB --> TR
  TR -->|"validated new version"| R
```

### 2.2 How it would work

1. **Pull the data.**
   - An ingestion job reads sensor values for each finished run from the tool sensors and process historian. It reads run, lot, product and tool information from the MES.
   - Access is read-only: the system never writes back to factory control systems.
2. **Validate it.**
   - The same checks as `data.py` run here: expected sensors, numeric values, no infinite readings.
   - It also confirms each sensor was measured before the point where an intervention is still possible.
   - Runs that fail the checks go to a "data issue" queue. They are never silently marked safe.
3. **Store it.**
   - Validated rows go into a feature store, one row per run.
   - Final-test results arrive later and go into a label store.
4. **Score each batch.**
   - The scoring service loads the current approved model from the registry and scores the batch of runs.
   - It ranks the runs, flags the riskiest share that the engineering team can review (for example 20%), and computes SHAP explanations for flagged runs.
5. **Deliver the results.**
   - **Engineers** see a review queue: run ID, risk rank and score, and the top 3–5 sensors behind the flag, compared with their normal range.
   - **Alerts** notify on-shift engineers when new high-risk runs appear.
   - **Managers** get a weekly summary: runs flagged, failures caught and missed, false-alarm rate, and drift indicators.
6. **Keep a human in the loop.**
   - Engineers decide what to do (inspect, re-measure, hold the lot, or ignore) and record that decision.
   - The model never scraps or stops material on its own.
7. **Monitor and retrain.**
   - When test results arrive, monitoring compares predictions with outcomes. It tracks recall at the review budget, the false-alarm rate, the reviewers' workload, and sensor or missing-value drift.
   - A retraining job reuses this repository's `train` command on a recent window when:
     - drift is detected;
     - recall falls below an agreed level;
     - a set retraining interval has passed.
   - A new version goes into the registry only after it beats the current model on a fresh hold-out and an engineer approves it. Rollback to the previous version is always possible.

### 2.3 Scoring sequence

```mermaid
sequenceDiagram
  participant MES as MES / Historian
  participant ING as Ingestion + checks
  participant SC as Scoring service
  participant REG as Model registry
  participant ENG as Process engineer
  participant MON as Monitoring

  MES->>ING: Sensor values for completed runs
  ING->>ING: Validate schema and sensor timing
  ING->>SC: Clean batch of runs
  SC->>REG: Load approved model version
  SC->>SC: Score, rank, flag top review share, compute SHAP
  SC->>ENG: Review queue with scores and top sensors
  ENG->>MON: Decision and notes
  MES->>MON: Final test result (days later)
  MON->>MON: Update recall, false alarms, drift
  MON-->>REG: Trigger retraining if thresholds breached
```

### 2.4 Suggested technology (illustrative)

| Layer | Example choice |
|---|---|
| Scheduling | Airflow or a simple cron job |
| Feature and label store | PostgreSQL or a data lake table (Parquet) |
| Model registry and tracking | MLflow |
| Scoring service | Python batch job or FastAPI, reusing `src/secom` |
| Monitoring | Scheduled job writing to a dashboard (e.g. Power BI or Grafana) |
| Delivery | Review queue in an existing MES or quality tool; email or Teams alerts |

## 3. Project scope status

| Objective | Status |
|---|---|
| ≥ 60% recall when reviewing ≤ 20% of runs | **Not met.** 31% (selected model) and 27% (compact model) on later runs |
| Use fewer than 50 sensors | **Met.** The compact model uses 10 sensors |
| Missing-value-aware features | Implemented and compared; not selected |
| Explain individual alerts with SHAP | Implemented: global summary plus caught, false-alarm and missed examples |
| Generalize over time | Evaluated with time-ordered splits; generalization **not** achieved |
| Reproducibility | Library + CLI, tests, CI workflow, pinned versions, data fingerprints |
| ROI | Hypothetical scenarios only; no realized savings |

## 4. Next steps

1. **Get more and newer data.** Independent later runs, plus product, tool and failure-type metadata and real sensor timestamps. The current later set has already been examined.
2. **Tackle drift.**
   - Train on recent sliding windows rather than all history.
   - Add drift detection and scheduled retraining.
   - Test whether a recent-window model holds up across months.
3. **Try stronger models in a pre-planned study** (using development data only):
   - gradient boosting (XGBoost or LightGBM) with limited tuning;
   - resampling such as SMOTE inside the pipeline;
   - score calibration.
4. **Quantify uncertainty.** Bootstrap confidence intervals for recall and average precision, given only 26 later failures.
5. **Check operational fit.**
   - Confirm that the selected sensors are available early enough to act on.
   - Agree a realistic review budget with engineers.
   - Estimate the real cost of false alarms and missed failures.
6. **Run a shadow pilot.** Only after adequate validation: run the scorer read-only alongside normal operations, and record scores, explanations, engineer actions and outcomes. Use this to measure real recall, workload and savings before any operational use.
