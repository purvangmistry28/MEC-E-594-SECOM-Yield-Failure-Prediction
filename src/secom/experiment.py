"""Reproduce random baselines, development selection and later evaluation."""
from pathlib import Path
import json
import hashlib
import shutil
import platform
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .core import make_model, metrics, selected_names, batch_alerts, NAMES, SEED, FEATURE_SETS, feature_counts, strict_batch_alerts
from .data import load_workbook, chronological_splits, file_hash


def train(data, out):
    """Select using development AP and persist a development-fitted model."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d, X, y = load_workbook(data)
    dev, later, splits = chronological_splits(d)
    rows = []
    for name in NAMES:
        for features in FEATURE_SETS:
            for fold, (tr, va) in enumerate(splits, 1):
                if y.iloc[tr].nunique() < 2:
                    raise ValueError("Development training window needs both classes.")
                model = make_model(name, features).fit(X.iloc[tr], y.iloc[tr])
                p = model.predict_proba(X.iloc[va])[:, 1]
                rows.append(dict(Model=name, Feature_set=features, Window=fold,
                    Features=len(selected_names(model)), **feature_counts(model), Train_runs=len(tr),
                    Validation_runs=len(va), Failures=int(y.iloc[va].sum()),
                    **metrics(y.iloc[va], p, batch_alerts(p))))
    study = pd.DataFrame(rows)
    study.to_csv(out / "development_folds.csv", index=False)
    comparison = study.groupby(["Model", "Feature_set"], as_index=False).agg(
        Mean_AP=("Average_precision", "mean"), SD_AP=("Average_precision", "std"),
        Mean_ROC_AUC=("ROC_AUC", "mean"), Mean_recall_at_20pct=("Recall", "mean"),
        Mean_features=("Features", "mean"))
    comparison = comparison.sort_values(["Mean_AP", "Model", "Feature_set"],
        ascending=[False, True, True]).reset_index(drop=True)
    comparison.to_csv(out / "development_comparison.csv", index=False)
    compact = comparison[comparison.Feature_set.isin(['top_10','top_20','top_25','top_40','top_49'])]
    compact.to_csv(out / 'compact_comparison.csv', index=False)
    compact_name, compact_features = compact.iloc[0][['Model','Feature_set']]
    compact_model = make_model(compact_name, compact_features).fit(X.iloc[dev], y.iloc[dev])
    joblib.dump(compact_model, out / 'compact_model.joblib')
    name, features = comparison.loc[0, ["Model", "Feature_set"]]
    model = make_model(name, features).fit(X.iloc[dev], y.iloc[dev])
    # Thresholds calibrated on the last development window; explicitly exploratory.
    tr, va = splits[-1]
    calibration = make_model(name, features).fit(X.iloc[tr], y.iloc[tr])
    p = calibration.predict_proba(X.iloc[va])[:, 1]
    candidates = np.r_[0., np.unique(p), np.nextafter(1., 2.)]
    policies = []
    for missed in [1000, 5000, 25000]:
        costs = [penalty(y.iloc[va], p >= t, missed) for t in candidates]
        threshold = candidates[np.flatnonzero(np.asarray(costs) == min(costs))[-1]]
        policies.append(dict(missed=missed, false_alert=250, review=50,
                             threshold=float(threshold)))
    metadata = dict(repository_version="1.0.0", model=name, feature_set=features, seed=SEED,
        compact_model=compact_name, compact_feature_set=compact_features,
        compact_selected_features=selected_names(compact_model).tolist(),
        feature_counts=feature_counts(model), sensor_order=X.columns.tolist(),
        sensor_order_sha256=hashlib.sha256('\n'.join(X.columns).encode()).hexdigest(),
        content_sha256=hashlib.sha256(pd.util.hash_pandas_object(
            d[['Timestamp','Label'] + X.columns.tolist()], index=False).values.tobytes()).hexdigest(),
        estimator_parameters=model.named_steps['model'].get_params(),
        dataset_sha256=file_hash(data), development_rows=len(dev), later_rows=len(later),
        development_end=str(d.Timestamp.iloc[dev].max()),
        later_start=str(d.Timestamp.iloc[later].min()),
        selected_features=selected_names(model).tolist(), policies=policies,
        status="retrospective research only; later data previously examined",
        python=platform.python_version(), packages={k: importlib.metadata.version(k)
            for k in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]})
    joblib.dump(model, out / "model.joblib")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Development selected: {name} / {features}; {feature_counts(model)}")
    return metadata


def penalty(y, flags, missed, false_alert=250, review=50):
    y, flags = np.asarray(y), np.asarray(flags, dtype=bool)
    return int(missed * np.sum((y == 1) & ~flags)
        + false_alert * np.sum((y == 0) & flags) + review * flags.sum())


def evaluate(data, artifacts, out):
    """Evaluate fixed development selection; never reselect on later labels."""
    artifacts, out = Path(artifacts), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((artifacts / "metadata.json").read_text())
    for filename in ['development_folds.csv','development_comparison.csv','compact_comparison.csv']:
        if (artifacts / filename).resolve() != (out / filename).resolve():
            shutil.copyfile(artifacts / filename, out / filename)
    if file_hash(data) != meta["dataset_sha256"]:
        raise ValueError("Dataset hash differs from the training workbook.")
    d, X, y = load_workbook(data)
    dev, later, _ = chronological_splits(d)
    # Load only artifacts you produced or trust: joblib is executable serialization.
    selected = joblib.load(artifacts / "model.joblib")
    compact_model = joblib.load(artifacts / 'compact_model.joblib')
    compact_chosen = (meta['compact_model'], meta['compact_feature_set'])
    configs = [("Logistic regression", "cleaned"), ("Random forest", "cleaned")]
    chosen = (meta["model"], meta["feature_set"])
    if chosen not in configs:
        configs.append(chosen)
    if compact_chosen not in configs:
        configs.append(compact_chosen)
    rows, predictions, strict_rows = [], [], []
    for name, features in configs:
        if (name, features) == chosen:
            model = selected
        elif (name, features) == compact_chosen:
            model = compact_model
        else:
            model = make_model(name, features).fit(X.iloc[dev], y.iloc[dev])
        p = model.predict_proba(X.iloc[later])[:, 1]
        key = f"{name} / {features}"
        strict_rows.append(dict(Configuration=key, **feature_counts(model),
            **metrics(y.iloc[later], p, strict_batch_alerts(p))))
        rows.append(dict(Configuration=key, Features=len(selected_names(model)), **feature_counts(model),
                         **metrics(y.iloc[later], p, batch_alerts(p))))
        predictions.extend(dict(Row=int(i), Timestamp=str(d.Timestamp.iloc[i]),
            Label=int(y.iloc[i]), Probability=float(v), Configuration=key)
            for i, v in zip(later, p))
        if (name, features) == chosen:
            selected_p = p
    pd.DataFrame(rows).to_csv(out / "later_metrics.csv", index=False)
    pd.DataFrame(strict_rows).to_csv(out / 'later_strict_cap_metrics.csv', index=False)
    (out / 'training_metadata.json').write_text(json.dumps(meta, indent=2))
    pd.DataFrame(predictions).to_csv(out / "later_predictions.csv", index=False)
    pd.DataFrame([dict(Batch_alert_budget=q,
        **metrics(y.iloc[later], selected_p, batch_alerts(selected_p, q)))
        for q in [.05, .10, .20]]).to_csv(out / "budget_sensitivity.csv", index=False)
    pd.DataFrame([dict(Missed_failure_CAD=p["missed"], Frozen_threshold=p["threshold"],
        Later_modeled_penalty_CAD=penalty(y.iloc[later], selected_p >= p["threshold"], p["missed"]),
        Always_pass_penalty_CAD=p["missed"] * int(y.iloc[later].sum()),
        **metrics(y.iloc[later], selected_p, selected_p >= p["threshold"]))
        for p in meta["policies"]]).to_csv(out / "fixed_threshold_sensitivity.csv", index=False)
    from .reporting import plots_and_diagnostics
    plots_and_diagnostics(d, X, y, dev, later, predictions, chosen, out)
    print(pd.DataFrame(rows).to_string(index=False))


def random_benchmark(data, out):
    """Retrospective random CV, deliberately separate from chronological selection."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _, X, y = load_workbook(data)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name in NAMES:
        for fold, (tr, va) in enumerate(cv.split(X, y), 1):
            model = make_model(name).fit(X.iloc[tr], y.iloc[tr])
            p = model.predict_proba(X.iloc[va])[:, 1]
            rows.append(dict(Model=name, Fold=fold, Features=len(selected_names(model)),
                             **metrics(y.iloc[va], p, batch_alerts(p))))
    df = pd.DataFrame(rows)
    df.to_csv(out / "random_folds.csv", index=False)
    df.groupby("Model")[["ROC_AUC", "Average_precision", "Precision", "Recall", "F2", "Alert_rate"]].agg(["mean", "std"]).to_csv(out / "random_summary.csv")
    print("Saved retrospective random benchmark.")


def audit(data, out):
    """Record the actual input and environment to investigate Colab differences."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d, X, y = load_workbook(data)
    result = dict(workbook_sha256=file_hash(data), rows=len(X), sensors=X.shape[1],
        failures=int(y.sum()), seed=SEED, python=platform.python_version(),
        sensor_order_sha256=hashlib.sha256('\n'.join(X.columns).encode()).hexdigest(),
        content_sha256=hashlib.sha256(pd.util.hash_pandas_object(
            d[['Timestamp','Label'] + X.columns.tolist()], index=False).values.tobytes()).hexdigest(),
        packages={k:importlib.metadata.version(k) for k in
                  ['numpy','pandas','scipy','scikit-learn','joblib']},
        notes='Content fingerprint uses pandas hashing; compare under the recorded package versions.')
    (out / 'input_audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
