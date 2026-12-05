"""Explain a saved random forest without refitting or selecting on later labels."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from .core import selected_names, feature_counts, batch_alerts, SEED
from .data import load_workbook, chronological_splits, file_hash


def failure_shap(estimator, values):
    """Return class-1 SHAP contributions and verify probability reconstruction."""
    import shap
    if not isinstance(estimator, RandomForestClassifier):
        raise TypeError('Tree explanations here require a fitted random forest.')
    failure_class = int(np.flatnonzero(estimator.classes_ == 1)[0])
    explainer = shap.TreeExplainer(estimator,
        feature_perturbation='tree_path_dependent', model_output='raw')
    raw = explainer.shap_values(values)
    contributions = (np.asarray(raw[failure_class]) if isinstance(raw, list)
                     else np.asarray(raw)[:, :, failure_class])
    base = float(np.asarray(explainer.expected_value)[failure_class])
    np.testing.assert_allclose(base + contributions.sum(axis=1),
        estimator.predict_proba(values)[:, failure_class], atol=1e-5, rtol=1e-5)
    return contributions, base


def explain(data, artifacts, out):
    """Save global/local explanations for the development-selected favorite."""
    import shap
    artifacts, out = Path(artifacts), Path(out)
    meta = json.loads((artifacts / 'metadata.json').read_text())
    if file_hash(data) != meta['dataset_sha256']:
        raise ValueError('Dataset hash differs from the training workbook.')
    # Only load artifacts produced locally or obtained from a trusted source.
    model = joblib.load(artifacts / 'model.joblib')
    if selected_names(model).tolist() != meta['selected_features']:
        raise ValueError('Artifact feature names do not match training metadata.')
    if model.steps[-1][1].get_params() != meta['estimator_parameters']:
        raise ValueError('Artifact parameters do not match training metadata.')
    d, X, y = load_workbook(data)
    _, later, _ = chronological_splits(d)
    transformed = np.asarray(model[:-1].transform(X.iloc[later]), dtype=float)
    names = selected_names(model).tolist()
    estimator = model.steps[-1][1]
    class_index = int(np.flatnonzero(estimator.classes_ == 1)[0])
    p = model.predict_proba(X.iloc[later])[:, class_index]
    flags, actual = batch_alerts(p), y.iloc[later].to_numpy()
    masks = {'caught_failure': (actual == 1) & (flags == 1),
             'false_alert': (actual == 0) & (flags == 1),
             'missed_failure': (actual == 1) & (flags == 0)}
    examples = {}
    for name, mask in masks.items():
        positions = np.flatnonzero(mask)
        if len(positions):
            examples[name] = int(positions[np.argmax(p[positions])])
    global_positions = np.random.default_rng(SEED).choice(
        len(later), size=min(80, len(later)), replace=False).tolist()
    positions = list(dict.fromkeys(global_positions + list(examples.values())))
    values = transformed[positions]
    contributions, base = failure_shap(estimator, values)
    explanations = shap.Explanation(values=contributions,
        base_values=np.full(len(values), base), data=values, feature_names=names)
    out.mkdir(parents=True, exist_ok=True)
    n_global = len(global_positions)
    importance = pd.DataFrame({'Feature': names,
        'Mean_absolute_SHAP': np.abs(contributions[:n_global]).mean(axis=0)}
        ).sort_values('Mean_absolute_SHAP', ascending=False)
    importance.to_csv(out / 'global_importance.csv', index=False)
    shap.plots.beeswarm(explanations[:n_global], max_display=15, show=False)
    plt.title('Failure-score explanations: sampled later runs')
    plt.tight_layout()
    plt.savefig(out / 'global_summary.png', dpi=200, bbox_inches='tight')
    plt.close('all')
    for name, position in examples.items():
        i = positions.index(position)
        shap.plots.waterfall(explanations[i], max_display=10, show=False)
        plt.title(name.replace('_', ' ').title())
        plt.savefig(out / f'{name}.png', dpi=200, bbox_inches='tight')
        plt.close('all')
        local = pd.DataFrame({'Feature': names, 'Transformed_value': values[i],
            'SHAP_value': contributions[i], 'Absolute_SHAP': np.abs(contributions[i])})
        local.sort_values('Absolute_SHAP', ascending=False).to_csv(
            out / f'{name}_contributions.csv', index=False)
    np.savez_compressed(out / 'explanations.npz', values=contributions,
        data=values, base_value=base, record_indices=later[positions],
        feature_names=np.asarray(names))
    manifest = {'configuration': f"{meta['model']} / {meta['feature_set']}",
        'parameters': estimator.get_params(), 'feature_counts': feature_counts(model),
        'global_sample_size': n_global,
        'examples': {name: int(later[pos]) for name, pos in examples.items()},
        'policy': 'reference ceiling top-20% batch ranking',
        'dataset_sha256': meta['dataset_sha256'], 'additivity_verified': True,
        'note': 'Anonymous sensor associations; not causal or calibrated probabilities.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Explanations saved to {out}; probability reconstruction verified.')
    return manifest
