"""Training-only preprocessing, estimators and evaluation policies."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
    precision_score, recall_score, fbeta_score)
SEED = 42
class SensorFilter(BaseEstimator, TransformerMixin):
    """Learn sensor eligibility and optional correlation removal on training rows."""
    def __init__(self, max_missing=.5, corr_threshold=None):
        self.max_missing = max_missing
        self.corr_threshold = corr_threshold

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.columns_ = X.columns[(X.isna().mean() <= self.max_missing) &
                                  (X.nunique(dropna=True) > 1)].tolist()
        if self.corr_threshold is not None:
            corr = X[self.columns_].corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
            remove = upper.columns[(upper > self.corr_threshold).any()]
            self.columns_ = [c for c in self.columns_ if c not in remove]
        if not self.columns_:
            raise ValueError('No usable training sensors remain.')
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)

def make_model(name, feature_set='cleaned'):
    """Construct the notebook reference pipeline without fitting any data."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f'Unknown feature set: {feature_set}')
    indicators = feature_set in {'cleaned_missingness', 'correlation_filtered_missingness'}
    corr = .95 if feature_set in {'correlation_filtered', 'correlation_filtered_missingness'} else None
    steps = [('filter', SensorFilter(corr_threshold=corr)),
             ('imputer', SimpleImputer(strategy='median', add_indicator=indicators)),
             ('scale', StandardScaler())]
    if feature_set.startswith('top_'):
        # This supervised selector is fitted inside each training fold.
        steps.append(('select', SelectKBest(f_classif, k=int(feature_set.split('_')[1]))))
    if name == 'Logistic regression':
        estimator = LogisticRegression(C=.01, class_weight='balanced', max_iter=2000,
                                       random_state=SEED)
    elif name == 'Random forest':
        estimator = RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
            class_weight='balanced_subsample', random_state=SEED, n_jobs=2)
    else:
        raise ValueError(name)
    return Pipeline(steps + [('model', estimator)])

def batch_alerts(p, fraction=.20):
    # Retrospective batch ranking, not a fixed per-run deployment threshold.
    # Ceil + stable sorting gives exactly the same alert count in every chart.
    if not 0 <= fraction <= 1:
        raise ValueError('Review fraction must be between zero and one.')
    p = np.asarray(p)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError('Scores must be a finite one-dimensional vector.')
    k = int(np.ceil(len(p) * fraction))
    flags = np.zeros(len(p), dtype=int)
    flags[np.argsort(-p, kind='stable')[:k]] = 1
    return flags

def metrics(yt, p, flags):
    tn, fp, fn, tp = confusion_matrix(yt, flags, labels=[0, 1]).ravel()
    both = len(np.unique(yt)) == 2
    return {'ROC_AUC': roc_auc_score(yt, p) if both else np.nan,
        'Average_precision': average_precision_score(yt, p) if np.sum(yt) else np.nan,
        'Precision': precision_score(yt, flags, zero_division=0),
        'Recall': recall_score(yt, flags, zero_division=0),
        'F2': fbeta_score(yt, flags, beta=2, zero_division=0),
        'Alert_rate': np.mean(flags), 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
        'Prevalence': np.mean(yt)}

def selected_names(model):
    sensor_names = model.named_steps['filter'].get_feature_names_out()
    names = model.named_steps['imputer'].get_feature_names_out(sensor_names)
    if 'select' in model.named_steps:
        names = names[model.named_steps['select'].get_support()]
    return names
NAMES = ['Logistic regression', 'Random forest']

FEATURE_SETS = ['cleaned', 'correlation_filtered', 'top_10', 'top_20',
                'top_25', 'top_40', 'top_49', 'cleaned_missingness',
                'correlation_filtered_missingness']

def feature_counts(model):
    """Separate model inputs from unique sensors needed by those inputs."""
    names = selected_names(model).tolist()
    sensors = {name.removeprefix('missingindicator_') for name in names}
    return {'Model_inputs': len(names), 'Sensors_used': len(sensors),
            'Missingness_indicators': sum(name.startswith('missingindicator_') for name in names)}

def strict_batch_alerts(p, fraction=.20):
    """Floor the budget for a strict maximum; retain the notebook ceiling policy separately."""
    batch_alerts(p, fraction)  # shared validation
    p = np.asarray(p)
    flags = np.zeros(len(p), dtype=int)
    flags[np.argsort(-p, kind='stable')[:int(np.floor(len(p) * fraction))]] = 1
    return flags
