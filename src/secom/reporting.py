"""Persist evaluation figures and exploratory temporal diagnostics."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from .core import batch_alerts


def plots_and_diagnostics(d, X, y, dev, later, predictions, chosen, out):
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, group in pred.groupby("Configuration", sort=False):
        fpr, tpr, _ = roc_curve(group.Label, group.Probability)
        precision, recall, _ = precision_recall_curve(group.Label, group.Probability)
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].axhline(y.iloc[later].mean(), ls="--", color="gray", label="Later prevalence")
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="Later evaluation ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Later evaluation precision-recall")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "later_curves.png", dpi=160)
    plt.close(fig)
    selected = pred[pred.Configuration == f"{chosen[0]} / {chosen[1]}"]
    flags = batch_alerts(selected.Probability)
    cm = confusion_matrix(selected.Label, flags, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Pass", "Fail"],
           yticklabels=["Pass", "Fail"], xlabel="Predicted", ylabel="Actual",
           title="Selected model: retrospective top-20% review")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    a, b = X.iloc[dev], X.iloc[later]
    missing = pd.DataFrame({"Earlier_missing_pct": a.isna().mean() * 100,
                            "Later_missing_pct": b.isna().mean() * 100})
    missing["Change_percentage_points"] = missing.Later_missing_pct - missing.Earlier_missing_pct
    missing["Absolute_change"] = missing.Change_percentage_points.abs()
    missing.sort_values("Absolute_change", ascending=False).to_csv(out / "missingness_changes.csv")
    rows = []
    for sensor in X:
        u, v = a[sensor].dropna().to_numpy(), b[sensor].dropna().to_numpy()
        if len(u) < 2 or len(v) < 2 or np.min(u) == np.max(u) == np.min(v) == np.max(v):
            continue
        rows.append(dict(Sensor=sensor, Earlier_observed_n=len(u), Later_observed_n=len(v),
            Earlier_median=np.median(u), Later_median=np.median(v),
            KS_statistic=ks_2samp(u, v).statistic))
    pd.DataFrame(rows).sort_values("KS_statistic", ascending=False).to_csv(out / "distribution_changes.csv", index=False)
