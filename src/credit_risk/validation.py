"""Model validation checks commonly used for PD models.

Discrimination: ROC-AUC, Gini, Kolmogorov-Smirnov.
Calibration: Brier score, decile calibration table, Hosmer-Lemeshow test.
Stability: Population Stability Index (PSI) between development and test scores.
Uncertainty: bootstrap confidence interval for the AUC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def gini(y: np.ndarray, p: np.ndarray) -> float:
    return 2 * roc_auc_score(y, p) - 1


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    """Maximum distance between the score distributions of defaulters and non-defaulters."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD against the observed default rate in each score decile."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bucket"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    out = df.groupby("bucket").agg(n=("y", "size"), defaults=("y", "sum"), predicted_pd=("p", "mean"))
    out["observed_dr"] = out["defaults"] / out["n"]
    return out.reset_index()


def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, float]:
    """Hosmer-Lemeshow statistic and p-value (bins - 2 degrees of freedom).

    With tens of thousands of loans the test rejects even small miscalibration,
    so read it together with the calibration table, not on its own.
    """
    t = calibration_table(y, p, bins)
    expected = t["n"] * t["predicted_pd"]
    observed = t["defaults"]
    variance = expected * (1 - t["predicted_pd"])
    stat = float(((observed - expected) ** 2 / variance).sum())
    p_value = float(1 - stats.chi2.cdf(stat, bins - 2))
    return stat, p_value


def psi(expected_scores: np.ndarray, actual_scores: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 shifted."""
    edges = np.quantile(expected_scores, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected_scores, edges)[0] / len(expected_scores)
    a = np.histogram(actual_scores, edges)[0] / len(actual_scores)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def validation_report(y_test: np.ndarray, p_test: np.ndarray, p_train: np.ndarray) -> dict:
    hl_stat, hl_p = hosmer_lemeshow(y_test, p_test)
    ci_lo, ci_hi = bootstrap_auc_ci(y_test, p_test)
    return {
        "auc": float(roc_auc_score(y_test, p_test)),
        "auc_95ci": [ci_lo, ci_hi],
        "gini": float(gini(y_test, p_test)),
        "ks": ks_statistic(y_test, p_test),
        "brier": float(brier_score_loss(y_test, p_test)),
        "hosmer_lemeshow_stat": hl_stat,
        "hosmer_lemeshow_p": hl_p,
        "psi_train_vs_test": psi(p_train, p_test),
        "mean_predicted_pd": float(np.mean(p_test)),
        "observed_default_rate": float(np.mean(y_test)),
    }
