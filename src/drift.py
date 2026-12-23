
"""Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov
drift detection, implemented from scratch with numpy only.

Alert policy (common industry PSI bands):
  PSI < 0.10          -> "stable"
  0.10 <= PSI < 0.25  -> "warning"
  PSI >= 0.25         -> "alert"
A window alerts when any feature is in the alert band, or when at least
two features warn -- this trades a little sensitivity for far fewer
false alarms than alerting on a single noisy feature.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

PSI_WARNING = 0.10
PSI_ALERT = 0.25
MAX_BINS = 1_000
MAX_SAMPLES = 10_000_000


def _finite_sample(values, name):
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim != 1 or arr.size == 0 or arr.size > MAX_SAMPLES:
        raise ValueError(f"{name} must be a non-empty 1-D sample of at most "
                         f"{MAX_SAMPLES} values")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def population_stability_index(expected: np.ndarray, actual: np.ndarray,
                               bins: int = 10, eps: float = 1e-4) -> float:
    """PSI of ``actual`` against ``expected`` using quantile bins of expected.

    PSI = sum_i (a_i - e_i) * ln(a_i / e_i) over bins, where e_i/a_i are
    the expected/actual proportions. Proportions are floored at ``eps``
    so empty bins contribute a large-but-finite penalty.
    """
    if (not isinstance(bins, int) or isinstance(bins, bool)
            or not 2 <= bins <= MAX_BINS):
        raise ValueError(f"bins must be an integer in [2, {MAX_BINS}]")
    if not np.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    expected = _finite_sample(expected, "expected")
    actual = _finite_sample(actual, "actual")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant feature: no meaningful binning
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_prop = np.maximum(e_counts / len(expected), eps)
    a_prop = np.maximum(a_counts / len(actual), eps)
    return float(np.sum((a_prop - e_prop) * np.log(a_prop / e_prop)))


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic: max |ECDF_a(x) - ECDF_b(x)| over pooled x."""
    a = np.sort(_finite_sample(a, "a"))
    b = np.sort(_finite_sample(b, "b"))
    pooled = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, pooled, side="right") / len(a)
    cdf_b = np.searchsorted(b, pooled, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic KS p-value via the Kolmogorov distribution series."""
    if not np.isfinite(d) or not 0.0 <= d <= 1.0:
        raise ValueError("d must be in [0, 1]")
    if n <= 0 or m <= 0:
        raise ValueError("sample sizes must be positive")
    if d <= 0:
        return 1.0
    en = np.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    terms = [(-1) ** (k - 1) * np.exp(-2 * (k * lam) ** 2) for k in range(1, 101)]
    return float(np.clip(2 * sum(terms), 0.0, 1.0))


def alert_level(psi: float) -> str:
    if psi >= PSI_ALERT:
        return "alert"
    if psi >= PSI_WARNING:
        return "warning"
    return "stable"


def feature_report(reference: pd.DataFrame, window: pd.DataFrame) -> pd.DataFrame:
    """Per-feature PSI, KS statistic/p-value, means and alert level."""
    missing = [c for c in reference.columns if c not in window.columns]
    if missing:
        raise ValueError(f"window is missing features: {missing}")
    if len(reference) == 0 or len(window) == 0:
        raise ValueError("reference and window must be non-empty")
    rows = []
    for col in reference.columns:
        ref, cur = reference[col].to_numpy(), window[col].to_numpy()
        psi = population_stability_index(ref, cur)
        d = ks_statistic(ref, cur)
        rows.append({
            "feature": col,
            "psi": round(psi, 4),
            "ks_statistic": round(d, 4),
            "ks_pvalue": ks_pvalue(d, len(ref), len(cur)),
            "reference_mean": round(float(ref.mean()), 3),
            "window_mean": round(float(cur.mean()), 3),
            "level": alert_level(psi),
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def window_alerts(reference: pd.DataFrame, window: pd.DataFrame) -> bool:
    """Window-level decision: any alert, or >=2 warnings."""
    report = feature_report(reference, window)
    levels = report["level"].tolist()
    return ("alert" in levels) or (levels.count("warning") >= 2)


def evaluate_detector(reference: pd.DataFrame,
                      windows: list[tuple[pd.DataFrame, bool, float]]) -> dict:
    """Precision/recall/F1 of the alert policy over labelled windows."""
    tp = fp = fn = tn = 0
    for window, is_drifted, _ in windows:
        fired = window_alerts(reference, window)
        if fired and is_drifted:
            tp += 1
        elif fired and not is_drifted:
            fp += 1
        elif not fired and is_drifted:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"true_positives": tp, "false_positives": fp,
            "false_negatives": fn, "true_negatives": tn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4)}
