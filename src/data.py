
"""Synthetic reference / production-window data generation.

All data are simulated. Four numeric features mimic a product-analytics
feed: user age, monthly income (k), session length (minutes) and clicks
per session. A ``drift`` parameter in [0, 1] interpolates the production
distribution away from the reference: younger users, higher income,
shorter sessions and fewer clicks (e.g. after a marketing-channel change).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = ["age", "income_k", "session_minutes", "clicks_per_session"]


MAX_ROWS = 1_000_000


def _check_n(n, name="n"):
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_ROWS:
        raise ValueError(f"{name} must be an integer in [1, {MAX_ROWS}]")


def _sample(n: int, rng: np.random.Generator, drift: float) -> pd.DataFrame:
    _check_n(n)
    if not np.isfinite(drift) or not 0.0 <= drift <= 1.0:
        raise ValueError("drift must be in [0, 1]")
    age = rng.normal(42 - 10 * drift, 11 + 3 * drift, n)
    income = rng.normal(68 + 22 * drift, 18 + 6 * drift, n)
    # Session length / clicks are right-skewed: lognormal.
    session = rng.lognormal(mean=2.6 - 0.55 * drift, sigma=0.55, size=n)
    clicks = rng.poisson(lam=max(0.5, 14 - 6 * drift), size=n).astype(float)
    df = pd.DataFrame({
        "age": np.clip(age, 16, 90),
        "income_k": np.clip(income, 15, 220),
        "session_minutes": np.clip(session, 0.2, 180),
        "clicks_per_session": clicks,
    })
    return df[FEATURES]


def make_reference(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    """Reference (training-time) distribution, drift = 0."""
    return _sample(n, np.random.default_rng(seed), drift=0.0)


def make_window(n: int = 600, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    """One production window; drift=0 means same distribution as reference."""
    return _sample(n, np.random.default_rng(seed), drift=drift)


def simulate_windows(n_windows: int = 60, window_size: int = 600,
                     seed: int = 123) -> list[tuple[pd.DataFrame, bool, float]]:
    """Half the windows are clean, half drifted (drift in [0.15, 0.85]).

    Returns (window, is_drifted, drift_strength) triples in shuffled order,
    giving ground-truth labels to score the detector against.
    """
    _check_n(n_windows, "n_windows")
    _check_n(window_size, "window_size")
    if n_windows * window_size > MAX_ROWS:
        raise ValueError(f"n_windows * window_size must be at most {MAX_ROWS}")
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_windows):
        drifted = i % 2 == 1
        strength = float(rng.uniform(0.15, 0.85)) if drifted else 0.0
        out.append((make_window(window_size, seed=int(rng.integers(1e9)),
                                drift=strength), drifted, strength))
    rng.shuffle(out)
    return out
