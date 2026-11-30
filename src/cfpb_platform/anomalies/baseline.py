"""Two seasonal baselines for a daily count series.

Both are one-step-ahead: the expected value for day t uses only days before t,
so a score never depends on what happened later. Both return, for every day,
the expected count and a z-score (NaN where there isn't enough history).

Missing days (truncated loads) come in as NaN. They're left out of the history
and never scored.

1. Same-weekday robust z ("robust_z")
   Expected = median of the same weekday over the previous `weeks` weeks.
   Scale    = 1.4826 x MAD of those values (a robust standard deviation),
              floored at sqrt(expected). For a quiet series the MAD is often
              0, and the floor stops a jump from 2 to 4 complaints scoring as
              infinite. sqrt(mean) is the Poisson standard deviation, the
              least noise a count series can have.

2. STL residual z ("stl")
   Fit a robust STL decomposition (weekly period) to log1p counts over the
   previous `window` days. Forecast day t as the last trend value plus the
   seasonal value from the same weekday a week earlier. Scale = 1.4826 x MAD
   of the fit's residuals, floored at the Poisson noise on the log scale
   (about 1/sqrt(expected)).
"""
from __future__ import annotations

import warnings

import numpy as np

MAD_TO_SD = 1.4826
METHODS = ("robust_z", "stl")


def _poisson_floor(expected: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(expected, 1.0))


def robust_z(y: np.ndarray, weeks: int = 8, min_weeks: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """(expected, z) per day from the same weekday in the previous `weeks` weeks."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    hist = np.full((n, weeks), np.nan)
    for k in range(1, weeks + 1):
        lag = 7 * k
        if lag < n:
            hist[lag:, k - 1] = y[:-lag]
    enough = np.sum(~np.isnan(hist), axis=1) >= min_weeks

    expected = np.full(n, np.nan)
    z = np.full(n, np.nan)
    if not enough.any():
        return expected, z
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows are masked out below
        med = np.nanmedian(hist, axis=1)
        mad = np.nanmedian(np.abs(hist - med[:, None]), axis=1)
    scale = np.maximum(MAD_TO_SD * mad, _poisson_floor(med))
    ok = enough & ~np.isnan(y)
    expected[ok] = med[ok]
    z[ok] = (y[ok] - med[ok]) / scale[ok]
    return expected, z


def _fill_for_stl(window: np.ndarray) -> np.ndarray:
    """STL can't take NaN: replace a missing day with the same weekday a week earlier."""
    w = window.copy()
    for i in np.flatnonzero(np.isnan(w)):
        j = i - 7
        while j >= 0 and np.isnan(w[j]):
            j -= 7
        w[i] = w[j] if j >= 0 else np.nanmedian(w)
    return w


def stl(y: np.ndarray, window: int = 84, only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(expected, z) per day from a rolling robust STL fit on log1p counts.

    `only` is an optional boolean mask of days to score. STL refits for every
    scored day, so restricting it to the days that matter saves time.
    """
    from statsmodels.tsa.seasonal import STL  # imported here: slow import, only needed for this method

    y = np.asarray(y, dtype=float)
    n = len(y)
    expected = np.full(n, np.nan)
    z = np.full(n, np.nan)
    todo = np.ones(n, dtype=bool) if only is None else np.asarray(only, dtype=bool)
    for t in range(window, n):
        if not todo[t] or np.isnan(y[t]):
            continue
        hist = y[t - window:t]
        if np.isnan(hist).mean() > 0.2:
            continue
        logs = np.log1p(_fill_for_stl(hist))
        if np.ptp(logs) == 0:  # flat history (e.g. all zeros): STL has nothing to fit
            trend_last, seas, resid = logs[-1], np.zeros(window), np.zeros(window)
        else:
            fit = STL(logs, period=7, robust=True).fit()
            trend_last, seas, resid = fit.trend[-1], fit.seasonal, fit.resid
        f = trend_last + seas[-7]
        exp_count = max(np.expm1(f), 0.0)
        mad = np.median(np.abs(resid - np.median(resid)))
        scale = max(MAD_TO_SD * mad, 1.0 / _poisson_floor(np.array([exp_count]))[0])
        expected[t] = exp_count
        z[t] = (np.log1p(y[t]) - f) / scale
    return expected, z


def score(y: np.ndarray, method: str, only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if method == "robust_z":
        return robust_z(y)
    if method == "stl":
        return stl(y, only=only)
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
