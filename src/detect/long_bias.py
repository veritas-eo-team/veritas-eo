"""Long-horizon bias check (contract C4): is the site's annual mean gap drifting
away from a stable long-run baseline that pools (a) the four ``nb_*`` neighbours
and (b) the site's own previous three years, on an annual window?

This is the §2 deferred detector #4. It is a *limitation indicator* rather than a
standalone alarm: it reports whether a small constant bias would take roughly a year
to violate the budget, and a persistent divergence from the pooled baseline is
surfaced through `calibration_contaminated`-style reporting in the calibration
layer rather than through the C5 output (C5_COLUMNS is a checked contract).

Feeding: operates on the calibrated gap (out-of-fold, daily). It never touches
test-year-only data in tuning.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.common import load_config

EPS = 1e-6

DEFAULTS: dict[str, float] = {
    "window_years": 1.0,
    "neighbor_mean_weight": 0.5,
    "tolerance": 5.0,
    "min_baseline_days": 90,
    "min_window_days": 180,
    "phi": 0.0,
}


def merge_params(params: Mapping[str, Any] | None = None) -> dict[str, float]:
    merged = dict(DEFAULTS)
    for key, value in (params or {}).items():
        if value is not None:
            merged[key] = float(value)
    if not 0.0 < merged["window_years"] <= 5.0:
        raise ValueError("long_bias.window_years must be in (0, 5]")
    if not 0.0 <= merged["neighbor_mean_weight"] <= 1.0:
        raise ValueError("long_bias.neighbor_mean_weight must be in [0, 1]")
    if merged["tolerance"] <= 0.0:
        raise ValueError("long_bias.tolerance must be positive")
    if merged["min_baseline_days"] < 10:
        raise ValueError("long_bias.min_baseline_days must be >= 10")
    if merged["min_window_days"] < 30:
        raise ValueError("long_bias.min_window_days must be >= 30")
    if not -1.0 < merged["phi"] < 1.0:
        raise ValueError("long_bias.phi must be in (-1, 1)")
    return merged


def params_from_config(cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    cfg = cfg if cfg is not None else load_config()
    params = dict(cfg.get("long_bias") or {})
    if params.get("phi") is None:
        params["phi"] = (cfg.get("step") or {}).get("phi")
    return merge_params(params)


def _neighbour_log_mean(df: pd.DataFrame, index: pd.Index) -> np.ndarray:
    """Mean log neighbour reflectance on `index`, or all-NaN when there are none.

    Uses a precomputed ``nb_log_mean`` column when present; otherwise takes the mean
    of ``log(nb_* + EPS)`` over the raw neighbour columns, matching the context
    model's feature construction.
    """
    if "nb_log_mean" in df.columns:
        return df["nb_log_mean"].reindex(index).to_numpy(dtype=float)
    nb_cols = sorted(c for c in df.columns if c.startswith("nb_"))
    if not nb_cols:
        return np.full(len(index), np.nan)
    nb = np.log(np.clip(df[nb_cols].reindex(index).to_numpy(dtype=float), 0.0, None) + EPS)
    with np.errstate(invalid="ignore"):
        return np.nanmean(nb, axis=1)


def _prewhiten(x: np.ndarray, phi: float) -> np.ndarray:
    out = np.empty(len(x))
    prev = 0.0
    for i, v in enumerate(np.asarray(x, dtype=float).tolist()):
        out[i] = v - phi * prev if i > 0 else v
        prev = v if v == v else 0.0
    return out


def detect(df: pd.DataFrame, calibrated: pd.DataFrame | None = None,
           params: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Contract C4: DataFrame[score, alarm] on df.index.

    score = |site_annual_mean - baseline_mean| / (baseline_std + tiny), clamped.
    alarm = score >= tolerance.

    `calibrated` is the per-site calibrated output (gap, sigma, expected). When None,
    falls back to a frame with columns `gap` and `sigma` (C1-derived).
    """
    p = merge_params(params)
    index = df.index
    gap_src = calibrated if calibrated is not None else df
    gap = gap_src["gap"].reindex(index).to_numpy(dtype=float)
    _sigma = gap_src["sigma"].reindex(index).to_numpy(dtype=float) if "sigma" in gap_src else np.full(len(index), np.nan)

    n = len(index)
    window_days = max(1, int(p["window_years"] * 365.25))
    min_w = int(p["min_window_days"])
    min_b = int(p["min_baseline_days"])

    site_mean = np.full(n, np.nan)
    baseline_mean = np.full(n, np.nan)
    baseline_std = np.full(n, np.nan)
    nb_mean = np.full(n, np.nan)
    nb = _neighbour_log_mean(df, index)

    for i in range(n):
        end = index[i]
        start = end - pd.Timedelta(days=window_days)
        si = int(max(0, index.searchsorted(pd.DatetimeIndex([start])).item()))
        w = gap[si: i + 1]
        ok = ~np.isnan(w)
        if ok.sum() < min_w:
            continue
        site_mean[i] = float(np.nanmean(w))

        before = end - pd.Timedelta(days=max(window_days, 365.25 * 3))
        bi = int(max(0, index.searchsorted(pd.DatetimeIndex([before])).item()))
        base = gap[bi: si]
        b_ok = ~np.isnan(base)
        if b_ok.sum() < min_b:
            continue
        own_mean = float(np.nanmean(base))
        baseline_mean[i] = own_mean
        baseline_std[i] = float(np.nanstd(base)) + 1e-9

        nb_slice = nb[bi: si]
        nb_ok = ~np.isnan(nb_slice)
        if nb_ok.sum() >= min_b:
            nb_mean[i] = float(np.nanmean(nb_slice))
            blend = p["neighbor_mean_weight"] * nb_mean[i] + (1.0 - p["neighbor_mean_weight"]) * own_mean
            baseline_mean[i] = blend
            resid = nb_slice[nb_ok] - np.nanmean(nb_slice[nb_ok])
            baseline_std[i] = float(np.nanstd(resid)) + 1e-9 if len(resid) > 1 else baseline_std[i]

    score_arr = np.full(n, np.nan)
    alarm_arr = np.full(n, False)
    valid = ~np.isnan(baseline_mean) & ~np.isnan(site_mean)
    score_arr[valid] = np.abs(site_mean[valid] - baseline_mean[valid]) / baseline_std[valid]
    score_arr = np.nan_to_num(score_arr, nan=0.0)
    alarm_arr[valid] = score_arr[valid] >= p["tolerance"]
    out = pd.DataFrame({
        "score": pd.Series(score_arr, index=index),
        "alarm": pd.Series(alarm_arr, index=index),
        "site_mean": pd.Series(site_mean, index=index),
        "baseline_mean": pd.Series(baseline_mean, index=index),
        "baseline_std": pd.Series(baseline_std, index=index),
        "nb_mean": pd.Series(nb_mean, index=index),
    }, index=index)
    out.attrs.update(window_years=p["window_years"], tolerance=p["tolerance"])
    return out
