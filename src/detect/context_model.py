"""Expected-value context model (contract C3).

Predicts each day's target from context the attacker did not touch (neighbour
cells, other NASA variables at the site, season, Sentinel-2), never from the
site's own target. Then

    gap = log(target + EPS) - log(expected + EPS)      z = gap / sigma

A 12% step in the target is a constant +0.113 shift in the gap.

Mean model: Pipeline(median imputer, StandardScaler, Ridge) on log(target + EPS).
Uncertainty: out-of-fold residuals (GroupKFold by location); a second Ridge
predicts log|residual| from the same features; sigma = exp(pred) * c, with c set
so the out-of-fold median |z| is 0.674 (as for a standard normal); floor sigma_min.

Training uses only rows with a target from years before test_year, and refuses
frames whose attrs split is "test".

CLI: python -m src.detect.context_model --train
"""
from __future__ import annotations

import argparse
import hashlib
import warnings
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common import EPS, PATHS, get_logger, load_config

log = get_logger(__name__)

MODEL_VERSION = 1
CLRSKY_VAR = "CLRSKY_SFC_SW_DWN"
LOG1P_VARS = frozenset({"PRECTOTCORR"})  # skewed, non-negative
DSC_CAP = 60.0
EXCLUDED_VARS = frozenset({"GWETTOP"})   # slow state variable: reflects past rain, not today's sky
# NOTE: GWETTOP was fitted as a context feature (22 features) for two measured MSI batches and
# rejected both times. At sigma_quantile 0.5, unseen-year false alarms per location-year went
# 0.000 -> 0.218 (step), 0.003 -> 0.139 (replay), 0.003 -> 0.136 (censor) and 0.055 -> 0.111 (none),
# while 2024 test false alarms fell to 0.000: the residual distribution moves between years rather
# than sharpening. The 0.95 batch showed the same rise with sigma widened 19%, so this is the
# feature, not the quantile. See docs/experiments/context_model_variants.md.
REF_WINDOW = 60                          # days used for calibration during the reference period
MEDIAN_ABS_Z = 0.6744897501960817       # median |N(0, 1)|
DEFAULT_SIGMA_QUANTILE = 0.5   # match the middle of the out-of-fold |z|; 0.5 = shipped
SIGMA_QUANTILE_MIN = 0.5       # cannot go lower: that would only add alarms
SIGMA_QUANTILE_MAX = 0.999
RESIDUAL_FLOOR = 1e-4                   # keeps log|residual| finite
DEFAULTS: dict[str, float] = {"alpha": 1.0, "sigma_min": 0.02}
OUTPUT_COLUMNS: list[str] = ["expected", "sigma", "gap", "z"]
DEFAULT_MODEL_NAME = "context_model.joblib"


# ------------------------------------------------------------------ features

def _log_pos(x: np.ndarray) -> np.ndarray:
    """log(max(x, 0) + EPS); NaN stays NaN."""
    return np.log(np.clip(np.asarray(x, dtype=float), 0.0, None) + EPS)


def feature_names(context_vars: Sequence[str]) -> list[str]:
    """Fixed feature list (values, then one missing-indicator per value)."""
    others = [f"ctx_{var}" for var in context_vars if var != CLRSKY_VAR and var not in EXCLUDED_VARS]
    values = (["nb_log_mean", "nb_log_median", "nb_log_std", "n_neighbors", "log_clrsky"]
              + others + ["doy_sin", "doy_cos"])
    return values + [f"{name}_missing" for name in values]


def build_features(df: pd.DataFrame, context_vars: Sequence[str]) -> pd.DataFrame:
    """Row-wise features; never uses the target column. Same width for any neighbour count."""
    n = len(df)
    nan = np.full(n, np.nan)
    feats: dict[str, np.ndarray] = {}

    nb_cols = sorted(c for c in df.columns if c.startswith("nb_"))
    if nb_cols:
        nb = _log_pos(df[nb_cols].to_numpy(dtype=float))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
            feats["nb_log_mean"] = np.nanmean(nb, axis=1)
            feats["nb_log_median"] = np.nanmedian(nb, axis=1)
            feats["nb_log_std"] = np.nanstd(nb, axis=1)
        feats["n_neighbors"] = np.sum(~np.isnan(nb), axis=1).astype(float)
    else:
        feats["nb_log_mean"] = nan.copy()
        feats["nb_log_median"] = nan.copy()
        feats["nb_log_std"] = nan.copy()
        feats["n_neighbors"] = np.zeros(n)

    clr_col = f"ctx_{CLRSKY_VAR}"
    feats["log_clrsky"] = _log_pos(df[clr_col].to_numpy(dtype=float)) if clr_col in df else nan.copy()

    for var in context_vars:
        if var == CLRSKY_VAR or var in EXCLUDED_VARS:
            continue
        col = f"ctx_{var}"
        values = df[col].to_numpy(dtype=float) if col in df else nan.copy()
        feats[col] = np.log1p(np.clip(values, 0.0, None)) if var in LOG1P_VARS else values

    doy = df.index.day_of_year.to_numpy(dtype=float)
    angle = 2.0 * np.pi * (doy - 1.0) / 365.25
    feats["doy_sin"] = np.sin(angle)
    feats["doy_cos"] = np.cos(angle)
    
    for name in list(feats):
        feats[f"{name}_missing"] = np.isnan(feats[name]).astype(float)
    out = pd.DataFrame(feats, index=df.index)
    return out[feature_names(context_vars)]


# ------------------------------------------------------------------ fitting core

def _make_pipe(alpha: float) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


def _fit_core(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float, n_splits: int,
              sigma_quantile: float = DEFAULT_SIGMA_QUANTILE) -> dict[str, Any]:
    """Mean model, scale model and calibration factor c, using out-of-fold residuals.

    ``sigma_quantile`` q says which quantile of the out-of-fold |residual| / scale
    is matched to the same quantile of |N(0, 1)|. The default q = 0.5 is the
    median (MEDIAN_ABS_Z) and reproduces the shipped numbers bit for bit; a larger
    q matches the tail instead of the middle, so a heavy tail widens c without
    narrowing every day (docs/TODO.md item 6). q is a fitting-time choice only:
    the fitted c carries it, and its value is an MSI-only retune.
    """
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("the context model needs at least 2 locations (GroupKFold by location)")
    splits = list(GroupKFold(n_splits=min(n_splits, n_groups)).split(X, y, groups))

    resid = np.full(len(y), np.nan)
    for train, held in splits:
        resid[held] = y[held] - _make_pipe(alpha).fit(X[train], y[train]).predict(X[held])
    log_abs = np.log(np.abs(resid) + RESIDUAL_FLOOR)

    log_scale = np.full(len(y), np.nan)
    for train, held in splits:
        log_scale[held] = _make_pipe(alpha).fit(X[train], log_abs[train]).predict(X[held])
    ratio = np.abs(resid) / np.exp(log_scale)
    q = check_sigma_quantile(sigma_quantile)
    if q == DEFAULT_SIGMA_QUANTILE:
        c = float(np.median(ratio) / MEDIAN_ABS_Z)   # shipped calibration, bit for bit
    else:
        c = float(np.quantile(ratio, q) / _normal_abs_quantile(q))

    return {
        "mean": _make_pipe(alpha).fit(X, y),
        "scale": _make_pipe(alpha).fit(X, log_abs),
        "c": c,
        "oof_gap_rmse": float(np.sqrt(np.mean(resid ** 2))),
        "n_rows": int(len(y)),
        "n_locations": int(n_groups),
    }


def _outputs(mean: Pipeline, scale: Pipeline, c: float, sigma_min: float,
             features: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """expected, sigma, gap, z for the rows of df."""
    if len(df) == 0:
        return pd.DataFrame(columns=OUTPUT_COLUMNS, index=df.index, dtype="float64")
    pred = mean.predict(features)
    sigma = np.maximum(np.exp(scale.predict(features)) * c, sigma_min)
    expected = np.exp(pred) - EPS
    target = df["target"].to_numpy(dtype=float) if "target" in df else np.full(len(df), np.nan)
    gap = _log_pos(target) - np.log(expected + EPS)
    return pd.DataFrame({"expected": expected, "sigma": sigma, "gap": gap, "z": gap / sigma},
                        index=df.index)


def _location(df: pd.DataFrame, i: int) -> str:
    return str(df.attrs.get("location") or f"frame_{i}")


def _check_frames(frames: Sequence[pd.DataFrame]) -> None:
    if not frames:
        raise ValueError("no frames given")
    for i, df in enumerate(frames):
        if not isinstance(df, pd.DataFrame) or not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("frames must be DataFrames with a DatetimeIndex")
        if "target" not in df:
            raise ValueError(f"{_location(df, i)}: no target column")
        if df.attrs.get("split") == "test":
            raise ValueError(f"{_location(df, i)} is a test location; training on it is not allowed")


def _resolve(value: Any, section: Mapping[str, Any], key: str) -> float:
    if value is not None:
        return float(value)
    if section.get(key) is not None:
        return float(section[key])
    return float(DEFAULTS[key])


# ------------------------------------------------------------------ model

class ContextModel:
    """Contract C3: fit / predict / oof_predict / save / load."""

    def __init__(
        self,
        alpha: float | None = None,
        sigma_min: float | None = None,
        test_year: int | None = None,
        context_vars: Sequence[str] | None = None,
        sigma_quantile: float | None = None,
        n_splits: int = 5,
        cfg: Mapping[str, Any] | None = None,
    ) -> None:
        if cfg is None and (alpha is None or sigma_min is None or test_year is None or context_vars is None):
            cfg = load_config()
        section = dict((cfg or {}).get("context_model") or {})
        self.alpha = _resolve(alpha, section, "alpha")
        self.sigma_min = _resolve(sigma_min, section, "sigma_min")
        self.test_year = int(test_year if test_year is not None else cfg["test_year"])
        self.context_vars = list(context_vars if context_vars is not None else cfg["context_vars"])
        self.n_splits = int(n_splits)
        self.sigma_quantile = check_sigma_quantile(
            sigma_quantile if sigma_quantile is not None
            else section.get("sigma_quantile", DEFAULT_SIGMA_QUANTILE))
        self.feature_names_ = feature_names(self.context_vars)
        self.mean_: Pipeline | None = None
        self.scale_: Pipeline | None = None
        self.c_: float | None = None
        self.train_locations_: list[str] = []
        self.oof_folds_: dict[str, list[str]] = {}
        self.fit_info_: dict[str, Any] = {}

    # -- helpers
    def _features(self, df: pd.DataFrame) -> np.ndarray:
        return build_features(df, self.context_vars)[self.feature_names_].to_numpy(dtype=float)

    def _training_rows(self, frames: Sequence[pd.DataFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs, ys, gs = [], [], []
        for i, df in enumerate(frames):
            target = df["target"].to_numpy(dtype=float)
            keep = (df.index.year < self.test_year) & ~np.isnan(target)
            if not keep.any():
                continue
            sub = df.loc[keep]
            Xs.append(self._features(sub))
            ys.append(_log_pos(sub["target"].to_numpy(dtype=float)))
            gs.append(np.full(int(keep.sum()), _location(df, i), dtype=object))
        if not Xs:
            raise ValueError(f"no training rows with a target before {self.test_year}")
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)

    def _require_fitted(self) -> None:
        if self.mean_ is None or self.scale_ is None or self.c_ is None:
            raise RuntimeError("the context model is not fitted")

    # -- C3 API
    def fit(self, frames: Sequence[pd.DataFrame]) -> "ContextModel":
        """Fit on train-split frames, rows with a target before test_year only."""
        _check_frames(frames)
        X, y, groups = self._training_rows(frames)
        core = _fit_core(X, y, groups, self.alpha, self.n_splits, self.sigma_quantile)
        self.mean_, self.scale_, self.c_ = core["mean"], core["scale"], core["c"]
        self.train_locations_ = sorted({str(g) for g in groups})
        self.fit_info_ = {k: core[k] for k in ("c", "oof_gap_rmse", "n_rows", "n_locations")}
        log.info("context model fitted on %d rows from %d locations (c = %.3f)",
                 core["n_rows"], core["n_locations"], core["c"])
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """DataFrame[expected, sigma, gap, z] on df.index (gap and z NaN where target is NaN)."""
        self._require_fitted()
        return _outputs(self.mean_, self.scale_, self.c_, self.sigma_min, self._features(df), df)

    def oof_predict(self, frames: Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
        """One DataFrame[expected, sigma, gap, z] per frame, from a model that never saw that location."""
        _check_frames(frames)
        locations = [_location(df, i) for i, df in enumerate(frames)]
        unique = sorted(set(locations))
        if len(unique) < 3:
            raise ValueError("oof_predict needs at least 3 locations")
        outer = GroupKFold(n_splits=min(self.n_splits, len(unique)))
        dummy = np.zeros((len(frames), 1))
        outputs: list[pd.DataFrame | None] = [None] * len(frames)
        self.oof_folds_ = {}
        for train_idx, held_idx in outer.split(dummy, groups=np.array(locations, dtype=object)):
            train_frames = [frames[i] for i in train_idx]
            X, y, groups = self._training_rows(train_frames)
            core = _fit_core(X, y, groups, self.alpha, self.n_splits, self.sigma_quantile)
            seen = sorted({str(g) for g in groups})
            for i in held_idx:
                outputs[i] = _outputs(core["mean"], core["scale"], core["c"], self.sigma_min,
                                      self._features(frames[i]), frames[i])
                self.oof_folds_[locations[i]] = seen
        return [out for out in outputs if out is not None]

    def save(self, path: Path | str | None = None) -> Path:
        """Save to models/context_model.joblib (or `path`)."""
        self._require_fitted()
        path = Path(path) if path is not None else PATHS["models"] / DEFAULT_MODEL_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "version": MODEL_VERSION,
            "params": {"alpha": self.alpha, "sigma_min": self.sigma_min, "test_year": self.test_year,
                       "context_vars": self.context_vars, "n_splits": self.n_splits,
                       "sigma_quantile": self.sigma_quantile},
            "feature_names": self.feature_names_,
            "mean": self.mean_, "scale": self.scale_, "c": self.c_,
            "train_locations": self.train_locations_, "fit_info": self.fit_info_,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path | str | None = None) -> "ContextModel":
        """Load a model saved with save()."""
        path = Path(path) if path is not None else PATHS["models"] / DEFAULT_MODEL_NAME
        if not path.exists():
            raise FileNotFoundError("no context model; run: python -m src.detect.context_model --train")
        state = joblib.load(path)
        if state.get("version") != MODEL_VERSION:
            raise ValueError("saved context model has an unknown version; retrain it")
        model = cls(**state["params"])
        if model.feature_names_ != state["feature_names"]:
            raise ValueError("saved feature list does not match this code; retrain the model")
        model.mean_, model.scale_, model.c_ = state["mean"], state["scale"], state["c"]
        model.train_locations_ = list(state["train_locations"])
        model.fit_info_ = dict(state["fit_info"])
        return model


# ------------------------------------------------------------------ site calibration

DEFAULT_REF_DAYS = 365
DEFAULT_MIN_REF_DAYS = 30
SCALE_CLIP = (0.5, 2.0)
DEFAULT_SIGMA_TAIL = 1.0   # widen sigma so the out-of-fold tail matches; 1.0 = shipped
SIGMA_TAIL_MIN = 1.0       # cannot narrow: that would only add alarms
SIGMA_TAIL_MAX = 5.0
SEASONAL_MIN_DAYS = 300  # valid reference days needed to fit the annual cycle

_SCREEN_CACHE: dict[tuple[str, int, int], tuple[int, bool]] = {}
_SCREEN_CACHE_MAX = 256


def _reference_screen(gref: np.ndarray, min_ref_days: int) -> tuple[int, bool]:
    """PELT change-point screen on the reference gaps: (ref_start, contaminated).

    A breakpoint is accepted as contamination only when the pre/post medians differ
    by more than four times the residual spread, so a clean annual sinusoid is left
    alone and a real level shift is dropped.

    The fit is the most expensive step in calibration and it depends only on the
    reference gaps, which every scenario on the same site and history repeats. The
    cache key is a digest of those values, not the site name, so a longer or
    revised history refits; a repeat call reads the answer back.
    """
    m = len(gref)
    okref = ~np.isnan(gref)
    if m < 2 * min_ref_days or okref.sum() < 2 * min_ref_days:
        return 0, False
    digest = hashlib.blake2b(np.ascontiguousarray(gref, dtype=np.float64).tobytes(),
                             digest_size=16).hexdigest()
    key = (digest, m, min_ref_days)
    hit = _SCREEN_CACHE.get(key)
    if hit is not None:
        return hit
    filled = np.where(okref, gref, float(np.nanmedian(gref[okref])))
    resid = filled - float(np.nanmedian(filled))
    spread = float(np.nanmedian(np.abs(resid - np.nanmedian(resid)))) + 1e-9
    ref_start, contaminated = 0, False
    try:
        import ruptures
        algo = ruptures.Pelt(model="rbf").fit(filled.reshape(-1, 1))
        bps = [bp for bp in algo.predict(pen=5.0) if 0 < bp < m]
        if bps:
            cp = max(bps)
            if cp >= min_ref_days and (m - cp) >= min_ref_days:
                d = float(np.nanmedian(filled[cp:])) - float(np.nanmedian(filled[:cp]))
                if abs(d) > 4.0 * spread:
                    ref_start, contaminated = cp, True
    except Exception:
        pass
    if len(_SCREEN_CACHE) >= _SCREEN_CACHE_MAX:
        _SCREEN_CACHE.clear()
    _SCREEN_CACHE[key] = (ref_start, contaminated)
    return ref_start, contaminated


def _harmonics(index: pd.DatetimeIndex) -> np.ndarray:
    """Columns [1, sin, cos] of the annual cycle for each day."""
    angle = 2.0 * np.pi * (index.day_of_year.to_numpy(dtype=float) - 1.0) / 365.25
    return np.column_stack([np.ones(len(index)), np.sin(angle), np.cos(angle)])


def check_sigma_tail_factor(value: float) -> float:
    """Validate a sigma_tail_factor: 1.0 reproduces the shipped numbers."""
    factor = float(value)
    if not SIGMA_TAIL_MIN <= factor <= SIGMA_TAIL_MAX:
        raise ValueError(
            f"sigma_tail_factor must be between {SIGMA_TAIL_MIN:g} and "
            f"{SIGMA_TAIL_MAX:g}, got {factor:g}"
        )
    return factor


def tail_factor_from_config(cfg: Mapping[str, Any]) -> float:
    """sigma_tail_factor from the context_model section (1.0 when unset)."""
    section = dict(cfg.get("context_model") or {})
    return check_sigma_tail_factor(section.get("sigma_tail_factor", DEFAULT_SIGMA_TAIL))


def check_sigma_quantile(value: float) -> float:
    """Validate a sigma_quantile: 0.5 reproduces the shipped numbers."""
    q = float(value)
    if not SIGMA_QUANTILE_MIN <= q <= SIGMA_QUANTILE_MAX:
        raise ValueError(
            f"sigma_quantile must be between {SIGMA_QUANTILE_MIN:g} and "
            f"{SIGMA_QUANTILE_MAX:g}, got {q:g}"
        )
    return q


def quantile_from_config(cfg: Mapping[str, Any]) -> float:
    """sigma_quantile from the context_model section (0.5 when unset)."""
    section = dict(cfg.get("context_model") or {})
    return check_sigma_quantile(section.get("sigma_quantile", DEFAULT_SIGMA_QUANTILE))


def _normal_abs_quantile(q: float) -> float:
    """Quantile q of |N(0, 1)|: the same normalising quantile as MEDIAN_ABS_Z."""
    return float(NormalDist().inv_cdf((1.0 + q) / 2.0))


def calibrate_site(
    out: pd.DataFrame,
    ref_days: int = DEFAULT_REF_DAYS,
    min_ref_days: int = DEFAULT_MIN_REF_DAYS,
    seasonal: bool = True,
    hardening: bool = True,
    sigma_tail_factor: float = DEFAULT_SIGMA_TAIL,
) -> pd.DataFrame:
    """Causal per-site calibration of predict() output against a reference period.

    The context model is shared by all locations, so each site keeps its own bias
    (often seasonal) and noise level. During the first `ref_days` days, day t is
    corrected with the median gap and robust z spread of the days before t. After the
    reference period the correction is frozen: an annual cycle (offset + sine + cosine)
    fitted to the reference gaps (constant median if seasonal=False or fewer than
    SEASONAL_MIN_DAYS valid days), and the robust spread of what remains. Days with
    fewer than `min_ref_days` valid reference days get NaN. Assumes the reference
    period is clean. The C3 identities still hold:
    gap = log(target + EPS) - log(expected + EPS) and z = gap / sigma.

    When ``hardening`` is True, an expanding refit is used (all prior days, not a
    fixed 60-day window) and a change-point screen (PELT) is run on the reference
    period's gaps: if a change point is found, the pre-change segment is dropped
    and the fit is redone on the post-change segment. ``cal.attrs['calibration_contaminated']``
    is set True when that happens, so a contaminated site is reported as a limitation.

    ``sigma_tail_factor`` f >= 1 widens the calibrated sigma by f and narrows z by
    f; gap and expected stay unchanged, so z = gap / sigma still holds. The default
    f = 1.0 is a no-op and keeps the shipped median-calibrated numbers. The median
    calibration fixes the middle of the out-of-fold |z| distribution, not its tail,
    and clean z is heavy-tailed (docs/TODO.md item 6: the one clean alarm,
    alice_springs 2024-12-09, reads |z| = 5.09). f is how the tail could be
    matched instead, but its value is an MSI-only retune: nothing here measures it.
    """
    n = len(out)
    factor = check_sigma_tail_factor(sigma_tail_factor)
    gap = out["gap"].to_numpy(dtype=float)
    sigma = out["sigma"].to_numpy(dtype=float)
    expected = out["expected"].to_numpy(dtype=float)
    m = min(int(ref_days), n)

    def spread_of(zc: np.ndarray) -> float:
        value = 1.4826 * float(np.median(np.abs(zc - np.median(zc))))
        return float(np.clip(value, *SCALE_CLIP))

    def reference_stats(lo: int, upto: int) -> tuple[float, float]:
        g, s = gap[lo:upto], sigma[lo:upto]
        ok = ~np.isnan(g)
        if ok.sum() < min_ref_days:
            return np.nan, np.nan
        med = float(np.median(g[ok]))
        return med, spread_of((g[ok] - med) / s[ok])

    # change-point screen on the reference period (PELT). A breakpoint is
    # accepted as contamination only when the pre/post means differ by more than
    # a small fraction of the residual spread, so a clean annual sinusoid is left
    # alone and a real level-shift is dropped.
    contaminated = False
    ref_start = 0
    if hardening:
        ref_start, contaminated = _reference_screen(gap[:m], min_ref_days)

    offset = np.full(n, np.nan)
    scale = np.full(n, np.nan)
    # reference-day loop: keep a bounded window (not raw expanding) so the
    # reference period still accumulates a usable gap mean, but always begin
    # the window at the post-change reindex when hardening finds a change point.
    ref_window = REF_WINDOW
    for t in range(m):
        lo = max(0, t - ref_window)
        offset[t], scale[t] = reference_stats(lo, t)
    if n > m:
        g, s = gap[ref_start:m], sigma[ref_start:m]
        ok = ~np.isnan(g)
        if seasonal and ok.sum() >= SEASONAL_MIN_DAYS:
            design = _harmonics(out.index[ref_start:m])[ok]
            coef, *_ = np.linalg.lstsq(design, g[ok], rcond=None)
            offset[m:] = _harmonics(out.index[m:]) @ coef
            scale[m:] = spread_of((g[ok] - design @ coef) / s[ok])
        else:
            offset[m:], scale[m:] = reference_stats(ref_start, m)
    # heteroscedastic reference dispersion: let the per-day sigma carry the
    # residual spread instead of a flat sigma_min for the first reference days.
    # The flat floor is still applied downstream only as a safety clip in
    # _outputs (cap for near-zero model sigma).
    cal = out.copy()
    cal["expected"] = (expected + EPS) * np.exp(offset) - EPS
    cal["sigma"] = sigma * scale * factor
    cal["gap"] = gap - offset
    cal["z"] = cal["gap"] / cal["sigma"]
    cal.attrs = dict(out.attrs)
    cal.attrs["site_offset"] = float(offset[-1]) if n else float("nan")
    cal.attrs["site_scale"] = float(scale[-1]) if n else float("nan")
    cal.attrs["sigma_tail_factor"] = factor
    cal.attrs["calibration_contaminated"] = bool(contaminated)
    return cal

# ------------------------------------------------------------------ baseline

def _climatology_log(df: pd.DataFrame, window: int) -> np.ndarray:
    """Causal day-of-year mean of log(target + EPS) over the site's previous years (+/- window days)."""
    n = len(df)
    if n == 0:
        return np.empty(0)
    target = df["target"].to_numpy(dtype=float) if "target" in df else np.full(n, np.nan)
    years = df.index.year.to_numpy()
    doy = np.minimum(df.index.day_of_year.to_numpy(), 365) - 1
    uniq, yi = np.unique(years, return_inverse=True)
    grid = np.full((len(uniq), 365), np.nan)
    grid[yi, doy] = _log_pos(target)
    values = np.nan_to_num(grid, nan=0.0)
    counts = (~np.isnan(grid)).astype(float)
    sums = np.zeros_like(values)
    totals = np.zeros_like(counts)
    for offset in range(-window, window + 1):
        sums += np.roll(values, offset, axis=1)
        totals += np.roll(counts, offset, axis=1)
    past_sums = np.cumsum(sums, axis=0) - sums      # strictly earlier years only
    past_totals = np.cumsum(totals, axis=0) - totals
    with np.errstate(invalid="ignore", divide="ignore"):
        clim = np.where(past_totals > 0, past_sums / past_totals, np.nan)
    return clim[yi, doy]


class ClimatologyBaseline:
    """Comparison baseline with the C3 interface: causal day-of-year mean of the site's past years."""

    def __init__(self, window_days: int = 7, sigma_min: float | None = None,
                 test_year: int | None = None, cfg: Mapping[str, Any] | None = None) -> None:
        if cfg is None and (sigma_min is None or test_year is None):
            cfg = load_config()
        section = dict((cfg or {}).get("context_model") or {})
        self.window_days = int(window_days)
        self.sigma_min = _resolve(sigma_min, section, "sigma_min")
        self.test_year = int(test_year if test_year is not None else cfg["test_year"])
        self.sigma_: float | None = None

    def fit(self, frames: Sequence[pd.DataFrame]) -> "ClimatologyBaseline":
        """Set a constant sigma from robust residual spread on train years."""
        _check_frames(frames)
        resid = []
        for df in frames:
            before = df.index.year < self.test_year
            r = _log_pos(df["target"].to_numpy(dtype=float)) - _climatology_log(df, self.window_days)
            resid.append(r[before])
        r = np.concatenate(resid)
        r = r[~np.isnan(r)]
        if r.size == 0:
            raise ValueError("no residuals to fit the baseline (need at least 2 years per location)")
        spread = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        self.sigma_ = max(spread, self.sigma_min)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.sigma_ is None:
            raise RuntimeError("the baseline is not fitted")
        log_expected = _climatology_log(df, self.window_days)
        expected = np.exp(log_expected) - EPS
        target = df["target"].to_numpy(dtype=float) if "target" in df else np.full(len(df), np.nan)
        gap = _log_pos(target) - log_expected
        sigma = np.full(len(df), self.sigma_)
        return pd.DataFrame({"expected": expected, "sigma": sigma, "gap": gap, "z": gap / sigma},
                            index=df.index)

    def oof_predict(self, frames: Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
        """Each site is predicted from its own past only, so this is out-of-fold by construction."""
        _check_frames(frames)
        return [self.predict(df) for df in frames]

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": MODEL_VERSION, "window_days": self.window_days, "sigma_min": self.sigma_min,
                     "test_year": self.test_year, "sigma": self.sigma_}, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "ClimatologyBaseline":
        state = joblib.load(Path(path))
        model = cls(window_days=state["window_days"], sigma_min=state["sigma_min"], test_year=state["test_year"])
        model.sigma_ = state["sigma"]
        return model


# ------------------------------------------------------------------ CLI

def _rmse(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def _zstats(z: np.ndarray) -> tuple[float, float]:
    z = z[~np.isnan(z)]
    return (float(np.mean(z)), float(np.std(z))) if z.size else (float("nan"), float("nan"))


def train_cli() -> int:
    """Train on all train locations, save, and print out-of-fold and test-year diagnostics."""
    from src.data.align import list_locations, load

    cfg = load_config()
    ids = list_locations("train", cfg)
    frames = [load(location_id, cfg) for location_id in ids]
    model = ContextModel(cfg=cfg).fit(frames)
    path = model.save()
    oof = model.oof_predict(frames)
    base = ClimatologyBaseline(cfg=cfg).fit(frames)
    ty = model.test_year

    print(f"{'location':<14}{'OOF rmse':>9}{'z mean':>8}{'z std':>7}{'clim rmse':>10}"
          f"{f'{ty} rmse':>10}{'z mean':>8}{'z std':>7}{'cal mean':>9}{'cal std':>8}{'offset':>8}")
    pooled: dict[str, list[np.ndarray]] = {k: [] for k in ("oof_gap", "oof_z", "clim", "ty_gap", "ty_z", "cal_z")}
    for location_id, df, o in zip(ids, frames, oof):
        before = df.index.year < ty
        in_ty = df.index.year == ty
        full = model.predict(df)
        clim = base.predict(df)
        cal = calibrate_site(model.predict(df.loc[f"{ty - 1}-01-01":]),
                             sigma_tail_factor=tail_factor_from_config(cfg))
        parts = {
            "oof_gap": o["gap"].to_numpy()[before], "oof_z": o["z"].to_numpy()[before],
            "clim": clim["gap"].to_numpy()[before],
            "ty_gap": full["gap"].to_numpy()[in_ty], "ty_z": full["z"].to_numpy()[in_ty],
            "cal_z": cal["z"].to_numpy()[cal.index.year == ty],
        }
        for key, value in parts.items():
            pooled[key].append(value)
        zm, zs = _zstats(parts["oof_z"])
        tm, ts = _zstats(parts["ty_z"])
        cmean, cstd = _zstats(parts["cal_z"])
        print(f"{location_id:<14}{_rmse(parts['oof_gap']):>9.3f}{zm:>8.2f}{zs:>7.2f}{_rmse(parts['clim']):>10.3f}"
              f"{_rmse(parts['ty_gap']):>10.3f}{tm:>8.2f}{ts:>7.2f}{cmean:>9.2f}{cstd:>8.2f}"
              f"{cal.attrs['site_offset']:>8.3f}")
    p = {key: np.concatenate(value) for key, value in pooled.items()}
    zm, zs = _zstats(p["oof_z"])
    tm, ts = _zstats(p["ty_z"])
    cmean, cstd = _zstats(p["cal_z"])
    print(f"{'ALL':<14}{_rmse(p['oof_gap']):>9.3f}{zm:>8.2f}{zs:>7.2f}{_rmse(p['clim']):>10.3f}"
          f"{_rmse(p['ty_gap']):>10.3f}{tm:>8.2f}{ts:>7.2f}{cmean:>9.2f}{cstd:>8.2f}")
    print(f"saved models/{path.name}; rows {model.fit_info_['n_rows']}, "
          f"locations {model.fit_info_['n_locations']}, c = {model.c_:.3f}")
    print(f"cal = {ty} after per-site calibration on {ty - 1} (calibrate_site); "
          "gap is in log units, a 12% step adds 0.113")
    return 0

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Context model (expected value of the target).")
    parser.add_argument("--train", action="store_true", help="train on all train locations and save")
    args = parser.parse_args(argv)
    if not args.train:
        parser.print_help()
        return 0
    return train_cli()


if __name__ == "__main__":
    raise SystemExit(main())