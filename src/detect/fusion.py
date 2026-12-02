"""Fuse the four detector scores into p_compromise and an attack type.

Input `det` (one row per day): step_score, drift_score, replay_score, consistency_score,
replay_exact, stuck, gap, step_est_start, drift_est_start (Timestamp or NaT, set while
that detector alarms). Missing score columns count as 0, NaN as 0.

rules mode: p_i = sigmoid(slope * (score_i - 1)) for the four scores;
            p = 1 - prod(1 - p_i). A score of exactly 1 (the alarm threshold) gives p_i = 0.5.
lr mode:    LogisticRegression on the four scores and their causal 7-day maxima,
            loaded from models/fusion.joblib (falls back to rules if the file is missing).
Both modes: an exact replay or a stuck run forces p >= 0.99 (column `forced`).

attack_type (causal, per day): "censor" if the target is in a deleted stretch, "stuck" /
"replay" if those fired; otherwise, when a
step, drift or consistency score reaches LABEL_LEVEL, the gap is fitted as a step and
as a ramp from an anchor fixed when the alarm episode starts (the earliest detector
start estimate, or `lookback` days back when neither detector has one) to the current
day, and the better shape wins; else "none". The fit has to reach the current day: a
ramp is only distinguishable from a step by the days it has already spent rising. The shape settings (penalty, minimum ramp length, lookback) come from config
fusion.shape_penalty / shape_min_ramp / shape_lookback (tuned on train data).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common import PATHS, get_logger, load_config
from src.detect.drift import MIN_RAMP_DAYS, SHAPE_PENALTY, classify_shape

log = get_logger(__name__)

SCORE_COLUMNS: tuple[str, ...] = ("step_score", "drift_score", "replay_score", "consistency_score")
FEATURE_COLUMNS: list[str] = list(SCORE_COLUMNS) + [f"{c}_max7" for c in SCORE_COLUMNS]
ATTACK_TYPES: tuple[str, ...] = ("none", "step", "drift", "replay", "stuck")
DEFAULT_SLOPE = 8.0
FORCED_P = 0.99
RECLASSIFY_EVERY = 7
DAILY_SHAPE_DAYS = 14
SHAPE_LOOKBACK = 90  # default: the shape fit looks back at least this far from the first alarm day
MAX_SHAPE_DAYS = 180
LABEL_LEVEL = 0.75  # step/drift/consistency scores this close to an alarm already set the type
FUSION_MODEL_NAME = "fusion.joblib"


# ------------------------------------------------------------------ inputs

def _scores(det: pd.DataFrame) -> pd.DataFrame:
    """The four scores as float, NaN or missing -> 0."""
    data = {c: det[c].astype(float) if c in det else pd.Series(0.0, index=det.index) for c in SCORE_COLUMNS}
    return pd.DataFrame(data, index=det.index).fillna(0.0).clip(lower=0.0)


def _flag(det: pd.DataFrame, col: str) -> np.ndarray:
    if col not in det:
        return np.zeros(len(det), dtype=bool)
    return det[col].fillna(False).astype(bool).to_numpy()


def _dates(det: pd.DataFrame, col: str) -> pd.DatetimeIndex:
    if col not in det:
        return pd.DatetimeIndex([pd.NaT] * len(det))
    return pd.DatetimeIndex(pd.to_datetime(det[col]))


def fusion_features(det: pd.DataFrame) -> pd.DataFrame:
    """The four scores and their causal rolling 7-day maxima (FEATURE_COLUMNS order)."""
    scores = _scores(det)
    maxima = scores.rolling(7, min_periods=1).max()
    maxima.columns = [f"{c}_max7" for c in SCORE_COLUMNS]
    return pd.concat([scores, maxima], axis=1)[FEATURE_COLUMNS]


def shape_params(section: Mapping[str, Any] | None) -> dict[str, Any]:
    """Shape-classification settings from the config `fusion` section (defaults if absent)."""
    section = dict(section or {})

    def get(key: str, default: Any, cast) -> Any:
        value = section.get(key)
        return cast(value) if value is not None else default

    return {"penalty": get("shape_penalty", SHAPE_PENALTY, float),
            "min_ramp_days": get("shape_min_ramp", MIN_RAMP_DAYS, int),
            "lookback": get("shape_lookback", SHAPE_LOOKBACK, int)}


# ------------------------------------------------------------------ probability

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def rules_probability(scores: pd.DataFrame, slope: float = DEFAULT_SLOPE) -> np.ndarray:
    """p = 1 - prod_i (1 - sigmoid(slope * (score_i - 1)))."""
    p_i = _sigmoid(slope * (scores[list(SCORE_COLUMNS)].to_numpy(dtype=float) - 1.0))
    return 1.0 - np.prod(1.0 - p_i, axis=1)


def fit_fusion(X: pd.DataFrame | np.ndarray, y: np.ndarray | pd.Series) -> Pipeline:
    """Fit the LR fusion model on fusion_features() rows and 0/1 labels."""
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("fit_fusion needs both clean (0) and attacked (1) rows")
    X = X[FEATURE_COLUMNS].to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    model = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))])
    return model.fit(X, y)


def save_fusion(model: Pipeline, path: Path | str | None = None) -> Path:
    path = Path(path) if path is not None else PATHS["models"] / FUSION_MODEL_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": FEATURE_COLUMNS, "model": model}, path)
    return path


def load_fusion(path: Path | str | None = None) -> Pipeline:
    path = Path(path) if path is not None else PATHS["models"] / FUSION_MODEL_NAME
    if not path.exists():
        raise FileNotFoundError("no fusion model; run: python -m src.eval.tune")
    state = joblib.load(path)
    if state.get("features") != FEATURE_COLUMNS:
        raise ValueError("saved fusion model uses different features; re-run tuning")
    return state["model"]


# ------------------------------------------------------------------ attack type

def attack_types(det: pd.DataFrame, scores: pd.DataFrame | None = None, penalty: float = SHAPE_PENALTY,
                 min_ramp_days: int = MIN_RAMP_DAYS, lookback: int = SHAPE_LOOKBACK) -> np.ndarray:
    """Causal per-day attack type (see module docstring)."""
    scores = scores if scores is not None else _scores(det)
    index = det.index
    n = len(det)
    labels = np.full(n, "none", dtype=object)
    stuck = _flag(det, "stuck")
    exact = _flag(det, "replay_exact")
    censored = _flag(det, "missing")
    alarm = {c: scores[c].to_numpy() >= (1.0 if c == "replay_score" else LABEL_LEVEL) for c in SCORE_COLUMNS}
    step_est = _dates(det, "step_est_start")
    drift_est = _dates(det, "drift_est_start")
    gap = det["gap"].astype(float) if "gap" in det else None
    cache: dict[tuple[pd.Timestamp, pd.Timestamp], str] = {}
    anchor = None

    for i in range(n):
        if censored[i]:
            # a deleted stretch is typed before any shape test: there is no value to fit
            labels[i] = "censor"
            anchor = None
            continue
        if stuck[i]:
            labels[i] = "stuck"
            continue
        if exact[i] or alarm["replay_score"][i]:
            labels[i] = "replay"
            continue
        end = index[i]
        if not (alarm["step_score"][i] or alarm["drift_score"][i] or alarm["consistency_score"][i]):
            anchor = None
            continue
        if anchor is None:
            starts = [d for d in (step_est[i], drift_est[i]) if not pd.isna(d) and d <= end]
            # The attack began at the earliest detector estimate. Flooring the anchor at
            # end - lookback (as this did) pointed the fit at the pre-attack period
            # whenever the alarm came late, which is why every drift was typed as a step.
            anchor = min(starts) if starts else end - pd.Timedelta(days=int(lookback))
            anchor = max(anchor, end - pd.Timedelta(days=MAX_SHAPE_DAYS))
        if gap is None:
            labels[i] = "step"
            continue
        # The window must reach today: a ramp is only distinguishable from a step by the
        # days it has spent rising. Keep the old trailing-edge quantisation (so a long
        # episode is refitted weekly) but measure the span from the anchor to today.
        span = (end - anchor).days
        end_eff = end
        if span > DAILY_SHAPE_DAYS:
            end_eff = end - pd.Timedelta(days=span % RECLASSIFY_EVERY)
        key = (anchor, end_eff)
        if key not in cache:
            cache[key] = classify_shape(gap, anchor, end_eff, min_ramp_days=int(min_ramp_days), penalty=float(penalty))
        labels[i] = cache[key]
    return labels


# ------------------------------------------------------------------ fusion

def fuse(det: pd.DataFrame, cfg: Mapping[str, Any] | None = None, lr_model: Pipeline | None = None) -> pd.DataFrame:
    """DataFrame[p_compromise, attack_type, forced] on det.index.

    Uses LR if lr_model is given or cfg fusion.mode is "lr" (loading models/fusion.joblib;
    rules if that file is missing), otherwise the rules formula.
    """
    cfg = cfg if cfg is not None else load_config()
    section = dict(cfg.get("fusion") or {})
    slope = float(section.get("slope") or DEFAULT_SLOPE)
    scores = _scores(det)

    model = lr_model
    if model is None and section.get("mode") == "lr":
        try:
            model = load_fusion()
        except FileNotFoundError:
            log.warning("fusion mode is 'lr' but no fusion model exists; using rules")
    if model is not None:
        X = fusion_features(det).to_numpy(dtype=float)
        p = model.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
    else:
        p = rules_probability(scores, slope)

    forced = _flag(det, "replay_exact") | _flag(det, "stuck") | _flag(det, "missing")
    p = np.where(forced, np.maximum(p, FORCED_P), p)
    p = np.clip(np.nan_to_num(p, nan=0.0), 0.0, 1.0)
    labels = attack_types(det, scores, **shape_params(section))
    return pd.DataFrame({"p_compromise": p, "attack_type": labels, "forced": forced}, index=det.index)