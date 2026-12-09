"""Replay and stuck-value detector (contract C4).

Exact repeats: the m-day window of the target (rounded to `decimals`) ending at day t
is "exact" if it equals an earlier, non-overlapping window (ending at or before t - m).
Windows are kept in a dict keyed by their rounded values. Near-constant windows
(std < min_window_std, e.g. 7 days of zero rain) are skipped because they repeat
naturally.

Near copies: Euclidean distance (not z-normalised) from the window ending at t to its
nearest earlier non-overlapping window (a left matrix profile, computed directly with
chunked matrix products). near = 1 - d / (sqrt(m) * local_std), where local_std is the
causal rolling std of the target over std_window days. In deserts clear days look alike,
so a near copy only alarms if the context disagrees: rolling mean |z| over the window
> disagree_thr.

Short copies: exact matching also runs at the window lengths in `m_scales` (default 3
and 5 days), so a replay shorter than `m` is still a replay. A short window repeats by
nature (two sunny days look alike), so a short-scale exact copy only counts when the
context disagrees: rolling mean |z| over that window > disagree_thr. The near-copy
profile stays at `m` only, because near-similarity over three days is dominated by
natural repeats.

Stuck: a run of >= stuck_run identical (rounded) values.

Censoring: a run of >= missing_run deleted (NaN) target values. Deleting is the one
attack the other signals cannot see: every score is built from differences, and a
missing day has nothing to compare. A gap longer than natural missingness therefore
scores as hard evidence, and a substituted value would already trip the stuck test.

score = max(2.0 if exact, near score, 2.0 if stuck, 2.0 if censored); alarm = score >= 1.
near score = near / near_thr * min(disagreement / disagree_thr, 1), capped at 0.99 when
the context does not disagree. All signals are causal; NaN days score 0.

Attribution: from the first alarm the copied stretch is extended forward while the
target still equals the source shifted by the matched offset (span_tol), giving
source_end and copy_end next to est_start and source_start.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.common import get_logger, load_config

log = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "m": 7,
    "m_scales": (3, 5),
    "decimals": 2,
    "near_thr": 0.8,
    "disagree_thr": 2.0,
    "stuck_run": 5,
    "missing_run": 10,
    "min_window_std": 0.02,
    "std_window": 30,
    "span_tol": 0.02,
}
INT_KEYS = ("m", "decimals", "stuck_run", "missing_run", "std_window")
FLOAT_KEYS = ("near_thr", "disagree_thr", "min_window_std", "span_tol")
EXACT_SCORE = 2.0
STUCK_SCORE = 2.0
MISSING_SCORE = 2.0
NO_DISAGREE_CAP = 0.99
CHUNK = 256


# ------------------------------------------------------------------ params

def merge_params(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """DEFAULTS overridden by non-None values in `params`; validated."""
    merged = dict(DEFAULTS)
    for key, value in (params or {}).items():
        if value is not None:
            merged[key] = value
    for key in INT_KEYS:
        merged[key] = int(merged[key])
    merged["m_scales"] = tuple(sorted({int(s) for s in merged["m_scales"]} - {merged["m"]}))
    for key in FLOAT_KEYS:
        merged[key] = float(merged[key])
    if merged["m"] < 2:
        raise ValueError("replay.m must be at least 2")
    if any(s < 2 for s in merged["m_scales"]):
        raise ValueError("replay.m_scales entries must be at least 2")
    if merged["stuck_run"] < 2:
        raise ValueError("replay.stuck_run must be at least 2")
    if merged["missing_run"] < 2:
        raise ValueError("replay.missing_run must be at least 2")
    if not 0.0 < merged["near_thr"] <= 1.0:
        raise ValueError("replay.near_thr must be in (0, 1]")
    if merged["disagree_thr"] <= 0:
        raise ValueError("replay.disagree_thr must be positive")
    if merged["std_window"] < 3:
        raise ValueError("replay.std_window must be at least 3")
    if merged["span_tol"] < 0:
        raise ValueError("replay.span_tol must be non-negative")
    return merged


def params_from_config(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Replay parameters from the config `replay` section (tuned.yaml included)."""
    cfg = cfg if cfg is not None else load_config()
    return merge_params(cfg.get("replay"))


# ------------------------------------------------------------------ building blocks

def window_stats(x: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(windows, valid, std) for every m-day window; window k covers days k..k+m-1."""
    if len(x) < m:
        return np.empty((0, m)), np.zeros(0, dtype=bool), np.zeros(0)
    w = sliding_window_view(np.asarray(x, dtype=float), m)
    valid = ~np.isnan(w).any(axis=1)
    std = np.full(len(w), np.nan)
    if valid.any():
        std[valid] = w[valid].std(axis=1)
    return w, valid, std


def exact_matches(x: np.ndarray, m: int, decimals: int, eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per day: True if the window ending there equals an earlier non-overlapping window.

    Returns (exact[n], source window start position[n], -1 if none). The earliest
    matching window is reported as the source.
    """
    n = len(x)
    exact = np.zeros(n, dtype=bool)
    source = np.full(n, -1, dtype=int)
    n_windows = n - m + 1
    if n_windows <= 0:
        return exact, source
    q = np.rint(np.where(np.isnan(x), 0.0, x) * 10.0 ** decimals).astype(np.int64)
    seen: dict[bytes, int] = {}
    for kt in range(n_windows):
        kc = kt - m  # newest window that no longer overlaps the query window
        if kc >= 0 and eligible[kc]:
            seen.setdefault(q[kc:kc + m].tobytes(), kc)
        if eligible[kt]:
            j = seen.get(q[kt:kt + m].tobytes())
            if j is not None:
                exact[kt + m - 1] = True
                source[kt + m - 1] = j
    return exact, source


def nearest_earlier(windows: np.ndarray, eligible: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Euclidean distance from each window to its nearest earlier window starting <= k - m.

    Returns (distance[n_windows], source start[n_windows]); inf / -1 if none.
    """
    n_windows = len(windows)
    dist = np.full(n_windows, np.inf)
    source = np.full(n_windows, -1, dtype=int)
    if n_windows <= m:
        return dist, source
    wf = np.where(eligible[:, None], windows, 0.0)
    norms = np.einsum("ij,ij->i", wf, wf)
    for c0 in range(m, n_windows, CHUNK):
        rows = np.arange(c0, min(n_windows, c0 + CHUNK))
        width = int(rows[-1]) - m + 1
        d2 = norms[rows, None] + norms[None, :width] - 2.0 * (wf[rows] @ wf[:width].T)
        cols = np.arange(width)
        bad = (cols[None, :] > rows[:, None] - m) | ~eligible[None, :width] | ~eligible[rows][:, None]
        d2[bad] = np.inf
        j = np.argmin(d2, axis=1)
        best = d2[np.arange(len(rows)), j]
        ok = np.isfinite(best)
        dist[rows[ok]] = np.sqrt(np.maximum(best[ok], 0.0))
        source[rows[ok]] = j[ok]
    return dist, source


def stuck_runs(x: np.ndarray, decimals: int, run: int) -> tuple[np.ndarray, np.ndarray]:
    """(stuck[n], run start position[n]): True once >= `run` identical rounded values in a row."""
    q = np.rint(np.asarray(x, dtype=float) * 10.0 ** decimals)
    n = len(q)
    length = np.zeros(n, dtype=int)
    start = np.arange(n)
    count, prev, s = 0, np.nan, 0
    for i, v in enumerate(q.tolist()):
        if v != v:
            count, prev = 0, np.nan
            continue
        if count > 0 and v == prev:
            count += 1
        else:
            count, s = 1, i
        prev = v
        length[i] = count
        start[i] = s
    return length >= run, start


def missing_runs(x: np.ndarray, run: int) -> tuple[np.ndarray, np.ndarray]:
    """(missing[n], run start position[n]): True once >= `run` NaN values in a row."""
    n = len(x)
    length = np.zeros(n, dtype=int)
    start = np.arange(n)
    count = 0
    for i, v in enumerate(np.asarray(x, dtype=float).tolist()):
        if v == v:
            count = 0
            continue
        count += 1
        length[i] = count
        start[i] = i - count + 1
    return length >= run, start


def rolling_disagreement(z: np.ndarray, m: int) -> np.ndarray:
    """Causal rolling mean of |z| over m days (needs half the window); NaN -> 0."""
    values = pd.Series(np.abs(np.asarray(z, dtype=float)))
    return values.rolling(m, min_periods=math.ceil(m / 2)).mean().fillna(0.0).to_numpy()


# ------------------------------------------------------------------ detector

# ------------------------------------------------------------------ scales and spans

def _scale_scores(x: np.ndarray, z: np.ndarray | None, m: int, p: Mapping[str, Any],
                  local_std: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(score, exact, exact source start, near source start) for one window length m."""
    n = len(x)
    windows, valid, wstd = window_stats(x, m)
    eligible = valid & (np.nan_to_num(wstd, nan=0.0) >= p["min_window_std"])
    exact, exact_src = exact_matches(x, m, p["decimals"], eligible)
    disagree = rolling_disagreement(z, m) if z is not None else np.zeros(n)
    if m != p["m"]:
        # a short window repeats naturally, so only an exact copy that the context
        # contradicts counts; this `exact` also drives the fusion's forced flag
        exact = exact & (disagree > p["disagree_thr"])
    score = np.where(exact, EXACT_SCORE, 0.0)
    near_src = np.full(n, -1, dtype=int)
    if m == p["m"] and len(windows):
        dist, src = nearest_earlier(windows, eligible, m)
        days = np.arange(m - 1, n)
        k = days - m + 1
        ls = local_std[days]
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.clip(1.0 - dist[k] / (math.sqrt(m) * ls), 0.0, 1.0)
        ok = eligible[k] & np.isfinite(dist[k]) & (ls > 0)
        near = np.zeros(n)
        near[days[ok]] = values[ok]
        near_src[days[ok]] = src[k][ok]
        s_near = near / p["near_thr"] * np.minimum(disagree / p["disagree_thr"], 1.0)
        s_near = np.where(disagree > p["disagree_thr"], s_near, np.minimum(s_near, NO_DISAGREE_CAP))
        score = np.maximum(score, s_near)
    return score, exact, exact_src, near_src


def _close(a: float, b: float, decimals: int, tol: float) -> bool:
    """Equal after rounding, or within a relative tolerance of the source value."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    if np.rint(a * 10.0 ** decimals) == np.rint(b * 10.0 ** decimals):
        return True
    return abs(a - b) <= tol * max(abs(b), 1.0)


def _extend_span(x: np.ndarray, a: int, est_pos: int, src_pos: int, decimals: int, tol: float) -> int:
    """Last day of the copied stretch: target keeps equalling the source at the same offset.

    Stops at a mismatch, a NaN, or where the source would run into the copy itself.
    """
    offset = est_pos - src_pos
    last = a
    while last + 1 < len(x):
        nxt, src = last + 1, last + 1 - offset
        if src < 0 or src >= est_pos or not _close(x[nxt], x[src], decimals, tol):
            break
        last = nxt
    return last


def _stuck_end(x: np.ndarray, a: int, decimals: int) -> int:
    """Last day of the run of identical (rounded) values at position a."""
    q = np.rint(np.asarray(x, dtype=float) * 10.0 ** decimals)
    last = a
    while last + 1 < len(q) and q[last + 1] == q[a]:
        last += 1
    return last


# ------------------------------------------------------------------ detector

def detect(target: pd.Series, z: pd.Series | None = None, params: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Contract C4: DataFrame[score, alarm, exact, stuck, m_matched] on target.index.

    attrs: est_start (first day of the matched window or stuck run at the first alarm),
    source_start (start of the copied window, None for stuck), source_end and copy_end
    (end of the copied stretch), span_days, match ("exact"/"near"/"stuck"/None),
    match_m (window length that matched), first_alarm.
    """
    p = merge_params(params)
    index = target.index
    x = target.to_numpy(dtype=float)
    n = len(x)
    zz = None if z is None else z.reindex(index).to_numpy(dtype=float)
    local_std = target.rolling(p["std_window"], min_periods=10).std().to_numpy()

    score = np.zeros(n)
    m_matched = np.zeros(n, dtype=int)
    exact = np.zeros(n, dtype=bool)
    exact_src = np.full(n, -1, dtype=int)
    near_src = np.full(n, -1, dtype=int)

    # longest window first: on a tie the longer, better-evidenced scale wins
    for m in sorted({p["m"], *p["m_scales"]}, reverse=True):
        s, e, e_src, n_src = _scale_scores(x, zz, m, p, local_std)
        exact |= e
        better = s > score
        if better.any():
            score[better] = s[better]
            m_matched[better] = m
            exact_src[better] = e_src[better]
            near_src[better] = n_src[better]

    stuck, run_start = stuck_runs(x, p["decimals"], p["stuck_run"])
    score = np.maximum(score, np.where(stuck, STUCK_SCORE, 0.0))
    score[np.isnan(x)] = 0.0
    # censoring: the scores above cannot see a deleted day, so a gap longer than natural
    # missingness is scored as hard evidence after the plain-NaN reset above.
    missing, gap_start = missing_runs(x, p["missing_run"])
    score = np.maximum(score, np.where(missing, MISSING_SCORE, 0.0))
    alarm = score >= 1.0
    idx_np = index.to_numpy()
    # build the start dates without np.where on datetime64: mixing a datetime array with
    # datetime64("NaT") makes numpy fall back to the deprecated "generic" timedelta unit.
    missing_start = pd.Series(pd.NaT, index=index)
    if missing.any():
        missing_start[missing] = pd.to_datetime(idx_np[gap_start[missing]])
    out = pd.DataFrame({"score": score, "alarm": alarm, "exact": exact, "stuck": stuck,
                        "missing": missing, "missing_start": missing_start,
                        "m_matched": m_matched}, index=index)

    est_start = source_start = source_end = copy_end = None
    match = first_alarm = match_m = span_days = None
    hits = np.flatnonzero(alarm)
    if hits.size:
        a = int(hits[0])
        first_alarm = index[a]
        if exact[a]:
            match, match_m = "exact", int(m_matched[a]) or p["m"]
            est_pos, src_pos = a - match_m + 1, int(exact_src[a])
        elif stuck[a]:
            match, est_pos, src_pos = "stuck", int(run_start[a]), None
        elif missing[a]:
            match, est_pos, src_pos = "missing", int(gap_start[a]), None
        else:
            match, match_m = "near", int(m_matched[a]) or p["m"]
            est_pos = a - match_m + 1
            src_pos = int(near_src[a]) if near_src[a] >= 0 else None
        est_start = index[max(est_pos, 0)]
        if match == "stuck":
            last = _stuck_end(x, a, p["decimals"])
            copy_end = index[last]
            span_days = int(last - est_pos + 1)
        elif match == "missing":
            last = a
            while last + 1 < n and np.isnan(x[last + 1]):
                last += 1
            copy_end = index[last]
            span_days = int(last - est_pos + 1)
        elif src_pos is not None and src_pos >= 0:
            source_start = index[src_pos]
            last = _extend_span(x, a, est_pos, src_pos, p["decimals"], p["span_tol"])
            copy_end = index[last]
            source_end = index[src_pos + (last - est_pos)]
            span_days = int(last - est_pos + 1)
    out.attrs.update(est_start=est_start, source_start=source_start, source_end=source_end,
                     copy_end=copy_end, span_days=span_days, match=match, match_m=match_m,
                     first_alarm=first_alarm)
    return out