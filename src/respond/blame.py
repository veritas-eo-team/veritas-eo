"""Why the alarm fired, and what the honest series would have been.

Two questions answered from the run that already happened, without changing it.

**Which witness moved?** The fusion is additive, so the contributions can be exact
rather than a ranking of the raw scores:

* rules mode: ``p = 1 - prod_i (1 - p_i)`` with ``p_i = sigmoid(slope * (score_i - 1))``,
  so ``e_i = -log(1 - p_i)`` and ``p = 1 - exp(-sum_i e_i)``: ``e_i`` is the evidence
  the witness supplies and the shares are exact.
* lr mode: ``prior + sum_i t_i = logit(p)``, one term per witness (its score and its
  causal 7-day maximum).

``explain()`` rebuilds p from the contributions, compares it with the run's own
``p_compromise`` and reports the error, so the breakdown is checked against the
shipped fusion instead of being asserted. A mismatch is the forced floor (an exact
replay or a stuck run: ``p >= 0.99``), not evidence.

**What would the honest series have looked like?** ``counterfactual()`` removes one
constant level shift - the robust median gap over the alarm window - from the sensor
side and reports the residual the shift does not explain. A small residual means a
sensor-only lie; a large one means the context moved with it (the coordinated edit
of ``docs/experiments/red_team.md`` section 4), and no single-sensor correction can
bring the series back.

Neither function runs a detector, moves a threshold or writes a file: the run's own
table is untouched, so no reported number can move because of this module.
"""
from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.common import get_logger, load_config

log = get_logger(__name__)

WITNESSES: tuple[tuple[str, str], ...] = (
    ("step", "step_score"), ("drift", "drift_score"),
    ("replay", "replay_score"), ("consistency", "consistency_score"))
TITLES: dict[str, str] = {"step": "Step (CUSUM)", "drift": "Drift (EWMA + slope, long bias)",
                          "replay": "Replay / stuck", "consistency": "Physics checks"}
DEFAULT_SLOPE = 8.0
FORCED_P = 0.99
MAX_WITNESS = 1.0 - 1e-12
WINDOW_DAYS = 90        # longest alarm window the counterfactual looks back over
REBUILD_TOL = 1e-6      # a larger distance from p_compromise is the forced floor


# ------------------------------------------------------------------ inputs

def _scores(result: pd.DataFrame) -> pd.DataFrame:
    """The four scores as float, NaN or missing -> 0 (the fusion's own rule)."""
    data = {name: result[col].astype(float) if col in result else pd.Series(0.0, index=result.index)
            for name, col in WITNESSES}
    return pd.DataFrame(data, index=result.index).fillna(0.0).clip(lower=0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _fusion_model(cfg: Mapping[str, Any], lr_model: Any) -> Any:
    """The LR fusion model when the config asks for it, else None (rules)."""
    if lr_model is not None:
        return lr_model
    if dict(cfg.get("fusion") or {}).get("mode") != "lr":
        return None
    from src.detect.fusion import load_fusion

    try:
        return load_fusion()
    except FileNotFoundError:
        log.warning("fusion mode is 'lr' but no fusion model exists; using rules")
        return None


# ------------------------------------------------------------------ evidence

def witness_terms(result: pd.DataFrame, cfg: Mapping[str, Any] | None = None,
                  lr_model: Any = None) -> tuple[pd.DataFrame, pd.Series, str]:
    """(per-witness terms, prior, method) for every day of a pipeline result.

    rules: the terms are evidence in nats and the prior is 0, so
    ``p = 1 - exp(-sum(terms))``. lr: the terms and the prior are logit
    contributions, so ``p = sigmoid(prior + sum(terms))``.
    """
    cfg = cfg if cfg is not None else load_config()
    scores = _scores(result)
    model = _fusion_model(cfg, lr_model)
    names = [name for name, _ in WITNESSES]
    if model is not None:
        from src.detect.fusion import FEATURE_COLUMNS, fusion_features

        scaler, lr = model.named_steps["scale"], model.named_steps["lr"]
        features = fusion_features(result)[FEATURE_COLUMNS]
        scaled = scaler.transform(features.to_numpy(dtype=float))
        coef = np.asarray(lr.coef_, dtype=float).reshape(-1)
        terms = np.zeros((len(result), len(names)))
        columns = {col: name for name, col in WITNESSES}
        for j, feature in enumerate(FEATURE_COLUMNS):
            base = feature[:-len("_max7")] if feature.endswith("_max7") else feature
            terms[:, names.index(columns[base])] += coef[j] * scaled[:, j]
        frame = pd.DataFrame(terms, columns=names, index=result.index)
        prior = pd.Series(float(np.asarray(lr.intercept_, dtype=float).reshape(-1)[0]),
                          index=result.index)
        return frame, prior, "lr (logit contributions)"

    slope = float(dict(cfg.get("fusion") or {}).get("slope") or DEFAULT_SLOPE)
    p_i = _sigmoid(slope * (scores[names].to_numpy(dtype=float) - 1.0))
    evidence = -np.log1p(-np.clip(p_i, 0.0, MAX_WITNESS))
    frame = pd.DataFrame(evidence, columns=names, index=result.index)
    return frame, pd.Series(0.0, index=result.index), "rules (noisy-OR evidence, -log(1-p_i))"


def rebuilt_p(terms: pd.DataFrame, prior: pd.Series, method: str) -> pd.Series:
    """p rebuilt from the contributions alone (the check, not the input)."""
    total = terms.sum(axis=1) + prior
    if method.startswith("rules"):
        return pd.Series(1.0 - np.exp(-np.clip(total.to_numpy(dtype=float), 0.0, 700.0)),
                         index=terms.index)
    return pd.Series(_sigmoid(total.to_numpy(dtype=float)), index=terms.index)


def shares(terms: pd.DataFrame, method: str) -> pd.DataFrame:
    """Each witness's share of the evidence (rows sum to 1 where there is evidence).

    rules: the evidence itself. lr: the positive logit contributions, because a
    negative one argues against a compromise and has no share of the alarm.
    """
    positive = terms.clip(lower=0.0) if method.startswith("lr") else terms
    total = positive.sum(axis=1)
    out = positive.div(total.replace(0.0, np.nan), axis=0).fillna(0.0)
    return out


# ------------------------------------------------------------------ counterfactual

def counterfactual(result: pd.DataFrame, day: Any, window: int = WINDOW_DAYS) -> dict[str, Any]:
    """Best unmodified series under one constant level shift, and its residual.

    The window runs from the estimated start (or `window` days back) to `day`. The
    shift is the median gap over the window, in log units; the residual is what is
    left after removing it, in days and in sigma of the run's own sigma.
    """
    stamp = pd.Timestamp(day)
    if stamp not in result.index:
        raise KeyError(f"{day} is not part of this run")
    start = pd.Timestamp(result.loc[stamp, "est_start"]) if "est_start" in result else None
    if start is None or pd.isna(start) or start > stamp:
        start = stamp
    start = max(start, stamp - pd.Timedelta(days=int(window)))
    seg = result.loc[start:stamp]
    gaps = seg["gap"].astype(float).dropna()
    empty = {"from": _iso(start), "to": _iso(stamp), "days": int(len(gaps)),
             "shiftPct": None, "residualSdPct": None, "residualMaxZ": None,
             "daysOver2Sigma": None, "observed": None, "honest": None}
    if gaps.empty:
        return empty
    shift = float(np.median(gaps.to_numpy(dtype=float)))
    residual = gaps - shift
    sigma = seg["sigma"].astype(float).reindex(gaps.index).replace(0.0, np.nan)
    z = np.abs((residual / sigma).to_numpy(dtype=float))
    z = z[np.isfinite(z)]
    observed = float(result.loc[stamp, "target"])
    sd = float(residual.std(ddof=0)) if len(residual) > 1 else float("nan")
    return {"from": _iso(gaps.index[0]), "to": _iso(stamp), "days": int(len(gaps)),
            "shiftPct": (float(np.exp(shift)) - 1.0) * 100.0,
            "residualSdPct": None if not np.isfinite(sd) else (float(np.exp(sd)) - 1.0) * 100.0,
            "residualMaxZ": None if not z.size else float(np.max(z)),
            "daysOver2Sigma": None if not z.size else int(np.sum(z > 2.0)),
            "observed": observed, "honest": observed * float(np.exp(-shift))}


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    return None if pd.isna(stamp) else stamp.strftime("%Y-%m-%d")


# ------------------------------------------------------------------ one day

def explain(result: pd.DataFrame, day: Any, cfg: Mapping[str, Any] | None = None,
            lr_model: Any = None) -> dict[str, Any]:
    """Contributions, shares, the rebuild check and the counterfactual for one day."""
    stamp = pd.Timestamp(day)
    if stamp not in result.index:
        raise KeyError(f"{day} is not part of this run")
    cfg = cfg if cfg is not None else load_config()
    terms, prior, method = witness_terms(result, cfg, lr_model)
    rebuilt = float(rebuilt_p(terms, prior, method).loc[stamp])
    share = shares(terms, method).loc[stamp]
    witness_rows = []
    for name, col in WITNESSES:
        verdict = str(result.loc[stamp, col]) if col in result else ""
        witness_rows.append({"name": name, "title": TITLES[name],
                             "score": float(result.loc[stamp, col]) if col in result else 0.0,
                             "evidence": float(terms.loc[stamp, name]),
                             "share": float(share[name]),
                             "action": verdict})
    p_run = float(result.loc[stamp, "p_compromise"])
    error = abs(p_run - rebuilt)
    forced = bool(error > REBUILD_TOL)
    return {"date": _iso(stamp), "method": method, "p": p_run, "pRebuilt": rebuilt,
            "error": error, "forced": forced, "witnesses": witness_rows,
            "counterfactual": counterfactual(result, stamp)}


def verdict(report: Mapping[str, Any]) -> str:
    """One sentence on what the breakdown and the counterfactual mean."""
    if report["forced"]:
        return ("The fusion floor decided this day, not the witnesses: an exact replay, a stuck "
                "run or a deleted stretch sets p to 0.99 by rule.")
    leader = max(report["witnesses"], key=lambda w: (w["share"], w["evidence"]))
    counter = report["counterfactual"]
    if report["p"] < 0.5:
        return "No witness carries most of the evidence: the day was not close to a compromise."
    text = f"{leader['title']} carries {leader['share']:.0%} of the evidence."
    if counter.get("daysOver2Sigma") is None:
        return text
    if counter["daysOver2Sigma"] == 0:
        return (text + f" One {counter['shiftPct']:+.1f}% level shift over {counter['days']} days "
                "explains the window: a sensor-only lie.")
    return (text + f" A {counter['shiftPct']:+.1f}% level shift leaves "
            f"{counter['daysOver2Sigma']} of {counter['days']} days above 2 sigma (max "
            f"{counter['residualMaxZ']:.1f}): the lie is not one constant level, so a single "
            "correction does not bring the series back (its shape changed, or the context moved "
            "with it).")


# ------------------------------------------------------------------ CLI

def _run(location: str, attack: str, size: float, duration: int | None, start: str | None,
         seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One attacked run through the shipped pipeline (the same cut as the API)."""
    from src.attacks.inject import inject
    from src.data.align import load
    from src.detect.context_model import ContextModel
    from src.pipeline import run_pipeline

    cfg = load_config()
    year = int(cfg["test_year"])
    settings = dict(cfg.get("eval") or {})
    window = settings.get("attack_window") or ["02-01", "09-30"]
    warmup = int(settings.get("warmup_days") or 365)
    frame = load(location, cfg)
    kw: dict[str, Any] = {"seed": int(seed), "window_start": f"{year}-{window[0]}",
                          "window_end": f"{year}-{window[1]}"}
    if attack != "none":
        kw["size"] = float(size)
        if duration is not None:
            kw["duration"] = int(duration)
    attacked, labels = inject(frame["target"], attack, start=start, **kw)
    anchor = labels["start"] if labels["start"] is not None else pd.Timestamp(f"{year}-01-01")
    begin = max(frame.index[0], anchor - pd.Timedelta(days=warmup))
    run_df = frame.loc[begin:f"{year}-12-31"].copy()
    run_df["target"] = attacked.loc[run_df.index]
    return run_pipeline(run_df, ContextModel.load(), cfg), labels


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.respond.blame",
                                 description="Explain the first alarm: which witness moved, "
                                             "and what the honest series would have been.")
    ap.add_argument("--location", default="kairouan")
    ap.add_argument("--attack", default="step", choices=("none", "step", "drift", "replay"))
    ap.add_argument("--size", type=float, default=0.12, help="bias as a fraction (0.12 = 12%%)")
    ap.add_argument("--duration", type=int, default=None)
    ap.add_argument("--start", default=None, help="YYYY-MM-DD inside the test year")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from src.pipeline import ALARM_ACTIONS

    result, labels = _run(a.location, a.attack, a.size, a.duration, a.start, a.seed)
    alarm = result[result["action"].isin(ALARM_ACTIONS)]
    if alarm.empty:
        print(f"{a.location}: no alarm for {a.attack} {a.size:.0%}")
        return 1
    day = alarm.index[0]
    report = explain(result, day, load_config())
    print(f"{a.location} | {a.attack} {a.size:+.1%} | true start {_iso(labels.get('start'))}")
    print(f"first alarm {report['date']}"
          + (f" ({(day - labels['start']).days} days later)" if labels.get("start") else "")
          + f", labelled {result.loc[day, 'attack_type']}")
    print()
    print("witness             score  evidence   share")
    for w in report["witnesses"]:
        print(f"{w['title']:<19} {w['score']:>5.2f} {w['evidence']:>9.3f} {w['share']:>6.0%}")
    print()
    print(f"p(compromise) {report['p']:.3f}; rebuilt from the contributions "
          f"{report['pRebuilt']:.3f} (error {report['error']:.1e}); method {report['method']}")
    c = report["counterfactual"]
    if c.get("shiftPct") is not None:
        print(f"counterfactual {c['from']} .. {c['to']} ({c['days']} days): "
              f"level shift {c['shiftPct']:+.1f}%")
        print(f"  honest reading on the alarm day {c['honest']:.2f} of {c['observed']:.2f} MJ/m2/day; "
              f"residual {c['residualSdPct']:.1f}% (max {c['residualMaxZ']:.1f} sigma, "
              f"{c['daysOver2Sigma']} of {c['days']} days over 2 sigma)")
    print()
    print("verdict: " + verdict(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
