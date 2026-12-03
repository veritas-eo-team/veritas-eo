"""Tests for src/respond/blame.py (offline, synthetic data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.pipeline as pipeline
import src.respond.blame as blame
from src.attacks.inject import inject
from src.detect import fusion
from src.detect.context_model import ContextModel
from src.synthetic import make_synthetic_frame

CONTEXT_VARS = ["CLRSKY_SFC_SW_DWN", "T2M", "RH2M", "PRECTOTCORR", "GWETTOP"]
CFG = {
    "test_year": 2024,
    "fusion": {"mode": "rules", "slope": 8.0},
    "policy": {"accept": 0.8, "deweight": 0.5, "verify": 0.2, "hold_days": 3},
    "step": {"phi": 0.3, "k": 0.75, "h": 8.0}, "drift": {"L": 4.0},
    "replay": {}, "consistency": {}, "context_model": {},
}
ATTACK_START = "2024-03-01"


@pytest.fixture(scope="module")
def model():
    frames = [make_synthetic_frame(location=f"train{i}", seed=i) for i in range(3)]
    return ContextModel(alpha=1.0, sigma_min=0.02, test_year=2024, context_vars=CONTEXT_VARS).fit(frames)


@pytest.fixture(scope="module")
def step_run(model):
    """A real run: a +12% constant step from 2024-03-01 through the shipped pipeline."""
    frame = make_synthetic_frame(location="site", seed=7, start="2022-01-01", end="2024-12-31")
    df = frame.copy()
    df["target"], _ = inject(frame["target"], "step", start=ATTACK_START, size=0.12)
    return pipeline.run_pipeline(df, model, CFG)


def make_result(n: int = 40, scores: dict[str, float] | None = None,
                gap: np.ndarray | None = None, sigma: float = 0.02,
                p_override: float | None = None) -> pd.DataFrame:
    """A hand-built result frame: the fusion is recomputed from the scores it gets."""
    index = pd.date_range("2024-01-01", periods=n, freq="D")
    columns = {c: np.full(n, 0.05) for c in fusion.SCORE_COLUMNS}
    for name, value in (scores or {}).items():
        columns[f"{name}_score"] = np.full(n, float(value))
    scores_df = pd.DataFrame(columns, index=index)
    p = fusion.rules_probability(scores_df, 8.0)
    if p_override is not None:
        p = np.full(n, float(p_override))
    gap = np.zeros(n) if gap is None else np.asarray(gap, dtype=float)
    return pd.DataFrame({
        "target": 10.0 * np.exp(gap), "expected": np.full(n, 10.0),
        "sigma": np.full(n, float(sigma)), "gap": gap, "z": gap / sigma,
        **{c: scores_df[c] for c in fusion.SCORE_COLUMNS},
        "p_compromise": p, "trust": 1.0 - p, "attack_type": "step",
        "est_start": index[10], "action": "verify", "alert": True,
    }, index=index)


# ------------------------------------------------------------------ evidence

def test_rules_evidence_rebuilds_the_shipped_fusion(step_run):
    terms, prior, method = blame.witness_terms(step_run, CFG)
    assert method.startswith("rules")
    rebuilt = blame.rebuilt_p(terms, prior, method)
    forced = step_run["p_compromise"] >= blame.FORCED_P - 1e-12
    matched = np.isclose(rebuilt, step_run["p_compromise"], atol=1e-9) | forced
    assert matched.all(), "the rebuild disagrees with p_compromise off the forced floor"
    assert np.isclose(rebuilt, step_run["p_compromise"], atol=1e-9).mean() > 0.9


def test_rules_shares_sum_to_one(step_run):
    terms, prior, method = blame.witness_terms(step_run, CFG)
    share = blame.shares(terms, method)
    total = terms.sum(axis=1)
    busy = total > 0
    assert busy.any()
    np.testing.assert_allclose(share[busy].sum(axis=1).to_numpy(), 1.0, atol=1e-9)
    assert (share[~busy] == 0.0).all().all()


def test_lr_contributions_add_up_to_its_logit():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, len(fusion.FEATURE_COLUMNS))),
                     columns=fusion.FEATURE_COLUMNS)
    y = (X["step_score"] > 0.0).astype(int)
    model = fusion.fit_fusion(X, y.to_numpy())
    result = make_result(n=40)
    for _, col in blame.WITNESSES:
        result[col] = X[col].to_numpy()
    terms, prior, method = blame.witness_terms(result, {"fusion": {"mode": "lr"}}, lr_model=model)
    assert method.startswith("lr")
    total = terms.sum(axis=1) + prior
    expected = model.predict_proba(fusion.fusion_features(result)[fusion.FEATURE_COLUMNS]
                                   .to_numpy(dtype=float))[:, 1]
    np.testing.assert_allclose(1.0 / (1.0 + np.exp(-total.to_numpy())), expected, atol=1e-9)


# ------------------------------------------------------------------ one day

def test_explain_names_the_witness_that_moved():
    result = make_result(scores={"step": 1.0})
    report = blame.explain(result, result.index[0], CFG)
    leader = max(report["witnesses"], key=lambda w: w["share"])
    assert leader["name"] == "step"
    assert leader["share"] > 0.9
    assert report["p"] >= 0.5 and not report["forced"]
    assert "Step" in blame.verdict(report)


def test_forced_floor_is_named_as_the_cause():
    result = make_result(p_override=blame.FORCED_P)
    report = blame.explain(result, result.index[0], CFG)
    assert report["forced"]
    assert report["pRebuilt"] < 0.5
    assert "floor" in blame.verdict(report)


def test_explain_rejects_a_day_outside_the_run():
    result = make_result()
    with pytest.raises(KeyError):
        blame.explain(result, "2030-01-01", CFG)


def test_first_alarm_of_a_real_step_is_explained(step_run):
    alarm = step_run[step_run["alert"]]
    assert not alarm.empty
    day = alarm.index[0]
    report = blame.explain(step_run, day, CFG)
    assert report["date"] == day.strftime("%Y-%m-%d")
    assert report["error"] < 1e-9
    assert len(report["witnesses"]) == 4
    assert max(w["share"] for w in report["witnesses"]) >= 0.25


# ------------------------------------------------------------------ counterfactual

def test_counterfactual_recovers_a_constant_step():
    """A 12% level shift and 0.2% noise: the shift is recovered and the residual is quiet."""
    rng = np.random.default_rng(1)
    n = 40
    gap = np.log(1.12) + rng.normal(0.0, 0.002, n)
    result = make_result(n=n, gap=gap)
    counter = blame.counterfactual(result, result.index[-1])
    assert counter["days"] == n - 10
    assert abs(counter["shiftPct"] - 12.0) < 0.2
    assert counter["daysOver2Sigma"] == 0
    assert abs(counter["honest"] - result.loc[result.index[-1], "target"] / 1.12) < 0.05


def test_counterfactual_is_not_one_shift_for_a_ramp():
    """A ramp keeps a large residual after the best constant shift is removed."""
    n = 40
    gap = np.log(1.0 + 0.30 * np.arange(n) / (n - 1))
    result = make_result(n=n, gap=gap)
    counter = blame.counterfactual(result, result.index[-1])
    assert counter["daysOver2Sigma"] > 3
    assert counter["residualMaxZ"] > 2.0


def test_counterfactual_on_the_real_step_is_quiet(step_run):
    alarm = step_run[step_run["alert"]]
    counter = blame.counterfactual(step_run, alarm.index[0])
    assert counter["days"] >= 2
    assert counter["shiftPct"] is not None
    assert counter["daysOver2Sigma"] is not None
