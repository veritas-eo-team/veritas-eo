"""Tests for src/detect/context_model.py (offline, synthetic frames)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.detect.context_model as cm
from src.common import EPS
from src.synthetic import make_synthetic_frame

CONTEXT_VARS = ["CLRSKY_SFC_SW_DWN", "T2M", "RH2M", "PRECTOTCORR", "GWETTOP"]
TEST_YEAR = 2024


def new_model(**overrides) -> cm.ContextModel:
    params = dict(alpha=1.0, sigma_min=0.02, test_year=TEST_YEAR, context_vars=CONTEXT_VARS, n_splits=5)
    params.update(overrides)
    return cm.ContextModel(**params)


@pytest.fixture(scope="module")
def frames():
    return [make_synthetic_frame(location=f"syn{i}", seed=i) for i in range(4)]


@pytest.fixture(scope="module")
def fitted(frames):
    return new_model().fit(frames[:3])


def test_predict_columns_and_index(fitted, frames):
    out = fitted.predict(frames[3])
    assert list(out.columns) == cm.OUTPUT_COLUMNS
    assert out.index.equals(frames[3].index)
    assert (out["sigma"] >= 0.02).all()
    assert out["expected"].notna().all()


def test_clean_z_is_standardised(frames):
    oof = new_model().oof_predict(frames)
    z = pd.concat([o["z"] for o in oof]).dropna().to_numpy()
    assert abs(z.mean()) < 0.3
    assert 0.7 < z.std() < 1.5
    assert abs(np.median(np.abs(z)) - 0.674) < 0.2


def test_step_shifts_gap_by_0113_and_target_is_not_a_feature(fitted, frames):
    df = frames[3]
    clean = fitted.predict(df)
    attacked = df.copy()
    attacked.loc["2024-03-01":, "target"] *= 1.12
    out = fitted.predict(attacked)
    pd.testing.assert_series_equal(out["expected"], clean["expected"])  # expected ignores the target
    pd.testing.assert_series_equal(out["sigma"], clean["sigma"])
    shift = (out["gap"] - clean["gap"]).loc["2024-03-01":].mean()
    assert shift == pytest.approx(0.113, abs=0.003)
    assert (out["gap"] - clean["gap"]).loc[:"2024-02-29"].abs().max() == 0


def test_fit_refuses_test_split(frames):
    test_frame = make_synthetic_frame(location="hidden", seed=9, split="test")
    with pytest.raises(ValueError):
        new_model().fit(frames[:2] + [test_frame])
    with pytest.raises(ValueError):
        new_model().oof_predict(frames[:3] + [test_frame])


def test_fit_ignores_test_year_rows(fitted, frames):
    altered = []
    for df in frames[:3]:
        copy = df.copy()
        copy.loc[f"{TEST_YEAR}-01-01":, "target"] = 999.0
        altered.append(copy)
    other = new_model().fit(altered)
    np.testing.assert_allclose(other.predict(frames[3])["expected"], fitted.predict(frames[3])["expected"])


def test_save_load_round_trip(fitted, frames, tmp_path):
    path = fitted.save(tmp_path / "model.joblib")
    loaded = cm.ContextModel.load(path)
    pd.testing.assert_frame_equal(loaded.predict(frames[3]), fitted.predict(frames[3]))
    assert loaded.c_ == fitted.c_
    assert loaded.sigma_quantile == fitted.sigma_quantile


def test_oof_is_out_of_fold_by_location(frames):
    model = new_model()
    oof = model.oof_predict(frames)
    assert len(oof) == len(frames)
    for out, df in zip(oof, frames):
        assert out.index.equals(df.index)
    for location, seen in model.oof_folds_.items():
        assert location not in seen
    # with 4 locations each fold leaves exactly one out: equal to a fit on the other three
    reference = new_model().fit(frames[1:]).predict(frames[0])
    np.testing.assert_allclose(oof[0]["expected"], reference["expected"])
    np.testing.assert_allclose(oof[0]["sigma"], reference["sigma"])


def test_fixed_feature_width(frames):
    full = frames[0]
    two = full.drop(columns=["nb_2", "nb_3"])
    bare = full.drop(columns=["nb_0", "nb_1", "nb_2", "nb_3", "ndvi", "cloud", "days_since_clear",
                              "ctx_CLRSKY_SFC_SW_DWN"])
    names = cm.feature_names(CONTEXT_VARS)
    for df in (full, two, bare):
        assert list(cm.build_features(df, CONTEXT_VARS).columns) == names
    assert "target" not in " ".join(names)


def test_predict_without_neighbours_or_satellite(fitted, frames):
    bare = frames[3].drop(columns=["nb_0", "nb_1", "nb_2", "nb_3", "ndvi", "cloud", "days_since_clear"])
    out = fitted.predict(bare)
    assert np.isfinite(out["expected"]).all()


def test_gap_nan_where_target_missing(fitted):
    df = make_synthetic_frame(location="holes", seed=11, missing_frac=0.1)
    out = fitted.predict(df)
    missing = df["target"].isna()
    assert out.loc[missing, "gap"].isna().all() and out.loc[missing, "z"].isna().all()
    assert out["expected"].notna().all()


def test_needs_two_locations(frames):
    with pytest.raises(ValueError):
        new_model().fit([frames[0]])


def test_climatology_baseline_interface_and_causality(frames):
    base = cm.ClimatologyBaseline(sigma_min=0.02, test_year=TEST_YEAR).fit(frames[:3])
    df = frames[3]
    out = base.predict(df)
    assert list(out.columns) == cm.OUTPUT_COLUMNS
    assert out.loc[:"2018-12-31", "expected"].isna().all()   # no past year yet
    assert out.loc["2019-01-01":, "expected"].notna().all()
    prefix = base.predict(df.iloc[:1500])
    pd.testing.assert_frame_equal(prefix, out.iloc[:1500])
    assert len(base.oof_predict(frames)) == len(frames)


def test_context_model_beats_climatology(frames):
    oof = new_model().oof_predict(frames)
    base = cm.ClimatologyBaseline(sigma_min=0.02, test_year=TEST_YEAR).fit(frames)
    years = slice("2019-01-01", "2023-12-31")
    ctx = np.concatenate([o.loc[years, "gap"].to_numpy() for o in oof])
    clim = np.concatenate([base.predict(df).loc[years, "gap"].to_numpy() for df in frames])
    rmse = lambda x: np.sqrt(np.nanmean(x ** 2))
    assert rmse(ctx) < 0.7 * rmse(clim)



def _gap_frame(n: int = 900, bias: float = 0.05, step_at: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    index = pd.date_range("2020-01-01", periods=n, freq="D", name="date")
    gap = bias + rng.normal(0.0, 0.05, n)
    if step_at is not None:
        gap[step_at:] += 0.113
    sigma = np.full(n, 0.05)
    return pd.DataFrame({"expected": np.full(n, 5.0), "sigma": sigma, "gap": gap, "z": gap / sigma},
                        index=index)


def test_calibration_removes_site_offset():
    cal = cm.calibrate_site(_gap_frame())
    assert cal["gap"].iloc[:30].isna().all()             # not enough reference days yet
    assert abs(cal["gap"].iloc[365:].mean()) < 0.01
    assert cal.attrs["site_offset"] == pytest.approx(0.05, abs=0.01)
    assert 0.8 < cal["z"].iloc[365:].std() < 1.2


def test_calibration_keeps_a_later_step():
    cal = cm.calibrate_site(_gap_frame(step_at=500))
    assert cal["gap"].iloc[500:].mean() == pytest.approx(0.113, abs=0.01)


def test_calibration_is_causal():
    out = _gap_frame()
    full = cm.calibrate_site(out)
    for t in (10, 200, 400, 800):
        pd.testing.assert_frame_equal(cm.calibrate_site(out.iloc[:t]), full.iloc[:t], check_freq=False)


def test_calibrated_output_keeps_c3_identities(fitted, frames):
    df = frames[3]
    cal = cm.calibrate_site(fitted.predict(df))
    ok = cal["gap"].notna()
    lhs = np.log(df["target"][ok] + EPS) - np.log(cal["expected"][ok] + EPS)
    np.testing.assert_allclose(cal["gap"][ok], lhs, atol=1e-9)
    np.testing.assert_allclose(cal["z"][ok], cal["gap"][ok] / cal["sigma"][ok])



def test_calibration_removes_a_seasonal_bias():
    index = pd.date_range("2020-01-01", periods=900, freq="D", name="date")
    season = 0.05 * np.sin(2.0 * np.pi * (index.day_of_year.to_numpy() - 1.0) / 365.25)
    gap = season + np.random.default_rng(1).normal(0.0, 0.03, 900)
    sigma = np.full(900, 0.03)
    out = pd.DataFrame({"expected": np.full(900, 5.0), "sigma": sigma, "gap": gap, "z": gap / sigma},
                       index=index)
    cal = cm.calibrate_site(out)
    after = cal["gap"].iloc[365:].to_numpy()
    assert abs(np.corrcoef(after, season[365:])[0, 1]) < 0.15
    assert after.std() < 0.04


def test_sigma_tail_factor_default_is_a_no_op():
    out = _gap_frame()
    pd.testing.assert_frame_equal(cm.calibrate_site(out), cm.calibrate_site(out, sigma_tail_factor=1.0))
    pd.testing.assert_frame_equal(cm.calibrate_site(out),
                                  cm.calibrate_site(out, sigma_tail_factor=cm.DEFAULT_SIGMA_TAIL))
    assert cm.calibrate_site(out).attrs["sigma_tail_factor"] == 1.0


def test_sigma_tail_factor_widens_sigma_and_narrows_z():
    out = _gap_frame(step_at=500)
    base = cm.calibrate_site(out)
    wide = cm.calibrate_site(out, sigma_tail_factor=2.5)
    np.testing.assert_allclose(wide["sigma"], base["sigma"] * 2.5)
    np.testing.assert_allclose(wide["z"], base["z"] / 2.5)
    pd.testing.assert_series_equal(wide["gap"], base["gap"])
    pd.testing.assert_series_equal(wide["expected"], base["expected"])
    assert wide.attrs["sigma_tail_factor"] == 2.5
    assert wide.attrs["site_offset"] == base.attrs["site_offset"]


def test_sigma_tail_factor_is_causal():
    out = _gap_frame()
    full = cm.calibrate_site(out, sigma_tail_factor=2.5)
    for t in (10, 200, 400, 800):
        pd.testing.assert_frame_equal(cm.calibrate_site(out.iloc[:t], sigma_tail_factor=2.5),
                                      full.iloc[:t], check_freq=False)


def test_sigma_tail_factor_keeps_c3_identities(fitted, frames):
    cal = cm.calibrate_site(fitted.predict(frames[3]), sigma_tail_factor=2.5)
    ok = cal["gap"].notna()
    np.testing.assert_allclose(cal["z"][ok], cal["gap"][ok] / cal["sigma"][ok])


def test_sigma_tail_factor_validation():
    out = _gap_frame()
    for bad in (0.5, 0.9, 0.0, -1.0, 5.01):
        with pytest.raises(ValueError, match="sigma_tail_factor"):
            cm.calibrate_site(out, sigma_tail_factor=bad)
    with pytest.raises(ValueError, match="sigma_tail_factor"):
        cm.tail_factor_from_config({"context_model": {"sigma_tail_factor": 0.5}})
    assert cm.tail_factor_from_config({}) == 1.0
    assert cm.tail_factor_from_config({"context_model": {"sigma_tail_factor": 2.0}}) == 2.0


def _core_inputs(seed: int = 3, n: int = 600):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.array([f"loc{i}" for i in range(6)], dtype=object), n // 6)
    X = rng.normal(size=(len(groups), 3))
    y = X[:, 0] + 0.2 * rng.standard_t(3, len(groups))   # heavy tail, like clean z
    return X, y, groups


def test_sigma_quantile_median_is_the_shipped_calibration():
    X, y, groups = _core_inputs()
    base = cm._fit_core(X, y, groups, 1.0, 5)
    same = cm._fit_core(X, y, groups, 1.0, 5, sigma_quantile=cm.DEFAULT_SIGMA_QUANTILE)
    assert same["c"] == base["c"]
    assert cm._normal_abs_quantile(0.5) == pytest.approx(cm.MEDIAN_ABS_Z)


def test_sigma_quantile_matches_the_tail_and_widens_c():
    X, y, groups = _core_inputs()
    base = cm._fit_core(X, y, groups, 1.0, 5)
    tail = cm._fit_core(X, y, groups, 1.0, 5, sigma_quantile=0.95)
    assert tail["c"] > base["c"]          # a heavy tail needs more sigma than the median
    assert cm._normal_abs_quantile(0.95) == pytest.approx(1.959964, abs=1e-6)


def test_sigma_quantile_is_used_by_the_model():
    model = cm.ContextModel(alpha=1.0, sigma_min=0.02, test_year=2024,
                             context_vars=["T2M"], sigma_quantile=0.95)
    assert model.sigma_quantile == 0.95
    plain = cm.ContextModel(alpha=1.0, sigma_min=0.02, test_year=2024, context_vars=["T2M"])
    assert plain.sigma_quantile == cm.DEFAULT_SIGMA_QUANTILE


def test_sigma_quantile_validation():
    for bad in (0.4, 0.0, -1.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="sigma_quantile"):
            cm.check_sigma_quantile(bad)
    with pytest.raises(ValueError, match="sigma_quantile"):
        cm.quantile_from_config({"context_model": {"sigma_quantile": 0.4}})
    assert cm.quantile_from_config({}) == 0.5
    assert cm.quantile_from_config({"context_model": {"sigma_quantile": 0.9}}) == 0.9