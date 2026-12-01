import numpy as np
import pandas as pd
import pytest

from src.common import load_config
from src.data.align import load
from src.detect.context_model import ContextModel
from src.eval import red_team as RT


@pytest.fixture(scope="module")
def oracle():
    cfg = load_config()
    o = RT.clean_oracle(load("kairouan", cfg), ContextModel.load(), cfg, horizon=30)
    assert o is not None
    return o


def test_clean_run_has_no_alarm(oracle):
    assert oracle.first_alarm(1.0) is None


def test_big_step_is_detected(oracle):
    fa = oracle.first_alarm(1.12)
    assert fa is not None and fa < 30


def test_oracle_does_not_change_the_data(oracle):
    before = oracle.clean.copy()
    oracle.first_alarm(1.3)
    assert np.array_equal(before, oracle.clean)


def test_envelope_is_between_zero_and_twelve_percent(oracle):
    size = RT.max_undetected(oracle, 30, steps=5)
    assert 0.0 <= size < 0.12


def test_config_for_sensor_class_copies_the_config():
    cfg = {"consistency": {"sensor_class": "GRIDDED", "clearsky_tol": 0.0}, "test_year": 2024}
    out = RT.config_for_sensor_class(cfg, "cimc_b")
    assert out["consistency"]["sensor_class"] == "CIMC_B"
    assert cfg["consistency"]["sensor_class"] == "GRIDDED" and out["test_year"] == 2024


def test_greedy_bias_stays_hidden(oracle):
    bias, caught = RT.greedy_attack(oracle, 14, steps=4)
    assert len(bias) == 14 and caught is None
    assert (bias >= 0).all() and (bias <= RT.MAX_SIZE).all()
    assert oracle.first_alarm(1.0 + np.concatenate([bias, np.zeros(16)])) is None


def _tiny_oracle(monkeypatch, start="2023-06-01", horizon=30):
    """An Oracle over a hand-made frame, with the pipeline replaced by a recorder."""
    index = pd.date_range("2023-01-01", periods=400, freq="D")
    frame = pd.DataFrame({"target": 100.0, "nb_0": 80.0, "nb_1": 90.0,
                          "ctx_CLRSKY_SFC_SW_DWN": 200.0, "ndvi": 0.5, "cloud": 0.0,
                          "days_since_clear": 1.0}, index=index)
    seen: dict = {}

    def fake_pipeline(df, model, cfg):
        seen["frame"] = df.copy()
        return pd.DataFrame({"action": "ok"}, index=df.index)

    monkeypatch.setattr(RT, "run_pipeline", fake_pipeline)
    return RT.Oracle(frame, None, {"test_year": 2023}, start, horizon), seen


def test_edited_columns_resolves_groups():
    assert RT.EDIT_PREFIXES == {"nb": "nb_", "ctx": "ctx_"}


def test_sensor_only_edit_leaves_the_context_alone(monkeypatch):
    oracle, seen = _tiny_oracle(monkeypatch)
    assert oracle.edited_columns(("target",)) == ["target"]
    assert oracle.edited_columns(("target", "nb")) == ["target", "nb_0", "nb_1"]
    assert "ctx_CLRSKY_SFC_SW_DWN" in oracle.edited_columns(("target", "nb", "ctx"))

    oracle.first_alarm(1.12)
    out = seen["frame"]
    assert out["target"].iloc[-1] == pytest.approx(112.0)
    assert out["nb_0"].iloc[-1] == pytest.approx(80.0)
    assert out.index[oracle.pos - 1] == pd.Timestamp("2023-05-31")
    assert out["target"].iloc[oracle.pos - 1] == pytest.approx(100.0)


def test_coordinated_edit_moves_the_context_with_the_target(monkeypatch):
    oracle, seen = _tiny_oracle(monkeypatch)
    oracle.first_alarm(1.12, edit=("target", "nb", "ctx"))
    out = seen["frame"]
    assert out["target"].iloc[-1] == pytest.approx(112.0)
    assert out["nb_0"].iloc[-1] == pytest.approx(80.0 * 1.12)
    assert out["nb_1"].iloc[-1] == pytest.approx(90.0 * 1.12)
    assert out["ctx_CLRSKY_SFC_SW_DWN"].iloc[-1] == pytest.approx(200.0 * 1.12)
    assert out["ndvi"].iloc[-1] == pytest.approx(0.5)      # not the sensor feed
    assert out["target"].iloc[oracle.pos - 1] == pytest.approx(100.0)


def test_coordinated_edit_hides_at_least_as_much(oracle):
    sensor = RT.max_undetected(oracle, 30, 1, {}, steps=4)
    coord = RT.max_undetected(oracle, 30, 1, {}, steps=4, edit=("target", "nb", "ctx"))
    assert 0.0 <= coord <= RT.MAX_SIZE
    assert coord >= sensor - 0.01