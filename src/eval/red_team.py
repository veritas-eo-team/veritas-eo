"""White-box red team (Phase 2, Step 12).

The attacker has full access to VERITAS (model, settings, code) and uses it as an
oracle: every candidate attack is run through the real pipeline before it is chosen.

1. Safe-attack envelope: per site, the largest constant bias (up and down) that stays
   undetected (no verify/quarantine) for each horizon, found by bisection.
2. Greedy adaptive attacker: week by week, the largest bias that keeps the whole run
   alarm-free up to the end of that week; earlier weeks stay fixed.
3. Optional clear-sky tolerance sweep (--sensor-classes): the upward envelope at the
   longest horizon for each sensor class, i.e. how much a looser calibration tolerance
   lets an inflating attacker hide. Every bias percentage is reported with bias-days,
   the integral of |bias| dt before the alarm.
4. Optional coordinated edit (--coordinated): the same envelope and greedy attacker applied
   to `target`, every `nb_*` and (variant `all`) every `ctx_*` at once. The context model's
   predictors then move with its target and the physical checks compare the lie with itself;
   Sentinel-2 columns are left honest because they are not the site's sensor feed. The
   difference from the sensor-only envelope is the cost of trusting context that is not
   independently witnessed.

5. Optional detection floor (--floor): per site and shape, the smallest lie that is
   caught within a horizon, i.e. the boundary below which a lie stays hidden. Shapes:
   a step, a ramp that reaches full size over `duration` days and then holds, and a
   pulse that lasts `duration` days and then ends. Found by bisection on log size.

Each site uses the first start date whose clean run has no alarm in the window, so
natural false alarms are never counted as "detecting" the attacker.

python -m src.eval.red_team [--quick] [--down] [--floor]
                             [--sensor-classes GRIDDED CIMC_A CIMC_B] [--coordinated]
Writes results/red_team/{envelope.csv, greedy.csv, tolerance_sensitivity.csv,
coordinated_envelope.csv, coordinated_greedy.csv, floor.csv, floor.md, envelope.png,
greedy_paths.png, summary.md}.
"""
from __future__ import annotations

import argparse
import copy
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.common import PATHS, get_logger, load_config
from src.detect.consistency import SENSOR_CLASSES
from src.eval.metrics import bias_days
from src.pipeline import ALARM_ACTIONS, run_pipeline

log = get_logger(__name__)

HORIZONS: tuple[int, ...] = (30, 90, 180)
MAX_SIZE = 0.5
MAX_SIZE_COORD = 1.0   # the coordinated edit is measured to the cap before calling it unbounded
BISECT_STEPS = 8
BLOCK_DAYS = 7
GREEDY_STEPS = 7
FLOOR_STEPS = 10        # bisection steps on log(size) for the detection floor
FLOOR_MIN = 0.001       # smallest lie the floor search tests (0.1%)
FLOOR_MAX = MAX_SIZE    # a lie this large that still hides is reported as not detectable
# shapes a floor search can build from a multiplier, with the durations to report
FLOOR_SHAPES: dict[str, tuple[int, ...]] = {"step": (0,), "ramp": (7, 30, 60),
                                            "pulse": (3, 7, 30)}
START_CANDIDATES: tuple[str, ...] = ("03-01", "04-01", "05-01", "02-01")
# column groups an attacker can rewrite together with the target, and how to find them
EDIT_PREFIXES: dict[str, str] = {"nb": "nb_", "ctx": "ctx_"}
COORDINATION: dict[str, tuple[str, ...]] = {
    "nb": ("target", "nb"),
    "all": ("target", "nb", "ctx"),
}


class Oracle:
    """VERITAS on one site with a multiplier applied from `start` on (white-box access)."""

    def __init__(self, frame: pd.DataFrame, model: Any, cfg: Mapping[str, Any], start: Any,
                 horizon: int, warmup: int = 365) -> None:
        self.model, self.cfg = model, cfg
        self.start = pd.Timestamp(start)
        begin = max(frame.index[0], self.start - pd.Timedelta(days=warmup))
        end = self.start + pd.Timedelta(days=int(horizon) - 1)
        if end > frame.index[-1]:
            raise ValueError("the horizon runs past the end of the data")
        self.df = frame.loc[begin:end].copy()
        self.clean = self.df["target"].to_numpy(dtype=float)
        self.pos = int(self.df.index.get_loc(self.start))
        self.horizon = int(horizon)
        self.runs = 0

    def edited_columns(self, edit: Sequence[str]) -> list[str]:
        """Frame columns an edit touches: a column name, or 'nb'/'ctx' for every such column."""
        out: list[str] = []
        for name in edit:
            prefix = EDIT_PREFIXES.get(name)
            if prefix is None:
                out.append(name)
            else:
                out.extend(c for c in self.df.columns if c.startswith(prefix))
        return [c for c in out if c in self.df.columns]

    def first_alarm(self, mult: Any, edit: Sequence[str] = ("target",)) -> int | None:
        """Days from the start to the first verify/quarantine, or None if none in the window.

        mult: scalar or array (one value per day from the start), applied from the start on
        to every column `edit` names. The default scales the target alone (an attacker who
        owns only the site's sensor); ("target", "nb", "ctx") is the coordinated edit, where
        the neighbours and the other variables rise with it.
        """
        m = np.asarray(mult, dtype=float)
        df = self.df.copy()
        for col in self.edited_columns(edit):
            v = df[col].to_numpy(dtype=float).copy()
            v[self.pos:] = v[self.pos:] * m
            df[col] = v
        res = run_pipeline(df, self.model, self.cfg)
        self.runs += 1
        hits = np.flatnonzero(res["action"].isin(ALARM_ACTIONS).to_numpy()[self.pos:])
        return int(hits[0]) if hits.size else None


def clean_oracle(frame: pd.DataFrame, model: Any, cfg: Mapping[str, Any], horizon: int,
                 candidates: Sequence[str] = START_CANDIDATES) -> Oracle | None:
    """First start in the test year whose clean run has no alarm in the window."""
    ty = int(cfg["test_year"])
    for mmdd in candidates:
        try:
            oracle = Oracle(frame, model, cfg, f"{ty}-{mmdd}", horizon)
        except ValueError:
            continue
        if oracle.first_alarm(1.0) is None:
            return oracle
    return None


def config_for_sensor_class(cfg: Mapping[str, Any], sensor_class: str) -> dict[str, Any]:
    """Copy of `cfg` with consistency.sensor_class set (its tolerance floor follows)."""
    out = copy.deepcopy(dict(cfg))
    out.setdefault("consistency", {})["sensor_class"] = str(sensor_class).upper()
    return out


def max_undetected(oracle: Oracle, horizon: int, sign: int = 1, cache: dict | None = None,
                   steps: int = BISECT_STEPS, max_size: float = MAX_SIZE,
                   edit: Sequence[str] = ("target",)) -> float:
    """Largest constant bias (fraction) with no alarm in the first `horizon` days."""
    cache = cache if cache is not None else {}

    def hidden(size: float) -> bool:
        key = round(size, 6)
        if key not in cache:
            cache[key] = oracle.first_alarm(1.0 + sign * size, edit)
        fa = cache[key]
        return fa is None or fa >= horizon

    lo, hi = 0.0, float(max_size)
    if hidden(hi):
        return hi
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        if hidden(mid):
            lo = mid
        else:
            hi = mid
    return lo


def greedy_attack(oracle: Oracle, horizon: int | None = None, sign: int = 1, block: int = BLOCK_DAYS,
                  steps: int = GREEDY_STEPS, max_size: float = MAX_SIZE,
                  edit: Sequence[str] = ("target",)) -> tuple[np.ndarray, int | None]:
    """Week-by-week largest hidden bias. Returns (bias per day, day caught or None)."""
    n = int(horizon or oracle.horizon)
    mult = np.ones(len(oracle.clean) - oracle.pos)
    caught = None
    for b0 in range(0, n, block):
        b1 = min(n, b0 + block)

        def hidden(size: float) -> bool:
            m = mult.copy()
            m[b0:b1] = 1.0 + sign * size
            fa = oracle.first_alarm(m, edit)
            return fa is None or fa >= b1

        if not hidden(0.0):          # earlier weeks already give the attacker away
            caught = b0
            break
        lo, hi = 0.0, float(max_size)
        for _ in range(steps):
            mid = (lo + hi) / 2.0
            if hidden(mid):
                lo = mid
            else:
                hi = mid
        mult[b0:b1] = 1.0 + sign * lo
    return (mult[:n] - 1.0), caught


def shape_mult(size: float, sign: int = 1, shape: str = "step", duration: int = 0,
               n: int = 1) -> np.ndarray:
    """Multiplier per day from the start on: a step, a `duration`-day ramp, or a pulse."""
    if shape not in FLOOR_SHAPES:
        raise ValueError(f"unknown shape: {shape} (one of {', '.join(FLOOR_SHAPES)})")
    s, k, days = float(size), int(duration), int(n)
    if shape == "step":
        return np.full(days, 1.0 + sign * s)
    out = np.ones(days, dtype=float)
    if k <= 0 or days == 0:
        return out
    if shape == "ramp":
        up = min(k, days)
        out[:up] = 1.0 + sign * np.linspace(s / up, s, up)
        out[up:] = 1.0 + sign * s
        return out
    out[:min(k, days)] = 1.0 + sign * s   # pulse: the lie ends after its duration
    return out


def min_detectable(oracle: Any, horizon: int, shape: str = "step", duration: int = 0,
                   sign: int = 1, steps: int = FLOOR_STEPS, min_size: float = FLOOR_MIN,
                   max_size: float = FLOOR_MAX,
                   edit: Sequence[str] = ("target",)) -> tuple[float | None, bool]:
    """Smallest lie of `shape` caught within `horizon` days: (size, hidden_at_cap).

    (None, True) means even `max_size` stayed hidden for the whole window, so the floor
    is above every size tested; it does not mean the lie is undetectable.
    """
    days = int(getattr(oracle, "horizon", horizon))

    def hidden(size: float) -> bool:
        fa = oracle.first_alarm(shape_mult(size, sign, shape, duration, days), edit)
        return fa is None or fa >= int(horizon)

    if hidden(max_size):
        return None, True
    if not hidden(min_size):
        return float(min_size), False
    lo, hi = float(min_size), float(max_size)
    for _ in range(int(steps)):
        mid = float(np.sqrt(lo * hi))
        if hidden(mid):
            lo = mid   # still hidden, so the smallest caught lie is larger
        else:
            hi = mid
    return float(hi), False


# ------------------------------------------------------------------ reporting

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_envelope(env: pd.DataFrame, path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (site, sign), d in env.groupby(["site", "direction"]):
        style = "-" if sign == "up" else "--"
        ax.plot(d["horizon_days"], d["max_hidden_bias"] * 100, style, marker="o", label=f"{site} ({sign})")
    ax.set_xlabel("days the attacker must stay hidden")
    ax.set_ylabel("largest hidden constant bias (%)")
    ax.set_title("Safe-attack envelope (white-box attacker)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_greedy(paths: Mapping[str, np.ndarray], path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for site, bias in paths.items():
        ax.plot(np.arange(len(bias)), bias * 100, lw=1.3, label=site)
    ax.set_xlabel("days since the attack started")
    ax.set_ylabel("bias chosen by the attacker (%)")
    ax.set_title("Greedy white-box attacker: largest bias that stays hidden")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _cell(value: Any, column: str) -> str:
    if isinstance(value, float):
        if column.endswith(("bias", "_mean", "_max", "_final")) and abs(value) <= 1:
            return f"{value:.1%}"
        if column == "bias_days":
            return f"{value:.2f}"
    return str(value)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v, c) for v, c in zip(row, cols)) + " |")
    return "\n".join(lines)


def floor_section(floor: pd.DataFrame, longest: int) -> list[str]:
    """Markdown for the detection floor at the longest horizon."""
    d = floor[floor["horizon_days"] == longest].copy()
    d["lie"] = [f"{s} {int(t)}d" if int(t) > 0 else str(s)
                for s, t in zip(d["shape"], d["duration_days"])]
    order = list(dict.fromkeys(d["lie"]))
    capped = f">{FLOOR_MAX:.0%}"
    lines = ["## Detection floor: the smallest lie that cannot hide", "",
             "The attacker raises the site feed from the start on. Each cell is the smallest",
             f"lie caught within {longest} days (bisection on log size, {FLOOR_MIN:.1%} to "
             f"{FLOOR_MAX:.0%}). A held pulse ends after its duration, so the alarm is the",
             "detector seeing the pulse itself, not its aftermath.", "",
             "| site | " + " | ".join(order) + " |",
             "|---|" + "---|" * len(order)]
    for site in dict.fromkeys(d["site"]):
        row = d[d["site"] == site].set_index("lie")
        cells = []
        for lie in order:
            if lie not in row.index:
                cells.append("-")
                continue
            if bool(row.loc[lie, "hidden_at_cap"]):
                cells.append(capped)
            else:
                cells.append(f"{float(row.loc[lie, 'min_detectable_bias']):.1%}")
        lines.append(f"| {site} | " + " | ".join(cells) + " |")
    if bool(d["hidden_at_cap"].any()):
        lines += ["", f"`{capped}` means the lie was still hidden at {FLOOR_MAX:.0%}, the largest "
                      "size tested: the floor is above that, not that the lie is invisible."]
    lines += ["", "Shapes the floor does not cover because the witness is not independent:",
              "a downward lie and a coordinated edit (target with its neighbours and other",
              "variables). Their measured coverage is in `envelope.csv` (`direction` down)",
              "and `coordinated_envelope.csv`.", ""]
    return lines


def coordinated_section(cenv: pd.DataFrame, cgreedy: pd.DataFrame, env: pd.DataFrame,
                        greedy: pd.DataFrame, longest: int,
                        horizons: Sequence[int]) -> list[str]:
    """Markdown for the coordinated edit, beside the sensor-only baseline."""
    med = cenv.pivot_table(index="variant", columns="horizon_days", values="max_hidden_bias")
    cols = [h for h in horizons if h in med.columns]
    base = env[env["direction"] == "up"].groupby("horizon_days")["max_hidden_bias"].median()
    lines = ["## Coordinated edit: the lie moves the context with it", "",
             "The same attacker scales `target`, every `nb_*` and (variant `all`) every `ctx_*`",
             "by one factor, so the context model's predictors move with its target and the",
             "physical checks compare the lie with itself. Sentinel-2 stays honest: it is not",
             "the site's sensor feed.", "",
             "Largest constant upward bias that stays hidden:", "",
             "| edit | " + " | ".join(f"{h} days" for h in cols) + " |",
             "|---|" + "---|" * len(cols),
             "| sensor only | " + " | ".join(f"{float(base.get(h, np.nan)):.1%}" for h in cols) + " |"]
    for variant in med.index:
        lines.append(f"| {variant} | " + " | ".join(
            f"{float(med.loc[variant, h]):.1%}" for h in cols) + " |")
    if (cenv["max_hidden_bias"] >= MAX_SIZE_COORD - 1e-9).any():
        lines += ["", f"A value at the {MAX_SIZE_COORD:.0%} bisection cap means the attacker was "
                      "still hidden at every size tested, not that the envelope stops there."]
    if not cgreedy.empty:
        gm = cgreedy.groupby("variant")["bias_mean"].median()
        hm = float(greedy[greedy["direction"] == "up"]["bias_mean"].median())
        lines += ["", f"Greedy weekly attacker, median of the mean hidden bias over {longest} days: "
                      f"sensor only {hm:.1%}; " + "; ".join(f"{k} {v:.1%}" for k, v in gm.items()) + ".", ""]
    return lines


# ------------------------------------------------------------------ main

def main(argv: Sequence[str] | None = None) -> int:
    from src.data.align import list_locations, load
    from src.detect.context_model import ContextModel

    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--locations", nargs="*", help="default: the test locations")
    ap.add_argument("--down", action="store_true", help="also run the greedy attacker downward")
    ap.add_argument("--quick", action="store_true", help="two sites, horizons 30 and 90")
    ap.add_argument("--sensor-classes", nargs="*", choices=list(SENSOR_CLASSES), metavar="CLASS",
                    help="also sweep the clear-sky tolerance floor (e.g. GRIDDED CIMC_A CIMC_B)")
    ap.add_argument("--coordinated", action="store_true",
                    help="also measure a coordinated edit (target + neighbours [+ other variables])")
    ap.add_argument("--floor", action="store_true",
                    help="also measure the detection floor (smallest lie caught per shape)")
    a = ap.parse_args(argv)

    model = ContextModel.load()
    sites = a.locations or list_locations("test", cfg)
    horizons = (30, 90) if a.quick else HORIZONS
    if a.quick:
        sites = sites[:2]
    longest = max(horizons)
    t0 = time.perf_counter()

    env_rows, greedy_rows, sense_rows, paths = [], [], [], {}
    cenv_rows, cgreedy_rows, floor_rows = [], [], []
    for site in sites:
        frame = load(site, cfg)
        oracle = clean_oracle(frame, model, cfg, longest)
        if oracle is None:
            print(f"{site}: every candidate start has a natural false alarm in the window; skipped")
            continue
        for sign, name in ((1, "up"), (-1, "down")):
            cache: dict = {}
            for h in horizons:
                size = max_undetected(oracle, h, sign, cache)
                env_rows.append({"site": site, "start": oracle.start.date(), "direction": name,
                                 "horizon_days": h, "max_hidden_bias": size,
                                 "bias_days": float(size * h)})
        for sign, name in ((1, "up"), (-1, "down")) if a.down else ((1, "up"),):
            bias, caught = greedy_attack(oracle, longest, sign)
            key = site if name == "up" else f"{site} (down)"
            paths[key] = bias
            greedy_rows.append({"site": site, "direction": name, "days": longest,
                                "bias_mean": float(np.mean(np.abs(bias))),
                                "bias_max": float(np.max(np.abs(bias))),
                                "bias_final": float(abs(bias[-1])),
                                "bias_days": bias_days(bias, caught),
                                "caught_day": "never" if caught is None else caught})
        for variant, edit in (list(COORDINATION.items()) if a.coordinated else []):
            for h in horizons:
                size = max_undetected(oracle, h, 1, {}, edit=edit, max_size=MAX_SIZE_COORD)
                cenv_rows.append({"site": site, "start": oracle.start.date(), "variant": variant,
                                  "horizon_days": h, "max_hidden_bias": size,
                                  "bias_days": float(size * h)})
            bias, caught = greedy_attack(oracle, longest, 1, edit=edit, max_size=MAX_SIZE_COORD)
            cgreedy_rows.append({"site": site, "variant": variant, "days": longest,
                                 "bias_mean": float(np.mean(np.abs(bias))),
                                 "bias_max": float(np.max(np.abs(bias))),
                                 "bias_final": float(abs(bias[-1])),
                                 "bias_days": bias_days(bias, caught),
                                 "caught_day": "never" if caught is None else caught})
        if a.sensor_classes:
            for cls in a.sensor_classes:
                o = clean_oracle(frame, model, config_for_sensor_class(cfg, cls), longest)
                if o is None:
                    print(f"{site} [{cls}]: every candidate start has a natural false alarm; skipped")
                    continue
                size = max_undetected(o, longest, 1, {})
                sense_rows.append({"site": site, "sensor_class": cls,
                                   "clearsky_tol": SENSOR_CLASSES[cls], "horizon_days": longest,
                                   "max_hidden_bias": size, "bias_days": float(size * longest)})
        if a.floor:
            for shape, durations in FLOOR_SHAPES.items():
                for dur in durations:
                    for h in horizons:
                        size, hidden = min_detectable(oracle, h, shape, dur)
                        floor_rows.append({
                            "site": site, "shape": shape, "duration_days": int(dur),
                            "horizon_days": int(h),
                            "min_detectable_bias": float("nan") if size is None else float(size),
                            "hidden_at_cap": bool(hidden),
                            "bias_days": float("nan") if size is None else float(size * h)})
        print(f"{site}: done ({oracle.runs} detector runs, start {oracle.start.date()})")

    env = pd.DataFrame(env_rows)
    greedy = pd.DataFrame(greedy_rows)
    out = PATHS["results"] / "red_team"
    out.mkdir(parents=True, exist_ok=True)
    sense = pd.DataFrame(sense_rows)
    env.to_csv(out / "envelope.csv", index=False)
    greedy.to_csv(out / "greedy.csv", index=False)
    cenv, cgreedy = pd.DataFrame(cenv_rows), pd.DataFrame(cgreedy_rows)
    if not cenv.empty:
        cenv.to_csv(out / "coordinated_envelope.csv", index=False)
        cgreedy.to_csv(out / "coordinated_greedy.csv", index=False)
    if not sense.empty:
        sense.to_csv(out / "tolerance_sensitivity.csv", index=False)
    if not env.empty:
        plot_envelope(env, out / "envelope.png")
    if paths:
        plot_greedy(paths, out / "greedy_paths.png")
    floor = pd.DataFrame(floor_rows)
    if not floor.empty:
        floor.to_csv(out / "floor.csv", index=False)
        (out / "floor.md").write_text("\n".join(floor_section(floor, longest)), encoding="utf-8")

    pivot = env.pivot_table(index=["site", "direction"], columns="horizon_days", values="max_hidden_bias").reset_index()
    pivot.columns = [str(c) if isinstance(c, int) else c for c in pivot.columns]
    lines = ["# White-box red team", "",
             "The attacker can run VERITAS itself on every candidate attack (full knowledge).", "",
             "## Safe-attack envelope: largest constant bias that stays hidden (days)", "",
             md(pivot.rename(columns={str(h): f"{h}_days_bias" for h in horizons})), "",
             "## Greedy adaptive attacker (bias chosen week by week)", "", md(greedy), ""]
    up = env[(env["direction"] == "up") & (env["horizon_days"] == longest)]["max_hidden_bias"]
    if len(up):
        lines += [f"Median across sites: a constant upward lie must stay below {up.median():.1%} "
                  f"to remain hidden for {longest} days (range {up.min():.1%} - {up.max():.1%}).", ""]
    if not sense.empty:
        spivot = sense.pivot_table(index="site", columns="sensor_class", values="max_hidden_bias")
        spivot = spivot[[c for c in SENSOR_CLASSES if c in spivot.columns]]
        lines += [f"## Clear-sky tolerance sensitivity: largest upward bias hidden for {longest} days", "",
                  "Each column is a sensor class and the tolerance floor it imposes.", "",
                  "| site | " + " | ".join(f"{c} (tol {SENSOR_CLASSES[c]:.0%})" for c in spivot.columns) + " |",
                  "|---|" + "---|" * len(spivot.columns)]
        for site, row in spivot.iterrows():
            lines.append(f"| {site} | " + " | ".join(f"{v:.1%}" for v in row) + " |")
        med = sense.groupby("sensor_class")["max_hidden_bias"].median().reindex(spivot.columns)
        lines += ["", "Median across sites: " + ", ".join(
            f"{c} {v:.1%} ({float(v) * longest:.2f} bias-days over {longest} days)" for c, v in med.items()), ""]
    if not cenv.empty:
        lines += coordinated_section(cenv, cgreedy, env, greedy, longest, horizons)
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print()
    print(pivot.to_string(index=False, float_format=lambda v: f"{v:.1%}"))
    print()
    print(greedy.to_string(index=False, float_format=lambda v: f"{v:.1%}"))
    if not sense.empty:
        print()
        print(f"upward envelope by sensor class ({longest} days):")
        print(sense.pivot_table(index="site", columns="sensor_class",
                                values="max_hidden_bias").to_string(float_format=lambda v: f"{v:.1%}"))
    if not cenv.empty:
        print()
        print("coordinated edit, largest hidden upward bias:")
        for agg in ("median", "mean"):       # pivot_table defaults to the mean, so name each
            print(f"  {agg} across sites:")
            print(cenv.pivot_table(index="variant", columns="horizon_days",
                                   values="max_hidden_bias", aggfunc=agg)
                  .to_string(float_format=lambda v: f"{v:.1%}"))
    if not floor.empty:
        print()
        print(f"detection floor at {longest} days (smallest lie caught; "
              f">{FLOOR_MAX:.0%} = still hidden at the cap):")
        d = floor[floor["horizon_days"] == longest].copy()
        d["cell"] = [f">{FLOOR_MAX:.0%}" if bool(h) else f"{v:.1%}"
                     for v, h in zip(d["min_detectable_bias"], d["hidden_at_cap"])]
        pr = d.pivot_table(index="site", columns=["shape", "duration_days"],
                           values="cell", aggfunc="first")
        print(pr.to_string())
    print(f"\ndone in {time.perf_counter() - t0:.0f} s; wrote results/red_team/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())