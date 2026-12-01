"""Replay detection against copy length and sensor noise (measurement harness).

python scripts/measure_replay_noise.py [--locations ID ...] [--durations 3 5 7]
                                      [--noise 0 0.005 0.01] [--seeds 3]
                                      [--source recent|lastyear|random] [--synthetic]

For every combination this injects a replay of `duration` days whose copied values
carry multiplicative noise, at a start drawn from the attack window by the seed (the
benchmark draws it the same way, so a cell samples several start dates and not one),
runs the full pipeline on the causal window that start defines (365 warm-up days
before it), and records whether an alarm lands inside the attack window or within a
short settle period after it. Clean frames go through the same window so the
false-alarm side is measured, not assumed.

Writes results/replay_noise/per_run.csv and results/replay_noise/summary.md.
Needs the real data and trained model unless --synthetic is given.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.attacks.inject import inject  # noqa: E402
from src.common import PATHS, load_config  # noqa: E402
from src.detect.context_model import ContextModel  # noqa: E402
from src.pipeline import ALARM_ACTIONS, run_pipeline  # noqa: E402

SETTLE_DAYS = 7


def _episodes(mask: np.ndarray) -> int:
    """Rising edges of a boolean alarm mask."""
    if not len(mask):
        return 0
    prev = np.concatenate([[False], mask[:-1]])
    return int(np.sum(mask & ~prev))


def _window(df: pd.DataFrame, start: pd.Timestamp, warmup: int, year: int) -> pd.DataFrame:
    """The frame the benchmark would hand the pipeline for this attack start."""
    begin = max(df.index[0], start - pd.Timedelta(days=warmup))
    return df.loc[begin: f"{year}-12-31"].copy()


def _run(clean: pd.DataFrame, model: ContextModel, cfg: dict, window: tuple[str, str],
         duration: int, noise: float, seed: int, source: str, warmup: int,
         year: int) -> dict:
    attacked, labels = inject(clean["target"], "replay", window_start=window[0],
                              window_end=window[1], duration=duration, noise=noise,
                              seed=seed, source=source)
    start = pd.Timestamp(labels["start"])
    frame = _window(clean, start, warmup, year)
    frame["target"] = attacked.loc[frame.index]
    result = run_pipeline(frame, model, cfg)
    alarm = result["action"].isin(ALARM_ACTIONS).to_numpy()
    index = result.index
    end = pd.Timestamp(labels["end"]) + pd.Timedelta(days=SETTLE_DAYS)
    inside = (index >= start) & (index <= end)
    before = index < start
    hits = np.flatnonzero(alarm & inside)
    delay = int((index[hits[0]] - start).days) if hits.size else None
    return {"caught": bool(hits.size), "delay_days": delay,
            "false_alarms_before": _episodes(alarm[before]),
            "match": result.loc[index[hits[0]], "attack_type"] if hits.size else "none"}


def _clean_run(clean: pd.DataFrame, model: ContextModel, cfg: dict, start: pd.Timestamp,
               warmup: int, year: int) -> int:
    """Alarm episodes on the same window with no attack."""
    frame = _window(clean, start, warmup, year)
    result = run_pipeline(frame, model, cfg)
    return _episodes(result["action"].isin(ALARM_ACTIONS).to_numpy())


def _synthetic_inputs(cfg: dict) -> tuple[list[str], dict[str, pd.DataFrame], ContextModel]:
    from src.synthetic import make_synthetic_frame
    frames = {f"train{i}": make_synthetic_frame(location=f"train{i}", seed=i) for i in range(3)}
    model = ContextModel(cfg=cfg).fit(list(frames.values()))
    test = {"synth_test": make_synthetic_frame(location="demo", seed=7, split="test")}
    return list(test), test, model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locations", nargs="*", help="default: the test locations")
    ap.add_argument("--durations", nargs="*", type=int, default=[3, 5, 7])
    ap.add_argument("--noise", nargs="*", type=float, default=[0.0, 0.005, 0.01])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--source", default="recent", choices=["recent", "lastyear", "random"])
    ap.add_argument("--synthetic", action="store_true", help="synthetic data and model (smoke test)")
    args = ap.parse_args(argv)

    cfg = load_config()
    year = int(cfg["test_year"])
    warmup = int((cfg.get("eval") or {}).get("warmup_days") or 365)
    window = (cfg.get("eval") or {}).get("attack_window") or ["02-01", "09-30"]

    if args.synthetic:
        names, frames, model = _synthetic_inputs(cfg)
    else:
        from src.data.align import list_locations, load
        names = args.locations or list_locations("test", cfg)
        frames = {name: load(name, cfg) for name in names}
        model = ContextModel.load()

    wstart, wend = f"{year}-{window[0]}", f"{year}-{window[1]}"
    rows: list[dict] = []
    for name in names:
        clean = frames[name]
        start = pd.Timestamp(wstart)
        rows.append({"location": name, "duration": 0, "noise": 0.0, "seed": 0,
                     "caught": None, "delay_days": None, "attack_type": "clean",
                     "false_alarms_before": _clean_run(clean, model, cfg, start, warmup, year)})
        for duration in args.durations:
            for noise in args.noise:
                for seed in range(args.seeds):
                    out = _run(clean, model, cfg, (wstart, wend), duration, noise, seed,
                               args.source, warmup, year)
                    rows.append({"location": name, "duration": duration, "noise": noise,
                                 "seed": seed, **out})

    df = pd.DataFrame(rows)
    # synthetic runs are a smoke test only: keep them out of results/
    out_dir = (Path(tempfile.mkdtemp(prefix="replay_noise_")) if args.synthetic
               else PATHS["results"] / "replay_noise")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_run.csv", index=False)

    attacked = df[df["duration"] > 0]
    table = (attacked.groupby(["duration", "noise"])
             .agg(runs=("caught", "size"), caught=("caught", "mean"),
                  median_delay=("delay_days", "median"))
             .reset_index())
    false_alarms = int(df.loc[df["duration"] == 0, "false_alarms_before"].sum())
    n_clean = int((df["duration"] == 0).sum())

    lines = ["# Replay detection against copy length and sensor noise", "",
             f"Source `{args.source}`, {args.seeds} seeds per cell, "
             f"{len(names)} locations, settle {SETTLE_DAYS} days.", "",
             "| copy length | noise | runs | caught | median delay (days) |",
             "|---|---|---|---|---|"]
    for _, r in table.iterrows():
        delay = "-" if pd.isna(r["median_delay"]) else f"{r['median_delay']:.1f}"
        lines.append(f"| {int(r['duration'])} d | {r['noise']:.1%} | {int(r['runs'])} | "
                     f"{r['caught']:.0%} | {delay} |")
    lines += ["", f"Clean runs: {false_alarms} alarm episode(s) over {n_clean} window(s).", ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out_dir} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
