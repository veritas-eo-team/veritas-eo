"""One command that checks the committed submission from the repository alone.

python scripts/verify_submission.py [--tests]

Checks, in order, and prints a PASS/FAIL line for each:

  files       the committed results, models, config and figures are present
  provenance  the signed log verifies (chain, signatures, files, published head)
  tuned       config/tuned.yaml is complete and the tolerance floor is respected
  tables      results/summary.md agrees with results/benchmark_table.csv
  reference   results/benchmark_table.csv matches results/reference/

Raw downloads are not in the repository, so the provenance check allows absent
files; every record is still hash-chained and signed. Exit code 1 if any check fails.
Each number and the command that produced it is in docs/REPRODUCE.md.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.trust.verify import verify_log  # noqa: E402

# Published trust anchor (README, docs/USER_GUIDE.md): the reference run's key and head.
TRUSTED_KEY = "21ded33c4cec6bf2"
EXPECTED_HEAD = "f5368050c207f622701fdeffd32e683589580b87995c95f1dbb71a8c482bc4e0"
EXPECTED_RECORDS = 184

REQUIRED_FILES = (
    "README.md",
    "docs/REPRODUCE.md",
    "docs/DEMO.md",
    "config/settings.yaml",
    "config/tuned.yaml",
    "models/context_model.joblib",
    "models/fusion.joblib",
    "results/summary.md",
    "results/benchmark_table.csv",
    "results/per_scenario.csv",
    "results/system_info.json",
    "results/catch_vs_size.png",
    "results/delay_vs_drift_duration.png",
    "results/false_alarms_vs_threshold.png",
    "results/reliability.png",
    "results/red_team/summary.md",
    "results/red_team/envelope.csv",
    "results/red_team/greedy.csv",
    "results/red_team/tolerance_sensitivity.csv",
    "results/red_team/coordinated_envelope.csv",
    "results/red_team/coordinated_greedy.csv",
    "results/red_team/floor.csv",
    "results/red_team/floor.md",
    "results/replay_noise/summary.md",
    "results/baselines/comparison.csv",
    "results/leave_one_region_out/summary.md",
    "web/package.json",
)

# Columns whose value depends on wall-clock timing rather than the pipeline's decisions.
TIMING_COLUMNS = ("ms", "time", "sec", "runtime", "mb", "memory", "peak")


def _num(text: str) -> float:
    text = str(text).strip()
    return float("nan") if text in {"", "-", "nan", "None"} else float(text)


def md_tables(text: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Markdown pipe tables as (section heading, header, rows)."""
    blocks: list[tuple[str, list[str], list[list[str]]]] = []
    section, header, rows = "", None, []
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        if not line.lstrip().startswith("|"):
            if header is not None:
                blocks.append((section, header, rows))
                header, rows = None, []
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif all(set(c) <= set("-: ") for c in cells):
            continue  # the |---|---| separator
        else:
            rows.append(cells)
    if header is not None:
        blocks.append((section, header, rows))
    return blocks


def compare_tables(new: pd.DataFrame, ref: pd.DataFrame, atol: float = 1e-6) -> list[str]:
    """Differences between two result tables, ignoring timing columns. Empty means equal."""
    issues: list[str] = []
    missing = [c for c in ref.columns if c not in new.columns]
    extra = [c for c in new.columns if c not in ref.columns]
    if missing or extra:
        issues.append(f"columns differ (missing from new: {missing or 'none'}; "
                      f"additional: {extra or 'none'})")
        return issues
    if len(new) != len(ref):
        return [f"row count differs: {len(new)} vs {len(ref)}"]
    keys = [c for c in ref.columns if not pd.api.types.is_numeric_dtype(ref[c])]
    if not keys:
        return ["no key columns to align the rows"]
    new = new.sort_values(keys).reset_index(drop=True)
    ref = ref.sort_values(keys).reset_index(drop=True)
    for col in ref.columns:
        if any(s in col.lower() for s in TIMING_COLUMNS):
            continue
        if pd.api.types.is_numeric_dtype(ref[col]):
            a = pd.to_numeric(new[col], errors="coerce").to_numpy(float)
            b = pd.to_numeric(ref[col], errors="coerce").to_numpy(float)
            same = np.isclose(a, b, atol=atol, rtol=0) | (np.isnan(a) & np.isnan(b))
        else:
            same = new[col].fillna("").astype(str).to_numpy() == ref[col].fillna("").astype(str).to_numpy()
        for i in np.flatnonzero(~same):
            row = " / ".join(str(ref.loc[i, k]) for k in keys)
            issues.append(f"{row}: {col} new={new.loc[i, col]} ref={ref.loc[i, col]}")
    return issues


def check_files() -> tuple[bool, str]:
    missing = [p for p in REQUIRED_FILES if not (ROOT / p).is_file()]
    if missing:
        return False, f"{len(missing)} missing: {', '.join(missing)}"
    return True, f"{len(REQUIRED_FILES)} artifacts present"


def check_provenance() -> tuple[bool, str]:
    result = verify_log(allow_missing=True, trusted_key_ids=[TRUSTED_KEY],
                        expected_head=EXPECTED_HEAD)
    if not result.ok:
        return False, f"record {result.first_bad_seq}: {result.reason}"
    if result.n_records != EXPECTED_RECORDS:
        return False, (f"{result.n_records} records, the reference run has {EXPECTED_RECORDS} "
                       "(a newer record changes the published head)")
    readme = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")
    if EXPECTED_HEAD not in readme:
        return False, "the published head is not quoted in README.md"
    return True, f"{result.n_records} records, chain and signatures intact, head {EXPECTED_HEAD[:8]}"


def check_tuned() -> tuple[bool, str]:
    tuned = yaml.safe_load((ROOT / "config/tuned.yaml").read_text(encoding="utf-8"))
    sections = ("step", "drift", "replay", "consistency", "fusion", "tuning")
    missing = [s for s in sections if s not in tuned]
    if missing:
        return False, f"missing sections: {missing}"
    floor = float(tuned["consistency"].get("clearsky_floor", 0.0))
    tol = float(tuned["consistency"]["clearsky_tol"])
    if tol < floor:
        return False, f"clearsky_tol {tol} is below the sensor-class floor {floor}"
    train = tuned["tuning"].get("train_locations") or []
    if len(train) != 18:
        return False, f"{len(train)} train locations, expected 18"
    if not 0.0 < float(tuned["fusion"]["shape_penalty"]) < 1.0:
        return False, "fusion.shape_penalty outside (0, 1)"
    return True, (f"{len(train)} train locations, tolerance {tol} >= floor {floor}, "
                  f"fa target {tuned['tuning']['fa_target_per_location_year']}")


def check_tables() -> tuple[bool, str]:
    table = pd.read_csv(ROOT / "results/benchmark_table.csv")
    summary = (ROOT / "results/summary.md").read_text(encoding="utf-8", errors="replace")
    checked = 0
    issues: list[str] = []
    for section_prefix in ("Standard scenario", "Unseen year"):
        block = next((b for b in md_tables(summary) if b[0].startswith(section_prefix)), None)
        if block is None:
            issues.append(f"no '{section_prefix}' table in results/summary.md")
            continue
        _, header, rows = block
        for cells in rows:
            row = dict(zip(header, cells))
            match = table[(table["group"] == row["group"]) & (table["attack"] == row["attack"])]
            if len(match) != 1:
                issues.append(f"{row['group']}/{row['attack']}: not one row in benchmark_table.csv")
                continue
            for col in header:
                if col not in table.columns or not pd.api.types.is_numeric_dtype(table[col]):
                    continue
                want, got = _num(row[col]), float(match.iloc[0][col])
                if np.isnan(want) and np.isnan(got):
                    continue
                if np.isnan(want) != np.isnan(got) or abs(round(want, 3) - got) > 5e-4:
                    issues.append(f"{row['group']}/{row['attack']}: {col} summary={row[col]} "
                                  f"table={got:.6g}")
            checked += 1
    if issues:
        return False, "; ".join(issues[:6]) + (" ..." if len(issues) > 6 else "")
    return True, f"{checked} table rows agree with results/benchmark_table.csv"


def check_reference() -> tuple[bool, str]:
    new = pd.read_csv(ROOT / "results/benchmark_table.csv")
    ref_path = ROOT / "results/reference/benchmark_table.csv"
    ref = pd.read_csv(ref_path)
    issues = compare_tables(new, ref)
    if issues and "columns differ" in issues[0]:
        return False, (issues[0] + "; regenerate the reference from a fresh benchmark run "
                       "(docs/REPRODUCE.md section 4)")
    if issues:
        return False, f"{len(issues)} difference(s): " + "; ".join(issues[:5])
    return True, f"matches results/reference/benchmark_table.csv ({len(ref)} rows)"


def check_tests() -> tuple[bool, str]:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)
    return proc.returncode == 0, "pytest -q" if proc.returncode == 0 else "pytest failed"


CHECKS = (
    ("files", check_files),
    ("provenance", check_provenance),
    ("tuned", check_tuned),
    ("tables", check_tables),
    ("reference", check_reference),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tests", action="store_true", help="also run the test suite")
    args = parser.parse_args(argv)

    checks = list(CHECKS) + ([("tests", check_tests)] if args.tests else [])
    print("VERITAS submission check\n")
    failed = 0
    for name, fn in checks:
        ok, detail = fn()
        failed += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<11}{detail}")
    print(f"\n{len(checks) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
