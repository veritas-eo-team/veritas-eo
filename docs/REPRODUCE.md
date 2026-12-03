# Reproducing the results

Every number in `README.md`, the pitch and `results/` comes from the commands below, run on one
machine (the MSI PC, conda env `eo-trust`) against the data and models committed here. This page
says which command produced which file, what can be re-checked on any machine, and what cannot.

## 1. One command

    python scripts/verify_submission.py            # about 5 s
    python scripts/verify_submission.py --tests    # also runs the offline test suite

It prints a PASS/FAIL line per check and exits 1 on any failure:

| Check | What it proves |
|---|---|
| `files` | the committed results, models, config and figures are all present |
| `provenance` | all 184 log records verify: sequence, `prev_hash`, `record_hash`, Ed25519 signature, and the published head `f5368050…` |
| `tuned` | `config/tuned.yaml` has every section, 18 train locations, and a clear-sky tolerance at or above the sensor-class floor |
| `tables` | `results/summary.md` rows equal `results/benchmark_table.csv` to the printed precision |
| `reference` | `results/benchmark_table.csv` equals `results/reference/benchmark_table.csv` |

Raw downloads are not in the repository, so the provenance check passes `--allow-missing`: a fresh
clone can still verify the chain and every signature, because a record's hash covers the file's
SHA-256, source, inputs and code version, not the file itself.

## 2. Which command produced which number

| Committed artifact | Command | Machine, date |
|---|---|---|
| `results/summary.md`, `benchmark_table.csv`, `per_scenario.csv`, the four figures, cost and `system_info.json` | `python -m src.eval.run_benchmark --sweep` | MSI, 30 Nov 2026 |
| `config/tuned.yaml` | `python -m src.eval.tune` | MSI, 30 Nov 2026 |
| `results/red_team/envelope.csv`, `greedy.csv`, `tolerance_sensitivity.csv`, `summary.md` §1–3 | `python -m src.eval.red_team --down --sensor-classes GRIDDED CIMC_A CIMC_B` | MSI, 30 Nov 2026 |
| `results/red_team/coordinated_envelope.csv`, `coordinated_greedy.csv`, `summary.md` §4 | the same command plus `--coordinated` | MSI, 1 Dec 2026 |
| `results/red_team/floor.csv`, `floor.md` (detection floor) | the same command plus `--floor` | MSI, 3 Dec 2026 (278 s) |
| `results/replay_noise/` | `python scripts/measure_replay_noise.py` | MSI, 1 Dec 2026 |
| `results/baselines/` | `python -m src.eval.run_baselines --budget 1.0` | MSI, 30 Nov 2026 |
| `results/leave_one_region_out/` | `python scripts/leave_one_region_out.py` | MSI, 30 Nov 2026 |
| `data/provenance/log.jsonl` | appended by each download and derivation, never edited | MSI |

The benchmark is deterministic: every random choice takes a seed, the split is by location and by
year, and the pipeline is causal. A rerun on the same data and `tuned.yaml` reproduces
`results/benchmark_table.csv` exactly. Only wall-clock columns (`ms_per_day`, `peak_mb`, and the
cost line in `summary.md`) vary between runs; the check skips them.

The red-team batch is deterministic too: rerun on 3 Dec 2026 it rewrote every committed
red-team table, `summary.md` and both plots, and `git` reported no change to any of them, only
the two new floor files. So the envelope, greedy, tolerance and coordinated numbers reproduce
from the same commit, not just archive it.

Negative results are documented rather than quietly dropped: `docs/experiments/mirror_check.md`
(downward bias), `results/replay_noise/` (noisy short replays) and `docs/experiments/red_team.md`
§4 (coordinated edit).

## 3. Provenance trust anchor

    python -m src.trust.verify --allow-missing --trust 21ded33c4cec6bf2 \
        --expected-head f5368050c207f622701fdeffd32e683589580b87995c95f1dbb71a8c482bc4e0

`--trust` pins the Ed25519 key of the reference run, and `--expected-head` fails if any record was
removed from the end. Only one machine may append to the log: another machine signs with its own
key, which changes the head. That is why no tuning, benchmarking or data derivation runs on a
second machine.

## 4. Refreshing the reproducibility reference (MSI only)

`results/reference/benchmark_table.csv` is the output of a benchmark run kept as a control, so a
later rerun can be compared against it with `python scripts/check_results.py`. It must be
regenerated from a fresh rerun, never copied from the current table, or it stops being evidence.
On the MSI PC, after `git pull`:

    cp results/benchmark_table.csv /tmp/committed_bench.csv
    python -m src.eval.run_benchmark --sweep
    python scripts/check_results.py --new results/benchmark_table.csv --ref /tmp/committed_bench.csv
    cp results/benchmark_table.csv /tmp/fresh_bench.csv
    git checkout -- results/
    cp /tmp/fresh_bench.csv results/reference/benchmark_table.csv
    git add results/reference/benchmark_table.csv

The `check_results.py` line must print `[OK] Benchmark matches the reference` before the reference
is committed: that is the determinism claim being tested, not assumed. `git checkout -- results/`
puts back the committed figures and `summary.md`, whose cost line is timing-dependent.

Run on 2 Dec 2026 (`c40d570`): the fresh rerun came out byte-identical to the committed table —
all 9 rows and 17 columns — and that output, not the committed file, is now the control. A later
`python scripts/verify_submission.py` prints 5/5, so `reference` now tests determinism instead of
carrying a stale control.

Refreshed again the same day (`0b5b8ed`) for the censoring family and the shape-window fix: the
table is now 11 rows and 17 columns (a `censor` row in each group; the sweeps are unchanged in
shape). The order above is what keeps the check from being tautological — `check_results.py` has
to print `[OK]` against the pre-batch table before the fresh output is promoted to `reference`.
Two things moved, both explained by the code change before the batch: the cost line (the shape fit
now runs to the scored day) went 0.210 → 0.306 ms per location-day, 4.8 → 4.7 MB peak, and the
attribution rows rose at the 30-day tolerance (step 0.881 → 0.958 and drift 0.114 → 0.425 on the
unseen year). Catch rates, delays and false alarms held.

## 5. What cannot be reproduced from the repository alone

- **Raw downloads** (`data/raw/`) are not committed. `python -m src.data.power --all` and
  `python -m src.data.sentinel2 --all` rebuild them, but on a different machine they append new
  records signed with a new key, so the published head then belongs to the reference run, not the
  clone. Verify the committed log with `--allow-missing` instead of rebuilding it.
- **Timing** depends on the host; the decision values do not. The reported cost (0.306 ms per
  location-day, 4.7 MB peak) is from the machine described in `results/system_info.json`. The
  calibration change-point screen is memoised on a digest of the reference gaps, so a repeat run
  on the same histories skips the refit; this changes cost only, never a decision.
- **Sentinel-2** needs free CDSE credentials. Without them the cloud check is inactive and
  everything else runs; the committed results were produced with it active.

## 6. Environment of the reference run

Windows 10 (build 10.0.22621), Intel x86-64, 8 physical / 12 logical cores, 31.7 GB RAM,
Python 3.11.18, NumPy 2.4.6, pandas 3.1.0, no GPU. Full record: `results/system_info.json`.
