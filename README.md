# VERITAS: Weather Data Trust Monitor

**TSYP14 "Ground Truth Under Attack", Track 2: False-Data Injection.**

A lie in a solar-radiation series does not look like a lie. A 12% bias reads as a bright month. A slow drift reads as a dry season. A replayed week reads as normal weather. Each one passes range checks, and each one quietly bends the irrigation, drought and insurance decisions that depend on it.

VERITAS is built to catch that lie at the point where it enters the record.

Two independent layers guard every day of data.

**Layer 1. Cryptography: nothing changes unseen.** Every file and every sensor reading is signed with Ed25519 and chained into a tamper-evident log. Any change made after recording is visible.

**Layer 2. Context: the numbers must still make sense.** Each day is checked against what an attacker cannot control: neighbouring grid cells, other variables, clear-sky physics and Sentinel-2 cloud. A daily trust score turns this evidence into an action.

Layer 1 alone has a blind spot. A compromised sensor signs its false values with a valid key, and the signature check accepts them. Layer 2 closes that gap.

**The evidence.** The system was tested on 5 locations out of 23 that it never saw in training, in a year it never saw (2024). All four standard attacks were caught in all 100 runs: a 12% step, a drift to 15%, a 7-day replay and a 30-day deletion. False alarms stayed between 0.0 and 0.25 episodes per location-year, at a median of 0.306 ms per location-day on a laptop.

Team QUEEN · IEEE ISSATM SB

---

## Contents

1. [How it works](#how-it-works)
2. [Results](#results)
3. [Quick start](#quick-start)
4. [Demo and console](#demo-and-console)
5. [Step by step](#step-by-step)
6. [Provenance log](#provenance-log)
7. [Outputs](#outputs)
8. [Reproducibility](#reproducibility)
9. [Repository map](#repository-map)
10. [Known limitations](#known-limitations)
11. [Documentation](#documentation)

---

## How it works

```mermaid
flowchart LR
    A["NASA POWER<br/>site + 4 neighbour cells"] --> L["Signed hash-chained<br/>provenance log"]
    B["Sentinel-2 L2A<br/>cloud statistics"] --> L
    L --> C["Aligned daily frame"]
    C --> M["Context model, per site<br/>reference year, calibration<br/>expected value + uncertainty"]
    M --> G["Gap = log observed - log expected"]
    G --> D1["CUSUM<br/>steps"]
    G --> D2["EWMA + slope test<br/>drifts"]
    C --> D3["Window matching<br/>missing runs, stuck runs,<br/>exact replays, censored"]
    C --> D4["Physics checks<br/>clear-sky ceiling, satellite cloud"]
    D1 --> F["Fusion<br/>p = compromise probability<br/>attack type + start day"]
    D2 --> F
    D3 --> F
    D4 --> F
    F --> P["Trust score and action<br/>accept / deweight / verify / quarantine"]
```

The same chart as an image: [`docs/figures/architecture.svg`](docs/figures/architecture.svg), with a PNG beside it.

**1. Record.** Every downloaded and derived file gets a signed record (SHA-256 of the content, source, inputs, code version, link to the previous record). An emulated sensor and gateway apply the same idea per reading: signature, sequence number, timestamp window and nonce.

**2. Predict.** A ridge regression predicts each day's value from inputs the attacker does not touch: four neighbouring NASA POWER cells, clear-sky radiation, temperature, humidity, precipitation and season. It never sees the protected value.

**3. Compare.** The gap `log(observed) - log(expected)` turns a multiplicative attack into a constant shift: a 12% step adds 0.113 on every attacked day, at any site and season. A per-site calibration, frozen after the first year, removes the local bias.

**4. Detect.** Four causal detectors (day *t* only uses data up to *t*):

| Detector | Catches | Idea |
|---|---|---|
| CUSUM, two-sided | steps | accumulates evidence of a lasting shift; dates the change after an alarm |
| EWMA + rolling slope test | drifts | a slow level change, or a ramp before it gets large |
| Window matching and gaps | replays, stuck sensors, deleted data | an exact copy of an earlier 3-, 5- or 7-day window, a near copy of a 7-day window; repeated identical values; a run of missing target values longer than `replay.missing_run` |
| Physics checks | inflation, cloud conflicts | all-sky radiation above clear-sky; sunny readings on a day Sentinel-2 sees heavy cloud |

**5. Decide.** The detector scores are fused into a compromise probability *p* and a trust score 1 - *p*:

| Trust | Action |
|---|---|
| ≥ 0.8 | accept |
| 0.5 to 0.8 | deweight |
| 0.2 to 0.5 | verify (ask for independent confirmation) |
| < 0.2, or exact replay / stuck / deleted stretch | quarantine, with an alert |

All thresholds were tuned on 18 train locations only, using out-of-fold predictions.

---

## Results

Unseen test locations (5 sites × 20 seeds per attack), test year 2024. Full tables in [`results/summary.md`](results/summary.md).

| Attack | Caught | Median delay | False alarms / location-year | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Step +12% | 100% | 2 days | 0.00 | 0.91 | 0.98 |
| Drift to +15% over 60 days | 100% | 10 days | 0.00 | 0.90 | 0.96 |
| 7-day replay | 100% | 2 days | 0.24 | 0.69 | 0.91 |
| 30-day deletion (target set to NaN) | 100% | 9 days | 0.25 | 0.80 | 0.75 |
| Adaptive step (0.9 × detection limit = 2.7%) | 100% | 4.5 days | 0.00 | 0.79 | 0.88 |

The same attacks on the 18 train locations in the unseen year 2024: all caught, median delays of 3, 15, 2 and 9 days. Naming the attack improved with the same batch: 30 days after the alarm the shape fit types 96% of steps and 43% of drifts correctly on the unseen locations (88% and 11% before the labeller window was fixed).

**Evasion.** Every upward step from +3% is caught. Downward steps are harder (−3%: 40% caught, −8%: 84%, −12%: 92%). Slower, smaller drifts are caught later: 5% over 180 days after a median of 37 days. Adding noise to a 7-day replay to defeat exact matching still leaves 96% caught. Three-day replays are caught 88% of the time while the copy is exact, but 0.5% noise defeats the short-scale match and drops that to 28% (a separate 5-site check, [`results/replay_noise/`](results/replay_noise/summary.md), agrees within sampling).

| Catch rate by step size | Delay by drift speed |
|---|---|
| ![Catch rate by step size](results/catch_vs_size.png) | ![Drift delay by ramp duration](results/delay_vs_drift_duration.png) |

| Alarm threshold trade-off | Calibration |
|---|---|
| ![False alarms and catch rate against threshold](results/false_alarms_vs_threshold.png) | ![Reliability diagram](results/reliability.png) |

**Cost.** Median 0.306 ms per location-day and under 5 MB of peak memory. Signing a reading takes 0.038 ms; checking it 0.089 ms. A full benchmark (2,913 runs) takes about 11 minutes on a laptop CPU; most of that is the shape fit, which now runs to the scored day on every attacked run rather than stopping at the last window boundary.

---

## Quick start

Python 3.11, CPU only.

```
conda env create -f environment.yml
conda activate eo-trust
```

or, without conda:

```
python -m venv .venv
.venv\Scripts\activate              # Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock
```

The clean data and trained models are in the repository, so everything below runs offline.

Full pipeline in one command:

```
python scripts/run_all.py            # download -> align -> train -> tune -> benchmark -> verify
python scripts/run_all.py --offline  # cached data only, no network
python scripts/run_all.py --quick    # quick tuning and benchmark
```

Finished steps are skipped; `--force` re-runs training, tuning and the benchmark. A full first run takes about 15 minutes.

---

## Demo and console

```
python scripts/demo.py
```

Injects a 12% step into a test location, prints the trust score and action day by day as the attack starts, then shows that editing a logged file is caught by the signed log.

The console is a Next.js app in `web/` (Node.js 20 or later). It reads every number from the Python pipeline through a local API (`scripts/api_server.py`), so the interface cannot drift from the evaluated code.

```
cd web
npm install
npm run dev        # API + console on http://127.0.0.1:3000
```

`npm run dev` starts the API with `.venv/Scripts/python.exe` when that venv exists, otherwise with `python` on PATH. To run the two halves yourself, use `python scripts/api_server.py` and `npm run dev:web` in `web/`.

| Page | What it shows |
|---|---|
| Overview | system status, the pipeline, headline results, published failure modes |
| Attack lab | choose a location and attack; observed vs expected, detector scores, trust, and a per-day explanation |
| Live replay | the same run revealed day by day, with an alert when quarantine starts |
| Integrity | the provenance log with a per-record check, live verification, tamper demo, gateway cases, overhead |
| Benchmark | benchmark tables, figures and summary |
| Assess your data | upload any daily CSV, score it, download the verdict |

---

## Step by step

```
python -m src.data.power --all                 # NASA POWER (no key needed)
python -m src.data.sentinel2 --all             # Sentinel-2 (optional, needs CDSE credentials)
python -m src.data.align --all                 # clean, aligned frames
python -m src.detect.context_model --train     # expected-value model (train locations only)
python -m src.eval.tune                        # thresholds -> config/tuned.yaml
python -m src.eval.run_benchmark --sweep       # benchmark -> results/
python -m src.pipeline --location kairouan --attack step --size 0.12 --seed 1
python -m src.trust.gateway --demo             # signed sensor + gateway attack cases
pytest                                         # 358 offline tests
```

**Sentinel-2 credentials (optional).** Create a free Copernicus Data Space account and an OAuth client (Sentinel Hub dashboard, User settings → OAuth clients), then set them for the current terminal only:

```
$env:CDSE_CLIENT_ID="..."          # bash: export CDSE_CLIENT_ID=...
$env:CDSE_CLIENT_SECRET="..."
```

Never write credentials into a file in the repository. Without them the system still runs; only the cloud check is inactive.

---

## Provenance log

`data/provenance/log.jsonl` holds one signed, hash-chained record per downloaded or derived file. Check it on a fresh clone (raw data is not in the repository, so file contents are skipped):

```
python -m src.trust.verify --allow-missing --trust 21ded33c4cec6bf2 --expected-head f5368050c207f622701fdeffd32e683589580b87995c95f1dbb71a8c482bc4e0
```

`--trust` pins the signing key id of the reference run; `--expected-head` checks that no records were removed from the end (184 records). Only one machine should append to the log, since another machine would create its own key.

---

## Outputs

| Path | Content |
|---|---|
| `data/clean/<location>.parquet` | aligned daily frames |
| `models/context_model.joblib`, `models/fusion.joblib` | trained models |
| `config/tuned.yaml` | tuned thresholds and a record of the tuning run |
| `results/summary.md`, `benchmark_table.csv`, `per_scenario.csv`, `system_info.json` | benchmark tables and run details |
| `results/*.png` | the four figures above |
| `data/provenance/log.jsonl` | signed record of every download and derived file |

---

## Reproducibility

- **Deterministic:** every random choice takes a seed. Rerunning the benchmark reproduces `results/benchmark_table.csv` exactly.
- **No leakage:** split by location and by year (18 train, 5 test locations; 2024 held out). The context model and all thresholds use train locations and earlier years only, and the code refuses test frames for training and tuning.
- **Causal:** day *t* only uses data up to day *t*; a test compares a run on a prefix with the full run.
- **Checked:** `python scripts/verify_submission.py --tests` verifies the signed log, the tuned settings, the summary against the benchmark table and the reference copy, then runs the test suite. [docs/REPRODUCE.md](docs/REPRODUCE.md) maps each committed number to the command that produced it.

**Tested on:** Intel x86-64 laptop CPU (8 physical / 12 logical cores), 31.7 GB RAM, Windows (build 10.0.22621), Python 3.11.18, NumPy 2.4.6, pandas 3.1.0, no GPU. Details in `results/system_info.json`.

---

## Repository map

```
config/          settings.yaml (all settings), tuned.yaml (written by tuning)
src/common.py    paths, config loading, logging
src/data/        power.py (NASA POWER), sentinel2.py (Sentinel-2), align.py (clean frames)
src/trust/       provenance.py (signed log), verify.py (verification, tamper demo), gateway.py (signed sensor)
src/attacks/     inject.py (step, drift, replay, spike, stuck, censor, adaptive, slow ramp)
src/detect/      context_model.py, step.py, drift.py, replay.py, consistency.py, fusion.py
src/respond/     policy.py (trust -> action, hysteresis)
src/pipeline.py  end-to-end daily pipeline
src/eval/        scenarios.py, metrics.py, run_benchmark.py, tune.py
web/             Next.js console (TypeScript, Tailwind, rendered locally)
scripts/         run_all.py, demo.py, api_server.py
docs/            DATA.md, USER_GUIDE.md, REPRODUCE.md, experiments/
docs/figures/    architecture.svg and .png (the mermaid flow as a picture)
tests/           pytest suite (synthetic data, no internet)
results/         benchmark outputs
```

---

## Known limitations

Every limit below was measured, and the three fixes that looked promising were tried and rejected on measurement, with the numbers kept in [`docs/experiments/`](docs/experiments/).

| Limit | Measured | Why it stays |
|---|---|---|
| Signatures prove integrity, not honesty | an edited file is caught; a lie signed from the start is not | that is the detectors' job |
| The context is assumed honest | a coordinated edit of the target and its four `nb_*` neighbours hides 0.0% (median); falsifying the context too hides 100% at every size tested | needs a second independent context provider |
| Calibration uses the first year | an attack already active then is absorbed | a clean reference year fixes it |
| Small and short lies | a constant step is caught from 0.1–2.4%; a 3-day pulse only from 7–35% | de-weighted, not alarmed, below that |
| Noisy short replays | 88% caught when exact, 28% at 0.5% noise | the short-scale match needs an exact copy |
| Naming a drift start | 6% exact at the alarm, 24% within 30 days, 96% for steps | information-limited: 2.5% at ten days is under the gap noise |
| Downward bias | the clear-sky check only sees inflated values | caught by the statistical detectors, later |
| One clean alarm | heavy-tailed clean z (pooled sd 1.60), a dry spell at alice_springs reads 5–9 sigma | widening sigma was measured and costs replay detection |
| Site and sensor variation | abidjan: 12% step about six weeks, 2.7% about five months; NASA POWER stands in for a ground station | wet tropics are noisy; `sensor_class` sets a tolerance floor |

**Tried and rejected.** Widening the calibrated sigma (`sigma_tail_factor` 2.5, which leaves the alice_springs day at 2.04) drops 3-day replay detection from 88% to 48%. Moving the calibration quantile to 0.95 leaves the clean alarm unchanged and raises unseen-year false alarms from 0.0031 to 0.0123. Adding GWETTOP as a context feature collapses test recall to 0. Each is recorded with numbers in [`docs/experiments/`](docs/experiments/).

---

## Documentation

| Document | Covers |
|---|---|
| [docs/DATA.md](docs/DATA.md) | the official datasets (NASA POWER, Sentinel-2 L2A): variables, grid, locations, cleaning, provenance, acknowledgements |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | demo, web app, running scenarios, reproducing results, trust anchor, troubleshooting |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | which command produced each committed number, and how to re-check it |
| [results/summary.md](results/summary.md) | all benchmark tables |

**Data acknowledgements.** The data was obtained from the National Aeronautics and Space Administration (NASA) Langley Research Center (LaRC) Prediction of Worldwide Energy Resource (POWER) Project funded through the NASA Earth Science/Applied Science Program. Contains modified Copernicus Sentinel data 2018–2024, processed with the Sentinel Hub Statistical API of the Copernicus Data Space Ecosystem.
