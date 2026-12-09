# VERITAS: Weather Data Trust Monitor

**TSYP14 "Ground Truth Under Attack", Track 2: False-Data Injection.**

A daily solar-radiation series can be falsified quietly: a 12% bias, a slow drift or a replayed week still looks like plausible weather, passes range checks, and shifts the irrigation, drought and insurance decisions built on it. VERITAS answers this with two independent layers:

- **Cryptography** proves that data has not changed since it was recorded: every file and every sensor reading is signed with Ed25519 and chained into a tamper-evident log.
- **Context** proves that the data still makes sense: each day is checked against what the attacker cannot control (neighbouring grid cells, other variables, clear-sky physics and Sentinel-2 cloud), and a daily trust score drives an action.

The second layer exists because the first one has a blind spot: a compromised sensor signs its false values with a valid key, and the signatures accept it.

**Headline result:** on 5 test locations (out of 23) that the system never saw during training, in a year it never saw (2024), every standard attack (12% step, drift to 15%, 7-day replay, 30-day deletion) was caught in all 100 runs, with 0.0 to 0.25 false-alarm episodes per location-year, at a median 0.306 ms per location-day on a laptop.

---

## Contents

1. [How it works](#how-it-works)
2. [Results](#results)
3. [Quick start](#quick-start)
4. [Demo and web app](#demo-and-web-app)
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
    C --> M["Context model<br/>expected value + uncertainty"]
    M --> G["Gap = log observed - log expected<br/>per-site calibration"]
    G --> D1["CUSUM<br/>steps"]
    G --> D2["EWMA + slope test<br/>drifts"]
    C --> D3["Window matching and gaps<br/>replays, stuck values, deletions"]
    C --> D4["Physics checks<br/>clear-sky ceiling, satellite cloud"]
    D1 --> F["Fusion<br/>compromise probability"]
    D2 --> F
    D3 --> F
    D4 --> F
    F --> P["Trust score and action<br/>accept / deweight / verify / quarantine"]
```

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
docs/            DATA.md, USER_GUIDE.md
tests/           pytest suite (synthetic data, no internet)
results/         benchmark outputs
```

---

## Known limitations

- **Signatures prove integrity, not honesty.** They show that data is unchanged since it was signed, not that the source told the truth; that is the detectors' job.
- **The context is assumed honest.** An attacker who also changes the neighbouring cells and the other variables consistently is out of scope. Measured boundary: a coordinated edit that shifts the target together with the four `nb_*` neighbours leaves a 0.0% median hidden upward bias at 30/90/180 days (5 test sites, `results/red_team/coordinated_envelope.csv`) — the clear-sky ceiling, not the context model, bounds the upward lie; shifting the target, the neighbours and the `ctx_*` variables together (`all`) hides a constant upward bias at the 100% bisection cap at every size tested (median 1.0 at 30/90/180 days; the red-team table's mean across the 5 sites is 100%, 98.8% and 77.4%), so closing that blind spot needs a second independent context provider.
- **Calibration uses the first year.** An attack already active then is absorbed into the calibration.
- **Clean z is heavy-tailed.** The one clean alarm in the frozen batch is not a threshold problem: at alice_springs the wet-season onset sits beyond the site's own quiet reference, and clean z has a heavier tail than the Gaussian calibration assumes (pooled sd 1.60, P(|z| > 3) 4.3% against 0.27% for N(0,1), 12.8% at alice_springs), so a real dry spell reads 5–9 sigma. `calibrate_site(..., sigma_tail_factor=f)` can widen the calibrated sigma so the out-of-fold tail matches, but the factor is MSI-only ([`docs/TODO.md`](docs/TODO.md) item 6) and not measured: f = 2.5 alone leaves that day at |z| 2.04. Widening it anyway was measured on the MSI (4 Dec 2026) and rejected: with f = 2.5 and the retuned thresholds the catch rate holds at 100%, but short-replay detection breaks (the replay sweep drops 88% to 48% at a 3-day replay, 96% to 64% at 7 days with 0.5-1.0% noise; test replay recall 0.703 to 0.501, unseen year 0.690 to 0.506), so the shipped factor stays 1.0 and this one clean alarm is a documented limit, not a threshold to tune.
- **Cloudy tropical sites are slow.** At the test site abidjan, a 12% step takes a median of about six weeks to alarm, and a 2.7% step about five months.
- **Downward bias is harder.** The clear-sky check only sees inflated values; deflation relies on the statistical detectors and is caught later.
- **A patient upward lie survives.** A bias kept under the drift threshold never accumulates into a violation: the largest constant upward bias that stays hidden for 180 days is 0.0% at the median of the 5 test sites (range 0.0–2.3%) for a sensor-only edit, and 0.0% at the median for a neighbour-only coordinated edit (target + the four `nb_*` neighbours). If the context is also falsified together with the target (`all`: target + `nb_*` + `ctx_*` shifted together), that same 180-day bias is hidden at the 100% bisection cap at every size tested (median across sites 1.0 at 30/90/180 days; the red-team table's mean across the 5 sites is 100%, 98.8% and 77.4%; the 5.7% `nb` greedy mean and 99.2% `all` greedy final at 180 days). Four of the ten greedy runs were caught (days 7, 42, 56 and 140).
- **A short lie is only de-weighted.** The detection floor ([`docs/experiments/red_team.md`](docs/experiments/red_team.md) §5) is the smallest lie the shipped detector catches within 180 days: a constant step from 0.1% (alice_springs, pergamino) to 2.4% (abidjan), a ramp from 0.1% to 4.7%, but a 3-day pulse only from 7.0% (kairouan) to 35.0% (abidjan), and at alice_springs and lyon a 3-day pulse stayed hidden at the 50% cap the bisection tests. There it is de-weighted, not alarmed: a 50% three-day pulse peaks at `p_compromise` 0.26 (trust 0.74, action `deweight`), and an alarm needs `verify` or `quarantine`. That is the same transient blind spot the greedy attacker uses (49.6% hidden at Lyon), measured from below rather than assumed.
- **Noisy short replays.** 3-day copies are caught 88% of the time when exact, but 0.5% noise defeats the short-scale match and drops that to 28% (5-site check: [`results/replay_noise/`](results/replay_noise/summary.md)).
- **Replay per-day precision is low** (0.67 on the unseen sites, 0.87 on the train sites in the unseen year): an alarm persists for a few days after the copied week ends. Per-episode precision is 0.90 and 1.00.
- **Drift attribution is weak at the alarm, better a month later.** Catching a drift is reliable, naming its start is not: exact start accuracy at the alarm is 6% on the test sites and 7.5% on the train sites in the unseen year, rising to 24% and 43% when a 30-day tolerance is allowed, against 96% for steps. The fusion layer is the weak link, not the drift detector: a 60-day ramp is only about 2.5% up ten days in, below the day-to-day noise in the gap, and the tuner's labelled cases agree (`shape_labels` in `config/tuned.yaml`). Fixing the labeller window, which used to score a day it had not seen, moved the 30-day figure from 11% to 43% on the train sites; the alarm-time figure is information-limited and no threshold was tuned to lift it.
- **Gridded data as the sensor.** NASA POWER plays the role of the in-situ stream; on a real ground station the context model would be less accurate and the clear-sky check would need a tolerance. `consistency.sensor_class` sets that tolerance as a floor (2% or 5% for a pyranometer calibration class) rather than a tuning choice; the measured envelope is in [`docs/experiments/red_team.md`](docs/experiments/red_team.md).

---

## Documentation

| Document | Covers |
|---|---|
| [docs/DATA.md](docs/DATA.md) | the official datasets (NASA POWER, Sentinel-2 L2A): variables, grid, locations, cleaning, provenance, acknowledgements |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | demo, web app, running scenarios, reproducing results, trust anchor, troubleshooting |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | which command produced each committed number, and how to re-check it |
| [docs/DEMO.md](docs/DEMO.md) | the two-to-three minute live demo: commands, what to point at, fallbacks |
| [results/summary.md](results/summary.md) | all benchmark tables |

**Data acknowledgements.** The data was obtained from the National Aeronautics and Space Administration (NASA) Langley Research Center (LaRC) Prediction of Worldwide Energy Resource (POWER) Project funded through the NASA Earth Science/Applied Science Program. Contains modified Copernicus Sentinel data 2018–2024, processed with the Sentinel Hub Statistical API of the Copernicus Data Space Ecosystem.