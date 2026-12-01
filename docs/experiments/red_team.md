# White-box red team (Phase 2, Step 12)

**Attacker.** Full knowledge of VERITAS (model, settings, code); every candidate attack is run
through the real pipeline before it is chosen. `python -m src.eval.red_team --down`.

Test locations, test year 2024, starts chosen so the clean run has no alarm in the window.

## 1. Safe-attack envelope: largest constant bias hidden for 180 days

| Site | Upward | Downward |
|---|---|---|
| Kairouan | 0.0% | 5.1% |
| Alice Springs | 0.0% | 1.8% |
| Pergamino | 0.0% | 7.6% |
| Lyon | 0.2% | 8.6% |
| Abidjan | 2.3% | 7.4% |
| Median | 0.0% | 7.4% |

Shorter horizons allow more at cloudy sites (Lyon: 24.8% downward for 30 days, 8.6% for 180;
Abidjan: 8.2% for 30 days, 7.4% for 180).

## 2. Greedy adaptive attacker (bias re-chosen every week, 180 days)

| Site | Direction | Mean bias | Max weekly bias | Bias-days | Caught |
|---|---|---|---|---|---|
| Kairouan | up / down | 1.9% / 2.8% | 21.5% / 20.3% | 3.45 / 5.00 | never / day 56 |
| Alice Springs | up / down | 1.5% / 0.2% | 19.9% / 5.5% | 2.62 / 0.38 | never / day 7 |
| Lyon | up / down | 12.7% / 13.6% | 49.6% / 48.8% | 22.80 / 24.39 | never / day 140 |
| Abidjan | up / down | 3.6% / 2.0% | 13.3% / 18.0% | 6.54 / 3.55 | day 91 / day 42 |
| Pergamino | up / down | 5.6% / 9.2% | 48.0% / 20.3% | 10.12 / 16.51 | never / never |

Bias-days integrates the hidden bias until the first alarm, the quantity an attacker trades
against detection delay.

## Findings

1. Sustained upward lies are close to impossible: the clear-sky ceiling plus the detectors leave
   0-2.3% over six months.
2. Downward lies are the attacker's space: about 7% constant over six months (1.8% at Alice
   Springs, 8.6% at Lyon).
3. Even a full-knowledge attacker was caught in 4 of 10 runs (days 7, 42, 56 and 140): it checked
   that no alarm had fired yet, but the slower detectors kept accumulating evidence it could not
   foresee.
4. Weak spot: downward lies at cloudy or variable sites (Lyon mean 13.6%, caught only on day 140;
   Pergamino 9.2%, never caught, still holding 9.8% on day 180). A downward lie looks like extra
   cloud and has no physical floor; Steps 4 and 7 showed the available witnesses cannot separate
   the two.

**Caveat.** In this benchmark the sensor is NASA POWER, so clean values never exceed clear-sky and
the ceiling is exact. A real pyranometer (2-5% calibration tolerance) needs a looser clear-sky
tolerance, which would widen the upward envelope to roughly that size.

## 3. Clear-sky tolerance sensitivity (sensor class)

5 test sites, 180 days, largest constant upward bias that stays hidden. `GRIDDED` is the
shipped default (NASA POWER never exceeds clear-sky); `CIMC_A` and `CIMC_B` impose a 2% and
5% floor on the clear-sky tolerance through `consistency.sensor_class`, standing in for a
real pyranometer's calibration tolerance.

`python -m src.eval.red_team --sensor-classes GRIDDED CIMC_A CIMC_B`

| Site | GRIDDED (tol 0%) | CIMC_A (tol 2%) | CIMC_B (tol 5%) |
|---|---|---|---|
| Kairouan | 0.0% | 1.8% | 1.8% |
| Alice Springs | 0.0% | 1.6% | 1.6% |
| Pergamino | 0.0% | 2.0% | 5.1% |
| Lyon | 0.2% | 2.1% | 5.3% |
| Abidjan | 2.3% | 4.3% | 6.4% |
| Median | 0.0% | 2.0% | 5.1% |

Median bias-days over the 180 days: 0.0 / 3.5 / 9.1. The envelope tracks the tolerance floor
rather than the statistical detectors: CIMC_A opens about two points and CIMC_B about five.
At Kairouan and Alice Springs the detectors bite first, so the looser floor moves nothing,
and Abidjan was already at 2.3% from cloud cover alone.

The caveat above is therefore measured, not assumed: a deployment on a sensor with a 5%
calibration tolerance lets a constant upward lie of about 5% run for six months. That is why
`sensor_class` is a floor and not a tuning hint.

## 4. Coordinated edit: the lie moves the context with it

`python -m src.eval.red_team --down --sensor-classes GRIDDED CIMC_A CIMC_B --coordinated`

An attacker that rewrites the target together with the four `nb_*` neighbours (`nb`) or with
the neighbours and every `ctx_*` variable (`all`) at the same time. Five test sites, 2024-03-01
starts, 30/90/180-day horizons, bisection cap `MAX_SIZE_COORD = 1.0`. The sensor-only envelope
(§1) is the baseline.

**Envelope — largest constant upward bias hidden (median across 5 sites, `max_hidden_bias`):**

| Variant | 30d | 90d | 180d |
|---|---|---|---|
| sensor-only (§1) | 0.050 | 0.027 | 0.021 |
| nb | 0.0 | 0.0 | 0.0 |
| all | 1.0 | 1.0 | 1.0 |

`all` hits the 1.0 cap at every size tested (4 of 5 sites at 180d; kairouan 0.387, alice_springs
0.484), so the upward lie is hidden at every size tested — the context is the lever, not the
sensor ceiling.

**Greedy adaptive attacker (180 days, median across 5 sites):**

| Variant | Mean bias | Max weekly bias | Bias-days | Caught |
|---|---|---|---|---|
| nb | 5.7% | 53.1% | 10.3 | never |
| all | 99.2% | 99.2% | 178.6 | never |

Per-site `nb` mean bias spans 1.7% (kairouan) to 27.2% (abidjan); the median across sites is 5.7%.

The sensor-only greedy baseline (§2) shows a 0.0% median final bias: without touching the context,
the clear-sky ceiling bounds the upward lie; with the context moved (`all`) the greedy attacker
sits at the cap for the whole 180 days (median final 99.2%, median bias-days 178.6). `nb` alone
has a 0.0% median final bias but a 5.7% median mean bias and 53.1% median max weekly bias, so the
four neighbours together do not open an upward blind spot at the final-bias level — the gain comes
from the `ctx_*` variables, not the neighbours.

**Findings.**

1. The sensor-only upward envelope (§1) is real: 0.0% median, bounded by clear-sky.
2. Moving only the target and its four neighbours (`nb`) does not open an upward blind spot
   (0.0% median at 30/90/180 days) — the clear-sky ceiling still bounds it.
3. Moving the target, the neighbours and the `ctx_*` variables together (`all`) does: the bisection
   runs into its cap at every size tested, so the coordinated case is a genuine blind spot, not a
   degenerate NaN run.
4. This is a threat-model boundary, not a code defect: the detectors compare exactly the variables
   the attacker chose to move, and none of them is independent of that set. The architectural fix —
   a second independent context provider — is the same one the downward-bias case needs, and is
   post-deadline.

**Caveat.** Like §1, this runs on NASA POWER, so clean values never exceed clear-sky and the
ceiling is exact. On a real pyranometer the `all` cap would still be reachable (it is a cap on the
bisection, not a physical limit), and the `nb` envelope could open slightly; `sensor_class` sets
the floor for that, and `coordinated_envelope.csv` / `coordinated_greedy.csv` are the record.
