# Experiment: context-model variants for cloudy sites (Phase 2)

**Goal.** Reduce gap noise at cloudy sites (Lyon, Abidjan), where small attacks are detected late.
For the +2.7% adaptive step across seeds, Abidjan is caught on day 94-221, Lyon by day 65, and the
sunny sites by day 15.

**Method.** `python -m scripts.compare_context_models`. Calibrated gap std (annual cycle removed, as
in `calibrate_site`). Training sites out-of-fold by location; test sites in 2024 after calibration
on 2023.

| Variant | Train sites (mean) | Test sites (mean) | Lyon | Abidjan |
|---|---|---|---|---|
| Ridge (current) | 0.0829 | 0.0904 | 0.1584 | 0.0860 |
| Ridge + neighbour extras (min, max, clearness, range) | -0.2% | -0.6% | -0.6% | -0.2% |
| Gradient boosting + neighbour extras | +1.7% | +2.2% | +2.8% | -3.4% |

**Findings.**

1. The current model already uses what the inputs can tell; the remaining noise is local weather
   that neighbouring cells 1 degree away do not see.
2. The step CUSUM accumulates only shifts above k ~ 1.1 noise units, so its smallest reliably
   detected step is about 1.1 x site noise: ~6-7% at sunny sites, ~9.5% at Abidjan and Pergamino,
   ~17.5% at Lyon. At sunny sites the clear-sky physics check catches far smaller biases.
3. Adding NASA POWER's cloud amount for the site cell was rejected: in this benchmark the sensor
   values are NASA POWER radiation, which is derived from the same cloud retrievals, so the gain
   would be leakage, not a real independent witness.

**Decision.** Keep the current context model. Report a per-site minimum detectable bias instead of
a single headline, and state the cloudy-site limit openly.

## GWETTOP as a fitted context variable (rejected)

**Goal.** `GWETTOP` (surface soil wetness) is downloaded for every site but excluded at the feature
layer because it reflects past rain, not today's sky. It is a near-independent witness for
`PRECTOTCORR` - a 30-day rain lie leaves soil wetness behind - so fitting it was expected to explain
part of the gap noise at the sites that are hardest to model.

**Method.** One change: `EXCLUDED_VARS = frozenset()` (22 features: `ctx_GWETTOP` +
`ctx_GWETTOP_missing`), then a full MSI batch each time (`--train`, `tune`, `run_benchmark --sweep`,
`red_team --floor`), judged against the committed reference table.

| Batch | Features | c | unseen-year FA/location-year step / replay / censor / none | 2024 test FA/location-year replay / censor / none |
|---|---|---|---|---|
| shipped | 20 | 1.8245 | 0.000 / 0.0031 / 0.0033 / 0.0554 | 0.2442 / 0.2507 / 0.1996 |
| GWETTOP, sigma_quantile 0.95 | 22 | 2.176 | 0.0959 / 0.0678 / 0.0597 / 0.055 | 0.000 / 0.000 / 0.000 |
| GWETTOP, sigma_quantile 0.5 | 22 | 1.8375 | 0.2184 / 0.1388 / 0.1359 / 0.1109 | 0.000 / 0.000 / 0.000 |

**Findings.**

1. The false alarms do not disappear, they move: the 2024 test split goes to zero while the
   unseen-year split rises. The residual distribution shifts between years instead of sharpening,
   which is the one failure mode a trust monitor cannot have.
2. This is the feature, not the calibration quantile. The 0.95 batch widened sigma (+19.3% on `c`)
   and still showed the unseen-year rise; the 0.5 batch reproduces it at 1.8-2.3x with `c` within
   0.7% of shipped.
3. No red-team gain. The 180-day detection floor is unchanged: abidjan still 35.0% at the 3-day
   pulse, lyon still >50%, alice_springs >50% -> 46.2%, and the coordinated-edit envelope moves
   within a point.
4. What the test rows give back is not discrimination: replay precision 0.670 -> 0.930 only because
   the test false alarms left, while adaptive_step recall slips 0.650 -> 0.641 and step
   attribution_acc_30d 0.87 -> 0.68.

**Decision.** Keep `GWETTOP` at the feature layer (`EXCLUDED_VARS = frozenset({"GWETTOP"})`). It stays a
downloaded witness, not a fitted feature. Retained as a measured negative rather than deleted.

## Calibration quantile on the shipped 20-feature detector (rejected)

**Goal.** `sigma_quantile` sets which quantile of the out-of-fold `|residual| / scale` the per-site
calibration matches. `q = 0.5` matches the median and reproduces the shipped numbers bit for bit;
a larger `q` matches the tail instead, so a heavy-tailed clean residual widens sigma without
widening every day. The target was the one clean false alarm in the frozen batch (alice_springs,
9 Dec 2024), a real wet-season onset that reads `z = -5.09` because the site's own reference
window is quieter than 0.02 and the tail of clean `z` is heavy (pooled sd 1.60).

**Method.** One change: `context_model.sigma_quantile: 0.5 -> 0.95` in `config/settings.yaml`, then
one MSI batch at 20 features (`--train`, `tune`, `run_benchmark --sweep`); judged against the
committed reference table with `scripts/check_results.py`. A first attempt at this batch is
invalid: `config/settings.yaml` had not been edited, so both runs fitted `c = 1.8245` and the
sweep reproduced the reference at 0 differences. The gate for a valid run is `c`: at `q = 0.95`
the factor must be about 2.244, not 1.8245.

| Batch | q | c | attached sigma | pooled clean z std | test FA replay / censor / none |
|---|---|---|---|---|---|
| shipped | 0.5 | 1.8245 | 1.00x | 1.15 | 0.2442 / 0.2507 / 0.1996 |
| this batch | 0.95 | 2.2440 | 1.23x | 0.90 | 0.000 / 0.000 / 0.1996 |

**Findings.**

1. Two of the three target false-alarm rows fall to zero: 2024 test replay 0.2442 -> 0.000 and
   censor 0.2507 -> 0.000, with catch rate still 1.000 in all 11 rows and every median delay
   unchanged (test 2 / 10 / 2 / 9 / 4.5 days; unseen year 3 / 15 / 2 / 9). `check_results` reports
   67 differing values.
2. The clean row does not move: test `none` stays at 0.1996, the same single episode. The alarm this
   batch exists to remove survives a 23% wider sigma, so the documented heavy-tail limitation is
   not fixed by the calibration quantile either.
3. The unseen year rises where the test split falls: replay FA 0.0031 -> 0.0123 and replay precision
   0.8709 -> 0.8862, while `none` drops 0.0554 -> 0.000 and `censor` holds at 0.0033. The absolute
   rise is small (about one episode across 18 location-years) but it is the same cross-year movement
   that rejected the GWETTOP feature.
4. The trade on the real attacks is mixed. Gain: test replay precision 0.670 -> 0.834 and F1
   0.686 -> 0.762; test censor precision 0.941 -> 1.000 and F1 0.803 -> 0.824. Loss: adaptive_step
   recall 0.650 -> 0.637 and F1 0.788 -> 0.778, test replay attribution_acc 0.790 -> 0.780. Step
   attribution_acc_30d holds at 0.870. The tuner loosened the step limit a little (`step.k` 1.0619
   -> 1.0387, `phi` 0.1632 -> 0.1641) and left the rest unchanged.

**Decision.** Keep `sigma_quantile = 0.5`. The pre-registered bar was: the three false-alarm rows must
fall, the unseen-year rows must not rise, and adaptive_step recall / step attribution_acc_30d / F1
must hold within 0.02. This batch fails two clauses - `none` is unchanged, not smaller, and the
unseen-year replay row rises - and it does not remove the clean alarm it was built for. Promotion
would also require a fresh red-team floor batch and regeneration of every table and figure that
reads `sigma`, which was not viable before the deadline. If the quantile route is revisited, the
useful target is the tail calibration itself (a per-site tail target), not a single global `q`:
widening for the pooled tail removes alarm-persistence false alarms and leaves the site whose
own reference is too quiet.
