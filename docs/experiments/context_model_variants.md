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
