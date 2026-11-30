# VERITAS vs standard baselines (Phase 2, Step 10)

**Setup.** `python -m src.eval.run_baselines --budget 1.0`. Same 305 scenarios as the benchmark
(5 unseen test locations, test year 2024, 20 seeds per attack). Baseline thresholds are tuned on
the training locations only, to at most 1.0 clean alarm episode per location-year, so no baseline
sees the test locations before it is scored. The budget applies on the training sites; on the
test sites the tuned CUSUM lands at 0.998 clean alarms per location-year and the 7-day z-score at
1.198, slightly over it. VERITAS sits at 0.200 on the same locations.

Baselines do not label the attack type: they raise an alarm or they do not.

| Method | Step caught | Drift caught | Replay caught | Step delay (median) | Clean false alarms (test) |
|---|---|---|---|---|---|
| **VERITAS (full)** | **100%** | **100%** | **100%** | **2 days** | 0.20 |
| CUSUM on climatology | 51% | 48% | 7% | 98 days | 1.00 |
| Z-score on climatology (7-day mean) | 17% | 17% | 9% | 20 days | 1.20 |
| Isolation Forest (same inputs as VERITAS) | 4% | 4% | 15% | 48 days | 0.60 |
| VERITAS without neighbours (ablation) | alarms almost continuously: 6.99 clean false alarms per location-year | | | | |

The z-score fires early when it fires at all (20 days) because a 7-day mean has to move by only a
few standard deviations to cross its threshold; that low threshold is also why it alarms 1.2 times
per clean location-year and still catches only 17% of attacks. CUSUM is the opposite: quiet on
clean data, but slow, so it catches step and drift attacks only when they are large enough to
accumulate for three months.

**Findings.**

1. At a matched false-alarm budget, standard change detectors catch about half the step and drift
   attacks and take three months to do it (CUSUM 51% and 48% at 98 and 95 days). VERITAS catches
   all three attacks, in 2, 10 and 2 days: 10 to 50 times faster at the same clean alarm rate.
2. A generic anomaly detector fails even with the same inputs. Isolation Forest catches 4% of
   steps and 15% of replays, and its day-level ranking is close to chance (ROC 0.71-0.75). A 12%
   lie looks like an ordinary day unless the expected value comes from independent witnesses and
   is tested statistically.
3. The neighbour witnesses are essential. Remove them and clean false alarms rise from 0.20 to
   6.99 per location-year (35-fold), and replay F1 falls from 0.686 to 0.057: without peers the
   system alarms on ordinary weather instead of on disagreement.

The ablation row's detection delays are meaningless because it alarms on almost every clean day;
only its false-alarm rate should be read. Full numbers, including precision, recall and Brier
scores per attack, are in `results/baselines/comparison.csv`.
