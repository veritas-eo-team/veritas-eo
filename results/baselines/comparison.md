# VERITAS vs baselines (test locations, standard scenario)

Baseline thresholds tuned on training locations to <= 1.0 clean alarm episodes per location-year. Baselines do not label the attack type.

| method | attack | n_scenarios | catch_rate | median_delay_days | fa_per_location_year | f1 | roc_auc |
|---|---|---|---|---|---|---|---|
| VERITAS (full) | none | 5 | - | - | 0.200 | - | - |
| VERITAS (full) | step | 100 | 1.000 | 2.000 | 0.000 | 0.905 | 0.984 |
| VERITAS (full) | drift | 100 | 1.000 | 10.000 | 0.000 | 0.902 | 0.959 |
| VERITAS (full) | replay | 100 | 1.000 | 2.000 | 0.244 | 0.686 | 0.907 |
| VERITAS without neighbours | none | 5 | - | - | 6.986 | - | - |
| VERITAS without neighbours | step | 100 | 1.000 | 0.000 | 4.411 | 0.667 | 0.713 |
| VERITAS without neighbours | drift | 100 | 1.000 | 0.000 | 4.411 | 0.672 | 0.718 |
| VERITAS without neighbours | replay | 100 | 1.000 | 0.000 | 5.395 | 0.057 | 0.674 |
| CUSUM on climatology | none | 5 | - | - | 0.998 | - | - |
| CUSUM on climatology | step | 100 | 0.510 | 98.000 | 0.000 | 0.296 | 0.769 |
| CUSUM on climatology | drift | 100 | 0.480 | 95.000 | 0.000 | 0.331 | 0.784 |
| CUSUM on climatology | replay | 100 | 0.070 | 30.000 | 0.278 | - | 0.421 |
| Z-score on climatology (7-day mean) | none | 5 | - | - | 1.198 | - | - |
| Z-score on climatology (7-day mean) | step | 100 | 0.170 | 20.000 | 0.748 | 0.019 | 0.950 |
| Z-score on climatology (7-day mean) | drift | 100 | 0.170 | 20.000 | 0.748 | 0.017 | 0.951 |
| Z-score on climatology (7-day mean) | replay | 100 | 0.090 | 17.000 | 0.666 | 0.005 | 0.702 |
| Isolation Forest (same inputs) | none | 5 | - | - | 0.599 | - | - |
| Isolation Forest (same inputs) | step | 100 | 0.040 | 48.000 | 1.074 | 0.001 | 0.753 |
| Isolation Forest (same inputs) | drift | 100 | 0.040 | 48.000 | 1.074 | 0.001 | 0.747 |
| Isolation Forest (same inputs) | replay | 100 | 0.150 | 5.000 | 0.666 | 0.082 | 0.707 |
