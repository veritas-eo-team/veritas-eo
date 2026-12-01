# White-box red team

The attacker can run VERITAS itself on every candidate attack (full knowledge).

## Safe-attack envelope: largest constant bias that stays hidden (days)

| site | direction | 30_days_bias | 90_days_bias | 180_days_bias |
|---|---|---|---|---|
| abidjan | down | 8.2% | 7.4% | 7.4% |
| abidjan | up | 2.3% | 2.3% | 2.3% |
| alice_springs | down | 1.8% | 1.8% | 1.8% |
| alice_springs | up | 0.2% | 0.0% | 0.0% |
| kairouan | down | 10.4% | 6.8% | 5.1% |
| kairouan | up | 0.2% | 0.0% | 0.0% |
| lyon | down | 24.8% | 17.4% | 8.6% |
| lyon | up | 7.6% | 3.1% | 0.2% |
| pergamino | down | 8.6% | 7.6% | 7.6% |
| pergamino | up | 0.0% | 0.0% | 0.0% |

## Greedy adaptive attacker (bias chosen week by week)

| site | direction | days | bias_mean | bias_max | bias_final | bias_days | caught_day |
|---|---|---|---|---|---|---|---|
| kairouan | up | 180 | 1.9% | 21.5% | 1.2% | 3.45 | never |
| kairouan | down | 180 | 2.8% | 20.3% | 0.0% | 5.00 | 56 |
| alice_springs | up | 180 | 1.5% | 19.9% | 0.0% | 2.62 | never |
| alice_springs | down | 180 | 0.2% | 5.5% | 0.0% | 0.38 | 7 |
| lyon | up | 180 | 12.7% | 49.6% | 0.4% | 22.80 | never |
| lyon | down | 180 | 13.6% | 48.8% | 0.0% | 24.39 | 140 |
| abidjan | up | 180 | 3.6% | 13.3% | 0.0% | 6.54 | 91 |
| abidjan | down | 180 | 2.0% | 18.0% | 0.0% | 3.55 | 42 |
| pergamino | up | 180 | 5.6% | 48.0% | 0.0% | 10.12 | never |
| pergamino | down | 180 | 9.2% | 20.3% | 9.8% | 16.51 | never |

Median across sites: a constant upward lie must stay below 0.0% to remain hidden for 180 days (range 0.0% - 2.3%).

## Clear-sky tolerance sensitivity: largest upward bias hidden for 180 days

Each column is a sensor class and the tolerance floor it imposes.

| site | GRIDDED (tol 0%) | CIMC_A (tol 2%) | CIMC_B (tol 5%) |
|---|---|---|---|
| abidjan | 2.3% | 4.3% | 6.4% |
| alice_springs | 0.0% | 1.6% | 1.6% |
| kairouan | 0.0% | 1.8% | 1.8% |
| lyon | 0.2% | 2.1% | 5.3% |
| pergamino | 0.0% | 2.0% | 5.1% |

Median across sites: GRIDDED 0.0% (0.00 bias-days over 180 days), CIMC_A 2.0% (3.52 bias-days over 180 days), CIMC_B 5.1% (9.14 bias-days over 180 days)

## Coordinated edit: the lie moves the context with it

The same attacker scales `target`, every `nb_*` and (variant `all`) every `ctx_*`
by one factor, so the context model's predictors move with its target and the
physical checks compare the lie with itself. Sentinel-2 stays honest: it is not
the site's sensor feed.

Largest constant upward bias that stays hidden:

| edit | 30 days | 90 days | 180 days |
|---|---|---|---|
| sensor only | 0.2% | 0.0% | 0.0% |
| all | 100.0% | 98.8% | 77.4% |
| nb | 2.0% | 1.1% | 0.5% |

A value at the 100% bisection cap means the attacker was still hidden at every size tested, not that the envelope stops there.

Greedy weekly attacker, median of the mean hidden bias over 180 days: sensor only 3.6%; all 99.2%; nb 5.7%.
