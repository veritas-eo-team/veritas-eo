# Open work: closing the known limitations

Tracks the work behind each bullet in [README.md § Known limitations](../README.md#known-limitations).
Ordered by (expected win / risk) under the 10 Dec freeze and the 11 Dec deadline.

**Rules for this list.**

- Thresholds, grids and any number that ends up in the README are produced on the MSI PC only.
  Nothing here that retunes or derives data may run on the laptop: it appends to
  `data/provenance/log.jsonl` and invalidates the README's `--expected-head` hash.
- Every detector change invalidates `config/tuned.yaml` (currently stale versus the widened
  grids in `src/eval/tune.py`) and therefore the benchmark tables, the four figures, the LORO
  and red-team runs. Collect changes, then do **one** retune batch.
- New detectors must hold the false-alarm budget (`fa_target_per_location_year: 1.0`) on clean
  training frames before they can replace anything. Report the cost, do not hide it.
- Do not hand-edit a reported number. If a fix moves a metric, the metric is regenerated.

## 1. Now — code and tests, no new data, no MSI needed

- [x] **Multi-scale replay matching.** `replay.m_scales` (`[3, 5]` in `config/settings.yaml`)
      adds exact matching at short window lengths; the near-copy profile stays at `m`, since
      near-similarity over three days is dominated by natural repeats. A short-scale exact copy
      only counts when the context disagrees (rolling mean |z| over that window >
      `disagree_thr`), and that gate is applied to the `exact` flag itself — the fusion forces
      `p >= 0.99` on `replay_exact`, so an ungated flag would force alarms on ordinary
      repeats. `detect()` now reports `m_matched` per day and the pipeline's period-start
      estimate uses the scale that actually matched. `src/eval/tune.py` computes the same
      gated set (`_replay_exact`), so the tuned `near_thr` is calibrated against the detector
      that runs in production.
      *Checked here:* 8 sites (tozeur, riyadh, paris, manaus, helsinki, abidjan, guangzhou,
      alice_springs), clean 2024 → 0 alarm episodes, identical to `m_scales: []`; 3-day and
      5-day noiseless copies on 6 sites → caught at most sites, `replay_score` 2.0 vs 0.6–0.8
      before. 1%-noisy short copies are still missed: documented, not fixed.
      *Re-measured on the MSI (30 Nov, retuned batch):* 3-day noiseless copies 28% → 88%; with
      0.5% or 1.0% noise still 28%, because the short-scale gate needs the exact match. Clean
      system false alarms 1.967 → 0.033 per location-year against a budget of 1.0.

- [x] **Copy-span attribution and episode precision.** `detect()` attrs now carry
      `source_end`, `copy_end`, `span_days` and `match_m` beside `est_start`/`source_start`, by
      extending the match forward while the target still equals the source shifted by the
      matched offset (`span_tol`), stopping where source and copy would meet. A stuck run
      reports its full length. `src/eval/metrics.py` gains `episode_metrics()` and the
      benchmark table gains `alarm_episodes`, `episode_precision` and `episodes_per_attack`,
      so "one alarm per copy" is measurable separately from per-day precision.
      *Not carried into the C5 output:* `pipeline.C5_COLUMNS` is a checked contract, so the
      span stays a detector attribute for now; exposing it to the console needs a deliberate
      contract version.
      *Re-measured on the MSI:* 7-day replay median delay 5.0 → 2.0 days, per-day precision
      0.584 → 0.670 (test) and 0.871 (unseen year), episode precision 0.90 / 1.00, 1.22 alarm
      episodes per attack. The 0.58 claim is replaced in the README.

- [x] **Sensor class as a config knob.** `consistency.sensor_class` (`GRIDDED` → floor 0.0,
      `CIMC_A` → 0.02, `CIMC_B` → 0.05) sets a floor on `clearsky_tol`: the effective tolerance
      is `max(clearsky_tol, floor)` and the floor is reported in the params, so a ground-station
      deployment cannot quietly tune below its calibration tolerance. `src/eval/tune.py` raises
      the chosen tolerance to the floor and records both values in `tuned.yaml`.
      `src/eval/red_team.py` gains `--sensor-classes`, which sweeps the floor and writes
      `results/red_team/tolerance_sensitivity.csv` plus a section in its `summary.md`.
      *Measured here* (5 test sites, 180 days, constant upward bias, median across sites):
      0.0% hidden at the GRIDDED floor (range 0.0–2.3%), 2.0% at CIMC_A (1.6–4.3%), 5.1% at
      CIMC_B (1.6–6.4%) — equivalent to 0.0 / 3.5 / 9.1 bias-days. The envelope tracks the
      tolerance, as the red-team caveat predicted; at kairouan and alice_springs the statistical
      detectors bite first, so the floor moves nothing.
      *Evidence replaced in* `docs/experiments/red_team.md` (§3).
      *Reproduced on the MSI:* the retuned run emits the same table byte for byte (0.0 / 2.0 /
      5.1 median, 0.0 / 3.5 / 9.1 bias-days), so the sweep does not depend on the tuned step,
      drift or replay thresholds.

- [x] **Bias-day metric.** `metrics.bias_days()` integrates |bias| up to the first alarm (daily
      samples), and the red-team envelope and greedy tables report it beside every bias
      percentage, since that is the quantity an attacker optimises. Metric-only: no threshold
      changes, no retune needed.

## 2. Gated on the MSI retune

All four ran in the 1 Dec batch: implemented before the retune, then re-measured with it. See the
1 Dec entry at the foot of this file.

- [x] **Calibration hardening** (vs "Calibration uses the first year"). Replace the fixed
      `eval.warmup_days: 365` fit with an expanding refit, add a change-point screen (CUSUM or
      PELT) on calibration residuals that drops the pre-change segment and re-fits, and surface a
      `calibration_contaminated` flag. Must not raise clean-data false alarms — that is the whole
      cost of the change, so it needs the tune run.

- [x] **Heteroscedastic standardisation** (vs "Cloudy tropical sites are slow"). Let the context
      model emit a per-day predicted std (cloud, RH, seasonality) instead of relying on the flat
      `context_model.sigma_min: 0.02` floor, and feed detectors `e / sigma_t` so overcast days
      stop diluting the CUSUM. Expect the abidjan latency figure to move; that is the point.

- [x] **Clear-day gated step test.** Run the step statistic on the clear-day subset only, reusing
      `clear_days()` from `src/detect/consistency.py`. Smaller change than the above, larger SNR
      gain per day used.

- [x] **Long-horizon bias check** (vs "A patient upward lie survives"). Pool the site against its
      four `nb_*` neighbours and its own previous three years on an annual window, so a 0.5%
      constant becomes a violation in roughly a year rather than never. New detector: needs
      calibration and an adversarial re-run, not just a threshold.

## 3. Deliberately not fixing

- **Downward bias** ("Downward bias is harder"). `docs/experiments/mirror_check.md` is decisive:
  neighbouring POWER cells disagree by 2.7–5.7% on clear days, so the best safe `under_tol` is
  7.5%, and the step detector already catches 92% of −8% steps. `consistency.mirror` stays
  `false`. Do not re-enable it hoping for a win. A real fix needs a second witness (high-cadence
  satellite clearness, or a co-located reference instrument) — post-deadline. Meanwhile the code
  stays in place, tested, as the documented negative result, and can be exposed as an optional
  module in the console.

- **A coordinated edit** ("The context is assumed honest"). An attacker that rewrites `target`,
  every `nb_*` and every `ctx_*` together moves nothing the detectors compare: `z` stays near 1,
  the clear-sky ratio is unchanged and the step and drift statistics see no disagreement, so the
  bisection runs into its cap instead of finding an envelope. A threat-model boundary, not a
  defect — now measured on 5 test sites (MSI, `results/red_team/coordinated_envelope.csv` and
  `coordinated_greedy.csv`): the neighbour-only (`nb`) edit leaves a 0.0% median hidden upward
  bias at 30/90/180 days, so the clear-sky ceiling rather than the context model bounds the upward
  lie; the full (`all`) edit hides a constant upward bias at the 100% bisection cap at every size
  tested (median 1.0 at 30/90/180 days; greedy `all` mean 99.2% and final 99.2% at 180 days).
  The preliminary single-site laptop check (kairouan, 30-day) is superseded by the MSI 5-site
  numbers. The lever that would close the gap is a second independent witness, the same one the
  downward case needs.

- **"Signatures prove integrity, not honesty."** A scope boundary, not a defect. Strengthen the
  wording (accountability vs detection) rather than the code. If one thing is added, it is a
  monotonic per-source sequence number in `src/trust/provenance.py`, so a source cannot silently
  re-sign history.

- **"The context is assumed honest."** Stays out of scope, but demonstrate the boundary: one
  coordinated-edit red-team case (target + `nb_*` + `ctx_*` shifted together) showing every
  witness going quiet. One case, no new infrastructure. The architectural fix — a second
  independent context provider — is post-deadline.

- **Noisy 3-day replays** ("Noisy short replays" in the README). Relaxing the short-scale
  match was tried as the fix and rejected on measurement. A 3-day copy carrying 0.5% sensor
  noise deviates from its source by a mean 0.46% of the level, but on clean data 19% of days
  already have a 3-day window within 1% of an earlier one, 54% within 2%. A tolerant short
  match at the tolerance needed to see the copy therefore spends the whole 1.0 false-alarm
  budget before the context gate is applied; normalising by the site's local std does not
  separate the populations either (clean p99 0.97, max 0.99). The experiment was implemented,
  measured and reverted, not shipped. What is kept is the harness, so the claim stays
  measurable: `python scripts/measure_replay_noise.py` sweeps copy length (3/5/7 days) against
  noise (0/0.5/1%) and reports catch rate and clean false alarms. The lever that would work is
  a second independent witness, not a looser match: post-deadline.

## 4. Extended window (2–10 Dec)

The freeze moved from 5 Dec to 10 Dec, so one more MSI retune batch is affordable. Rules are
unchanged: collect detector changes, one batch, every reported number regenerated from it.

- [x] **Calibration screen cache.** The PELT change-point fit in `calibrate_site` is the whole
      cost regression noted at the foot of this file (0.214 → 0.324 ms per location-day). It
      depends only on the reference gaps, which every scenario on the same site and history
      repeats, so the screen is memoised on a digest of those values (not the site name, so a
      longer history refits). `_reference_screen()` in `src/detect/context_model.py`.
      *Checked here:* 5 clean sites, cached and uncached calibrated frames identical
      (`assert_frame_equal`), 0 screen mismatches; 5 sites × 20 calibrations 13.53 s → 4.79 s
      (135 → 48 ms per calibration, 2.8x). This is a timing probe on the laptop, not the
      reported cost: the README figure must come from the MSI batch.
- [x] **Re-measure the cost on the MSI.** The cache changes no decision, so no retune was needed.
      2 Dec, `python -m src.eval.run_benchmark --sweep`: **0.324 → 0.210 ms per location-day**,
      4.8 MB peak, wall clock 445 → 300 s (the pre-hardening wall clock). `check_results.py`
      prints `[OK] Benchmark matches the reference (9 rows, 17 columns)` and `benchmark_table.csv`
      was unchanged, so only the cost line in `summary.md` moved — exactly the expected effect.

- [x] **Shape window reaches the scored day.** The labeller capped its window at
      `anchor + span` (a multiple of seven days), so a long episode was fitted on data that
      ended before the evaluated day; a spy on `classify_shape` showed a 1 Apr drift judged on
      `2023-10-08..2024-03-31`. The window now always ends at the current day and the anchor is
      floored at `end - shape_lookback`. On the laptop probe the effect looked like none, so it
      was committed as a correctness fix; the MSI batch then showed it is also a win at the
      30-day tolerance: step attribution 0.881 to 0.958 and drift 0.114 to 0.425 on the unseen
      year (test group 0.800 to 0.870 and 0.050 to 0.240). At the alarm itself drift typing is
      still low (0.075 unseen), which is information-limited: at alarm+30 a 60-day 15% ramp has
      risen ~2 sigma, and the fit only flips to "drift" around 5 sigma (~day 48). Do not tune
      `shape_penalty` to force that number.
- [x] **Deleted data is evidence (new attack family).** A 60-day stretch with the target set to
      NaN produced **zero** alerts and p = 0.01, while a constant substitute was caught as
      `stuck`: every score is a difference, and a missing day has nothing to compare. `inject`
      gains `censor`; `replay.detect` gains a `missing_run` (default 10 days) signal scoring 2.0
      and a `missing` / `missing_start` output; the label is `censor`; the C5 start estimate uses
      the first missing day; the standard benchmark gains a 30-day censor family. Local probe:
      all three sites now alert with p = 1.00 and type `censor` for 51 of 61 days in the window.
- [x] **MSI batch for the new family.** Run 2 Dec 2026, `0b5b8ed`: 2,913 runs, table 11 rows ×
      17 columns. Censoring is caught in 100/100 test and 360/360 unseen runs, median delay 9
      days, F1 0.80 / 0.82, episode precision 0.90 / 1.00. Clean rows did not move (test 0.200,
      unseen 0.055 per location-year), so no site has a natural 10-day gap and `missing_run`
      stays at its documented default of 10 days. The only other movement is the one the
      shape-window fix predicted (attribution at +30 days) and the cost: 0.210 → 0.306 ms per
      location-day, 4.7 MB peak, 286 → 665 s of run time. Per-run medians say why: step 0.259 →
      0.537 and drift 0.213 → 0.522 ms/day, while replay (0.156 → 0.149) and clean (0.549 →
      0.512) did not change — the shape window now runs to the scored day on every attacked
      run. Kept: a year of daily data still costs under 250 ms, and the typing gain is large.
      README table, headline, `docs/REPRODUCE.md` §4-5, the console copy and the existing test
      count were updated with it; `scripts/verify_submission.py --tests` re-run after that.

## 5. Submission and housekeeping

- [x] MSI retune against the widened grids, then `python -m src.eval.run_benchmark --sweep`.
      30 Nov: tune, benchmark (300 s, 1,098 scenarios), red team and LORO from one session;
      system FA 0.033 per location-year.
- [x] Regenerate `results/`, the README results table, the four figures, LORO and red-team runs
      from that single session, and update the limitations wording for anything that moved.
      Moved: replay delay 5 → 2 days, replay precision 0.58 → 0.67, cost 0.285 → 0.214 ms per
      location-day; drift attribution fell 0.16 → 0.05 (test) and 0.14 → 0.07 (unseen year) and
      is now a stated limitation.
- [x] Refresh `docs/experiments/*.md` where a number changes. `red_team.md` §1-2 rewritten from
      the retuned run; `mirror_check.md` needed no re-measurement, since its numbers do not pass
      through `tuned.yaml`, but like `baselines.md`, `long_memory.md` and
      `context_model_variants.md` it carried escaped markdown (`\#`, `\*\*`, `&#x20;`) that rendered
      literally; all four are now clean. Its cross-reference quoted 92% for -8% steps, which is the
      -12% row of the sweep, corrected to the measured 84%. `context_model_variants.md` needed only its escaped markdown cleaned and
      one sentence refreshed from `results/per_scenario.csv`: the +2.7% adaptive step is now caught
      on day 94-221 at Abidjan, by day 65 at Lyon and by day 15 at the sunny sites (the old note
      said "Abidjan day 209, sunny sites day 1-9"). Its variant table was not re-measured.
- [x] **Replay detection vs copy length and sensor noise.** `results/replay_noise/`
      (committed from the MSI, `859e582`) sweeps copy length 3/5/7 days against noise
      0/0.5/1% on the 5 test locations, 3 seeds per cell, at benchmark start dates:
      3 d 80/20/20%, 5 d 100/40/40%, 7 d 100/93/87%, median delay 1-4 days, per_run.csv the
      per-run record. It agrees with the sweep's own `sweep_replay` rows within sampling
      (`results/per_scenario.csv`, n = 25 per cell: 3 d 88/28/28%, 7 d 100/96/96%): 12/15 vs
      22/25, 3/15 vs 7/25, 14/15 vs 24/25 caught, so the README's 88% / 28% / 96% stand and
      now point at a committed table. The first run (1 Dec) pinned the attack start to
      1 February and its 60/40% figures are superseded by this one. One clean alarm episode
      over 5 clean windows is above the quoted 0.033 per location-year, but on a single event
      that interval is roughly 0.005-0.65, so the 25-scenario clean cells remain the better
      estimate and the small sample does not establish a regression.
- [x] **The reproducibility reference was stale.** It held the 13 Nov table (13 columns); the
      current table has 17. Refreshed on the MSI from one fresh rerun (`c40d570`): the rerun was
      compared with the committed table by `scripts/check_results.py`, came out byte-identical to
      it (9 rows, 17 columns), and that fresh output replaced the old control. So the control is
      the rerun's own output, not a copy of the current table, and the check is not tautological.
      `scripts/verify_submission.py` now reports 5/5. Commands: `docs/REPRODUCE.md` §4.
- [x] Pitch deck and demo script — the 11 Dec deliverables are a working prototype and the pitch
      slides, not a report. The deck is built as 16 slides with every number traced to `results/`;
      the live segment is written up in `docs/DEMO.md` (three acts, exact commands, observed
      output, fallbacks). The deck is parked for a final read-through by the team.
- [x] The MSI batch and the wording that quotes it are committed: section 1 code in `facd6f1`,
      README / `docs/` / console copy in `57e2065`, regenerated outputs in `1108aa0`.
- [x] Refresh `results/baselines/` and `docs/experiments/baselines.md` with
      `python -m src.eval.run_baselines --budget 1.0` on the MSI. 30 Nov: VERITAS replay 2 days /
      F1 0.686, clean 0.200; the baseline rows moved too (z-score 44% → 17%, clean 1.8 → 1.2), so
      the whole table is regenerated and the "20-50 times faster" claim is now 10-50.
- [x] `docs/experiments/long_memory.md` rewritten in clean markdown; its adaptive per-day recall
      is now 0.65 from `results/summary.md` rather than the older 0.63. Its window-noise table and
      signal-to-noise figures were not regenerated, since they come from `scripts.measure_long_memory`
      on training data and the context model was not retrained.

## 6. Feature backlog (only if the freeze leaves room)

Extensions that raise the ceiling rather than close a listed limitation. The rules do not change:
anything reported comes from an MSI batch, and any detector change means one collected retune
plus regenerated tables. Nothing here is allowed to break a number that already has evidence.

- [x] **Tail-calibrated sigma: the one clean false alarm, and why it is not a threshold problem.**
      The single clean alarm in the frozen batch is alice_springs (verify 7-8 Dec 2024, quarantine
      9-20 Dec 2024). A laptop diagnostic reproduction (not a reported number) puts the entry on
      2024-12-09: gap = log(11.89 / 13.75) = -0.145 against sigma 0.0285, z = -5.09, step_score
      0.974. There is no data hole (0 missing days): the site's whole 2024-10..12 wet-season onset
      sits 10-25% below the model expectation (99 clean 2024 days with |gap| > 2 x the reference
      robust sd), and the reference window is far quieter (robust sd 0.016, under the 0.02 sigma
      floor), so the site's own calibration cannot see it coming. Clean z is heavy-tailed: pooled
      sd 1.60 and P(|z| > 3) = 4.3% against 0.27% for N(0,1), 12.8% at alice_springs. The median
      calibration (`c` sets the out-of-fold median |z| = 0.674) fixes the middle of the
      distribution, not the tail, so a real dry spell reads as 5-9 sigma. Fix direction: choose
      `c` (or the scale quantile) so the out-of-fold tail matches, roughly sigma x 2-2.5; a 12%
      step would still sit near z -3. Cost: sigma feeds gap, z and all four scores, so one
      collected MSI retune, a refreshed reference table and regenerated tables, with catch rate
      measured before and after. Knob in place, value not measured: `calibrate_site(...,
      sigma_tail_factor=f)` multiplies the calibrated sigma by f and divides z by f (gap and
      expected unchanged), default 1.0, read from `context_model.sigma_tail_factor` by the
      pipeline and the tuner. f alone is not enough for the 2024-12-09 day: at 2.5 it still sits
      at |z| 2.04, so the retune must choose f and the tail target together.
      **Measured on the MSI (4 Dec 2026, commit `5668068`, reverted in `61266f8`) and rejected.**
      f = 2.5 plus the collected retune tightened every tuned limit (`step.k` 1.0619 to 0.4248,
      `step.h` 30.0 to 12.0, `drift.L` 10.0 to 4.0, `replay.near_thr` 0.9 to 0.7; tuning's
      false-alarm target 1.9669 to 0.200 per location-year). Catch rate stayed 1.000 in all 11
      table rows, but the power on the attacks that matter went with the widening: the replay
      sweep fell 88% to 48% at a 3-day replay and 96% to 64% at 7 days with 0.5% and 1.0% noise
      (14 days and no noise held), test replay recall 0.703 to 0.501 and F1 0.686 to 0.544 (unseen
      year 0.690 to 0.506, 0.770 to 0.631), replay median delay 2 to 2.5 days (unseen 2 to 3),
      step attribution at +30 days 0.870 to 0.720 (unseen drift 0.425 to 0.397) and replay Brier
      0.0090 to 0.0128. The `reference` check then failed on 67 differences, so the run was
      reverted rather than promoted. Short replays are the system's headline claim, so f is not the
      lever: the next attempt is the calibration quantile (`c`), which needs its own collected
      retune. The red-team batch was not rerun at f = 2.5, so the clean alarm itself is still
      unmeasured — the rejection rests on the replay and attribution loss.
      Knob for the quantile route: `_fit_core(..., sigma_quantile=q)` matches quantile q of the
      out-of-fold |residual| / scale to the same quantile of |N(0, 1)| instead of the median, and
      `context_model.sigma_quantile` carries it. q = 0.5 is the shipped calibration bit for bit.
      **Measured on the MSI (9 Dec 2026, 20 features, q = 0.95, c = 2.244, +23% sigma) and rejected.**
      Test replay and censor false alarms fell to 0.000 (0.2442 and 0.2507), catch rate stayed 1.000
      in all 11 rows and every median delay held, but the clean row did not move (0.1996: the
      alice_springs episode survives), the unseen-year replay row rose 0.0031 to 0.0123, and
      adaptive_step recall slipped 0.650 to 0.637 with F1 0.788 to 0.778. The gain was replay
      precision 0.670 to 0.834, which the docs already attribute to alarm persistence rather than
      discrimination. The pre-registered bar (three false-alarm rows fall, unseen-year rows do not
      rise, three power numbers within 0.02) failed on two clauses, so the shipped value stays 0.5.
      Full numbers and the invalid-first-attempt note are in
      `docs/experiments/context_model_variants.md`.

- [x] **Detection floor: the smallest lie that can hide, per site.** The red team already
      bisects one shape into the largest-hidden envelope. Turn that into a stated capability
      boundary: per site, the minimum detectable lie as a function of shape (step, ramp, pulse,
      replay, censor) and duration, against the shipped detector, plus the cases where a lie is
      *not* detectable because the witness is not independent (downward at 8-25%, the
      coordinated edit at 100%). Pure measurement: no detector change, no retune, one batch of
      bisections. Done when `results/red_team/` carries a floor table and the README quotes it
      as the system's limit instead of an unlisted gap. `--floor` in `src/eval/red_team.py`
      implements it (step, ramp and pulse shapes; `floor.csv`, `floor.md`); measured on the
      MSI on 3 Dec 2026, and quoted in the README and section 5 of
      `docs/experiments/red_team.md`.

- [ ] **A second protected variable, witnessed by something with memory.** Today the protected
      series is irradiance only. `GWETTOP` is downloaded and excluded on purpose (it reflects
      past rain, not today's sky), which makes it a nearly independent witness for
      `PRECTOTCORR`: a 30-day rain lie leaves soil wetness behind. It shows the pipeline is
      not one-variable detection and adds a witness with a different failure mode, which is
      exactly what the downward case lacks (section 3). Cost: new attack family, a second
      series through `src/attacks/`, `src/eval/scenarios.py` and the metrics, then one batch,
      so it can change the README tables and figures. Do not start it without MSI time.
      **Fitting it as a context feature was measured and rejected (7 Dec 2026).** Two MSI batches
      (sigma_quantile 0.95 then 0.5) moved the false alarms between years instead of removing
      them: at 0.5, unseen-year false alarms per location-year went 0.000 to 0.218 (step), 0.003
      to 0.139 (replay) and 0.055 to 0.111 (none) while 2024 test false alarms fell to 0.000, and
      the 180-day detection floor did not move. It stays excluded from the feature layer; the
      witness route above is unaffected. Numbers in
      `docs/experiments/context_model_variants.md`.

- [x] **Per-detector blame and a counterfactual "why".** When the alarm fires, the console
      should answer which witness moved (neighbour context, clear-sky ceiling, replay, deletion,
      cloud consistency) with a contribution breakdown, and what the honest series would have
      looked like (best unmodified trajectory and residual). The lab has per-day scores; this
      is the step from scores to audit evidence, and it is the strongest live demo. Done when
      the console shows both, the contributions are additive and honest (ablation, not a guess),
      and no reported metric moves. Shipped 3 Dec: `src/respond/blame.py` (rules evidence
      `-log(1-p_i)` and the LR logit contributions, both exact; the rebuild error is printed and
      tested, and a forced day is named as the fusion floor), the counterfactual (one median
      level shift over the alarm window, its residual in sigma), `python -m src.respond.blame`,
      the `/api/explain` fields `evidence` / `share` / `attribution` / `counterfactual`, and both
      in the lab console. 10 tests. No detector re-runs, so no reported number moves.

- [ ] **Attacker co-evolution: search, not just bisection.** The greedy week-by-week
      attacker (section 3) fixes one bias schedule. Upgrade it to a search over shape and
      timing against the shipped detector, run in rounds, and report the attacker's best hidden
      bias-days per round. The curve is the result: where hardening stops helping is where the
      architecture, not the tuning, is the limit. Cost: experiment and a half, no retune unless
      it forces a detector change.

- [ ] **Decisions from a false-alarm budget, not a threshold.** The frozen trust cut answers
      "why 0.75?" Replace the decision layer with a sequential test whose stopping rule comes
      from a stated budget (for example 0.05 false episodes per location-year), and report the
      achieved rate. Same detector scores. Cost: a day and it re-presents every alarm-adjacent
      number, so only if the team is prepared to regenerate the tables again.

## Already done (30 Nov 2026, laptop)

- Sensor-class floor, its red-team sensitivity sweep and the bias-day metric (section 1);
  `results/red_team/tolerance_sensitivity.csv` emitted.
- Multi-scale replay, span attribution and episode precision (section 1).

- 327/327 tests pass after the sensor-class and bias-day additions; 318/318 passed after relaxing
  the wall-clock smoke bound in `test_quick_benchmark_on_synthetic` to 120 s (it measured laptop
  speed, not correctness).
- Production build of `web/` succeeds; all six routes return 200 from `next start`, logos served
  as `image/png`, `Team QUEEN · IEEE ISSATM SB` present in the rendered HTML.

## Already done (1 Dec 2026, MSI)

- Re-ran the whole batch after the section 2 detector upgrades (calibration hardening, clear-day
  gated step test, long-horizon bias). Every benchmark, LORO, baseline and red-team number
  reproduced the 30 Nov tables digit for digit, so no results text moved. `config/tuned.yaml`
  changed only by the writer's canonical block order, the added `long_bias.phi`, and the dropped
  `clear_day_gate`, which belongs to `settings.yaml` and stays `false` there.
- Cost did move: 0.214 → 0.324 ms per location-day, 4.7 → 4.8 MB peak. `calibrate_site` now
  screens its reference window with a `ruptures` PELT fit, once per call. A/B on one 731-day
  clean frame, each side timed three times and medianed: 0.057 ms/day at `3a26e12`, 0.081 with
  the screen, i.e. +24 ms per fit. That 1.4x ratio is the same one the 0.214 → 0.324 batch shows
  (1.5x), as does the wall clock (300 → 445 s), so the screen is the whole regression. Reported
  rather than optimised: a year of daily data still costs under 120 ms. Caching the screen per
  site would remove most of it if it ever matters — 2 Dec: memoised on the reference gaps, back to
  0.210 ms per location-day and 300 s wall clock, with every decision unchanged (section 4).

## Already done (3 Dec 2026, MSI)

- Detection floor measured (`--floor` with `--down --sensor-classes GRIDDED CIMC_A CIMC_B
  --coordinated`): 4,927 detector runs, 278 s; `results/red_team/floor.csv`, `floor.md`.
  At 180 days a constant step is caught from 0.1% (alice_springs, pergamino) to 2.4%
  (abidjan), a ramp from 0.1% to 4.7%, and a 3-day pulse only from 7.0% (kairouan) to 35.0%
  (abidjan) — at alice_springs and lyon it stayed hidden at the 50% cap. That cell is the
  fused score, not a coding slip: a 50% three-day pulse at alice_springs peaks at
  `p_compromise` 0.26 (trust 0.74, action `deweight`), and an alarm is `verify` or
  `quarantine` (laptop probe: diagnostic, not citable).
- The batch reproduces. Rerunning it rewrote all six committed red-team tables,
  `summary.md` and the two plots, and `git status` showed only the two new floor files, so
  the 30 Nov / 1 Dec numbers are reproducible from `7c4712c`, not just archived.
- The red-team console now names the coordinated aggregate it prints (median and mean; the
  same value printed as 77.4% before) and shows a cap cell as `>50%` instead of NaN. No
  artefact changes.
- `scripts/verify_submission.py` now requires `results/red_team/floor.csv` and `floor.md`
  (27 artefacts), so the version that ships cannot claim a floor without its table.

## Already done (3 Dec 2026, laptop)

- Per-detector blame and the counterfactual `why` (section above): `src/respond/blame.py`,
  `tests/test_blame.py` (10 tests), the CLI, the `/api/explain` fields and the lab console.
  Two demo facts fell out of it, both worth saying out loud: the witness that fires need not
  be the shape that gets named (a 12% step at kairouan alarms on the physics check, 99% of the
  evidence, while the fit still labels it `step`), and the counterfactual is quiet for a
  sensor-only lie but not for a ramp or a moved context. The laptop probe agrees with the
  API on the same run (`p 0.503`, rebuild error 0.0e+00).
