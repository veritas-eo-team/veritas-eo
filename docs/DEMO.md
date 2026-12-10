# Demo walkthrough (2–3 minutes)

A short tour that shows the whole chain: a 12% step, the signature layer, and the console. Each
act is one command, so nothing is typed live.

**Before you start.**

    python scripts/verify_submission.py          # everything the demo rests on
    python scripts/demo.py --fast                # warms the model into the page cache

It should print 6 PASS. If it reports `FAIL provenance`, skip the integrity act and say so —
every other check describes the repository, not the live run.

## Act 1 — the attack is invisible in the numbers (about 60 s)

    python scripts/demo.py --fast

A 12% step is injected into riyadh from 2024-05-01. The table shows observed, expected, the gap,
trust and the action, day by day. Three things to notice, in order:

1. the `+13.5%` gap lines after the start — the observed series still looks like weather;
2. `trust 0.00` and `quarantine` — the decision flips, and the pipeline was never told when the
   attack began;
3. the summary line: **detected 1 day after the attack began**, type `step`.

The honest comparison: this is a clean gridded site at a 12% step. Abidjan, a cloudy tropical
site, takes a median of about six weeks for the same attack (`results/summary.md`).

Expected last line: `Detected on 2024-05-02: 1 day(s) after the attack began; type 'step'`.

## Act 2 — the signature layer, and why it is not enough (about 30 s)

The same command ends with the tamper demo: one byte of a logged file is changed on a temporary
copy, and verification fails at that record.

Expected line: `CAUGHT at record 184: file changed since it was recorded (sha256 mismatch)`.

The point that matters: a *compromised but valid* sensor would sign its false values, and the
signature would pass. That is why Act 1 exists. The gateway cases show the same distinction:

    python -m src.trust.gateway --demo

## Act 3 — the console (about 60 s, two screens)

    cd web
    npm run dev          # console and API on http://127.0.0.1:3000

Three pages, in this order:

| Page | What to show |
|---|---|
| Attack lab | choose `kairouan`, `step`, 12%: the same run as Act 1, but interactive, with every detector score and a per-day explanation; click the first flagged day for the blame |
| Live replay | press play: the run is revealed day by day and the alert appears when quarantine starts |
| Integrity | the signed log, "Verify chain", then the tamper demo in the browser |

On the first flagged day, read the answer out instead of describing it: **Physics checks, 99% of
the evidence, p rebuilt 0.503 with error 0.0e+00, one +10.6% level shift, honest reading 24.16 of
26.72 MJ/m²/day, residual 1.4σ - "a sensor-only lie"**. Then the honest line: the fit labelled
this `step`, and the physics check is what fired. The shape fit names the attack, the blame names
the witness; two questions, both answered, and the shares rebuild p exactly rather than ranking
the scores.

## If something fails

- No console: the terminal acts are enough; show `results/summary.md` instead of the benchmark page.
- No data or model: `scripts/demo.py` falls back to synthetic data and says so on screen; it still
  shows a detection and the tamper result.
- Slow machine: `--fast` removes the pause; the run itself is about a second.

## Pitfalls

- Do not run `python scripts/run_all.py` during a demo: it downloads data and retunes.
- Do not defend a threshold; show the measured envelope in `results/red_team/` instead.
- Do not claim the coordinated-context case is solved. It is measured, and it is a stated boundary.
