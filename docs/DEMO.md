# Demo run-of-show (2–3 minutes)

The live segment of the pitch. Three acts, each one command, no typing on stage. Practise once on
the presentation machine and leave the terminal scrolled so the interesting lines are visible.

**Before you start (5 minutes early).**

    python scripts/verify_submission.py          # everything the demo rests on
    python scripts/demo.py --fast                # warms the model into the page cache

It should print 6 PASS (the reference control was refreshed from a fresh rerun on 2 Dec). If it
reports `FAIL provenance`, do not present the integrity act — say so instead of showing a
failure; every other check is about the repository, not the live run.

## Act 1 — the attack is invisible in the numbers (about 60 s)

    python scripts/demo.py --fast

A 12% step is injected into riyadh from 2024-05-01. The table shows observed, expected, the gap,
trust and the action, day by day. Point at, in this order:

1. the `+13.5%` gap lines after the start — the observed series still looks like weather;
2. `trust 0.00` and `quarantine` — the decision flips, and the pipeline was never told when the
   attack began;
3. the summary line: **detected 1 day after the attack began**, type `step`.

Say the honest version: this is a clean gridded site at a 12% step. Abidjan, a cloudy tropical
site, takes a median of about six weeks for the same attack, and that number is in the deck.

Expected last line: `Detected on 2024-05-02: 1 day(s) after the attack began; type 'step'`.

## Act 2 — the signature layer, and why it is not enough (about 30 s)

The same command ends with the tamper demo: one byte of a logged file is changed on a temporary
copy, and verification fails at that record.

Expected line: `CAUGHT at record 184: file changed since it was recorded (sha256 mismatch)`.

Then make the point that carries the pitch: a *compromised but valid* sensor would sign its false
values, and the signature would pass. That is why Act 1 exists. The gateway cases show the same
distinction:

    python -m src.trust.gateway --demo

## Act 3 — the console (about 60 s, two screens)

    cd web
    npm run dev          # console and API on http://127.0.0.1:3000

Show three pages, in this order, and do not scroll further than needed:

| Page | What to point at |
|---|---|
| Attack lab | choose `kairouan`, `step`, 12%: the same run as Act 1, but interactive, with every detector score and a per-day explanation; click the first flagged day for the blame |
| Live replay | press play: the run is revealed day by day and the alert appears when quarantine starts |
| Integrity | the signed log, "Verify chain", then the tamper demo in the browser |

On the first flagged day, read the answer out loud instead of describing it: **Physics checks,
99% of the evidence, p rebuilt 0.503 with error 0.0e+00, one +10.6% level shift, honest reading
24.16 of 26.72 MJ/m²/day, residual 1.4σ - "a sensor-only lie"**. Then the honest line: the fit
labelled this `step`, and the physics check is what fired. The shape fit names the attack, the
blame names the witness; two questions, both answered, and the shares rebuild p exactly rather
than ranking the scores.

## If something fails

- No console: the terminal acts are enough; show `results/summary.md` instead of the benchmark page.
- No data or model: `scripts/demo.py` falls back to synthetic data and says so on screen; it still
  shows a detection and the tamper result.
- Slow laptop: `--fast` removes the pause; the run itself is about a second.

## What not to do

- Do not run `python scripts/run_all.py` on stage: it downloads and retunes.
- Do not open `config/tuned.yaml` and defend a threshold; show the measured envelope in the deck.
- Do not claim the coordinated-context case is solved. It is measured, and it is a stated boundary.
