# Dataset evaluation: what was measured and what it changed

Dataset (`scripts/fetch_dataset.py`, gitignored, re-downloadable):
200 real frontal-ish portraits from randomuser.me (128×128, one person
each) and 30 picsum landscapes with no people. Runtime harness:
`scripts/evaluate_dataset.py`. Numbers below are from runs on this
machine with the product defaults unless stated otherwise.

## Detector recall and false positives (portraits assume exactly one face)

| Configuration | any-face recall | exactly one | missed of 200 |
| --- | --- | --- | --- |
| native 128, score 0.9 (old default) | 93.5% | 93.5% | 13 |
| upscaled 256, score 0.9 | 98.5% | 98.5% | 3 |
| upscaled 512, score 0.9 | 98.5% | 98.5% | 3 |
| native 128, score 0.8 | 99.0% | 99.0% | 2 |
| **native 128, score 0.7 (new default)** | **100%** | **100%** | **0** |
| native 128, score 0.5 | 100% | 100% | 0 |
| native 128, score 0.3 | 100% | 97.0% | 0 (3% multiple) |
| upscaled 256, score 0.7 | 100% | 99.0% | 0 (1 multiple) |

False faces over the 30 landscapes: score 0.9 → 0, **0.7 → 0**, 0.5 → 1,
0.3 → 11.

Decisions from this table:

- **Default score threshold 0.9 → 0.7.** Recall on the target population
  goes from 93.5% to 100% with no observed false-positive cost at 0.7;
  0.5 already buys a false face and 0.3 is clearly worse. A missed face
  on a valid portrait is the expensive error here, so the threshold sits
  at the knee, not at the vendor default.
- **No `min_dimension` upscale.** Upscaling helped at the old threshold
  (98.5%) but at 0.7 it adds nothing except CPU cost and one multiple
  detection. Tested, measured, rejected.

## Distributions on frontal portraits (n=200 at the new threshold)

- Roll: median 1.2°, p95 3.5°, max 6.0°. The ±15° roll threshold has a
  wide safety margin; every tilt failure on this set comes from pitch.
- Pitch: median 6.2°, p90 20.6°, max 32°. The nose-vs-eye-centre proxy
  conflates head pitch with camera height and casual look-downs.
  **Change:** `TiltCheck` now takes a separate `pitch_max_angle`
  (defaults to `max_angle`, so the default profile is unchanged).
  Operators seeing pitch-driven rejections can relax pitch alone —
  e.g. `TiltCheck(max_angle=15, pitch_max_angle=25)` — without touching
  the proven roll threshold. The shipped profiles keep 15°/15°: casual
  portraits are not document photos, and loosening the default on this
  evidence alone would be tuning to the wrong population.
- Centering: 61% of these casual portraits fail the document thresholds.
  That is framing, not estimator error (see the shift sweep below), so
  the thresholds are unchanged.

## Sweeps with known ground truth (25 portraits, native resolution)

- **Shift:** injecting ±15% / ±30% horizontal shifts is detected in
  23–25 of 25 cases, and the measured offset tracks the injected one
  (median ≈28–33% at 15% injected, ≈58–63% at 30% — i.e. twice the
  fraction, as the half-width normalisation implies). At zero injected
  shift, 14/25 still fail centering because the base photos are not
  centred. The estimator is accurate; the population is casual.
- **Blur:** native portraits median Laplacian ≈1020 (0/25 rejected at
  threshold 100); Gaussian σ=1 → median 83 (15/25 rejected); σ=2 →
  median 13.5 (25/25 rejected). The threshold sits between "native
  sharp" and "σ=1 blur", which is where a document-photo gate wants to
  be. **Unchanged.** Caveat measured the hard way: upscaling a 128px
  source to 256px drops the same photo to ≈53 — the metric assumes
  native-resolution input, and the check's docstring now says so.
- **Rotation:** on tight 128px crops, rotating ±25–30° pushes the face
  partly out of frame and landmark quality collapses (roll MAE grows to
  ~25° at ±30°, several faces stop being found). On a roomier 512px
  portrait the same ±25° rotation is measured cleanly (roll −23.2°,
  detected). Treat the tight-crop sweep as a lower bound, not as
  estimator accuracy.

## What did not change, deliberately

Default-profile thresholds (30% white, ±10%/±25% centering, ±15° tilt),
the white-background definition, and all `code` strings. The dataset
justifies the detector threshold and a new pitch parameter; it does not
justify re-tuning document rules on casual portraits.

Reproduce:

```bash
uv run python scripts/fetch_dataset.py
uv run python scripts/evaluate_dataset.py          # tables as JSON
uv run pytest -q -m integration                    # recall/FP regression tests
```
