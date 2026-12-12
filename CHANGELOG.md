# Changelog

All notable changes to photo-checker. Versions are ordered newest first.

<!--
  The format is Keep a Changelog. Each entry says what changed and why it
  was worth changing.

  The traps do not go here. They go in AGENTS.md, because the changelog is
  read by the people who use the software and the traps are read by whoever
  works on the code next.
-->

## [Unreleased]

### Added

- Plugin system for checks: a registry resolves checks by name, by import
  path (`module:Class`), or by the `photo_checker.checks` entry-point group.
  The four original validators are now checks (`background`, `face`,
  `centering`, `tilt`) under their original names, order and thresholds.
- Three new built-in checks: `image_size`, `face_size`, `sharpness`.
- A stricter `document` profile built from the seven checks.
- `collect_all` pipeline mode: run every runnable check, fill in all
  measurements, list every failure in `failures` (fail-fast stays default).
- JSON/TOML configuration files and CLI overrides (`--profile`, `--check`,
  `--exclude-check`, `--mode`, `--config`), batch runs over directories,
  a `--format text` human-readable verdict, and `--list-checks`.
- Exit codes: 0 passed, 1 check failed, 2 run failed (`--exit-zero`
  restores the legacy behaviour).
- Test suite: unit tests plus integration tests over real downloaded
  photographs (`scripts/fetch_test_images.py`), and a real CI workflow.
- Batch session reuse (`analyze_many`): one pipeline and detector serve a
  whole directory instead of being rebuilt per file, with optional bounded
  parallelism (`--jobs`, per-thread detectors).
- Detector score threshold default 0.9 → 0.7, measured on a 200-portrait
  dataset (recall 93.5% → 100%, zero false faces on 30 landscapes at 0.7;
  `docs/evaluation.md`). Upscaling small inputs was evaluated and rejected.
- `TiltCheck` gained a separate `pitch_max_angle` parameter (defaults to
  `max_angle`): on frontal portraits roll is tight (max ≈6°) while the
  pitch proxy is noisy (p90 ≈21°), so pitch can now be relaxed alone.
- Detector input cap (`max_dimension`, default 1280, `--max-dimension`):
  large frames are shrunk before YuNet and coordinates mapped back, so
  detector cost no longer depends on the photograph's megapixels.
  `scripts/benchmark.py` and `docs/performance.md` hold the measurements
  (including where a lower cap starts losing tiny faces).
- An installable package: `pip install photo-checker` now provides the
  `photo_checker` package and the `photo-checker` console command.
  `photo.py` remains as a compatibility shim.

### Changed

- The YuNet model is downloaded lazily (on first face detection, not at
  construction), atomically, into the user cache, with the notice on
  stderr — stdout carries only JSON. Checks without a face check never
  construct the detector. The download now comes from the project's public
  bucket (`photo-checker-models`) with GitHub as fallback, verified against
  a pinned sha256; `PHOTO_CHECKER_MODEL_URL`/`PHOTO_CHECKER_MODEL_SHA256`
  point it at an internal mirror for offline sites.
- `faces_count` is the real number of detected faces, also for
  `multiple_faces`.
- A check that needs a face placed before the face check is now a
  configuration error instead of a silent pass; a crashing check becomes
  a `check_error` failure.
- The annotated failure image preserves the photograph's aspect ratio
  (letterbox instead of stretching), adds the face box, the centering
  tolerance rectangle for the configured thresholds, and a banner with
  the failure code and message.
- `metadata` gains `face_area_percent`, `sharpness_laplacian`,
  `duration_ms` and a free-form `extra` dict for plugins.

## 0.1.0 — 2026

### Added

- The first release. What it does, in one paragraph, and what a user can
  do with it that they could not do before.
