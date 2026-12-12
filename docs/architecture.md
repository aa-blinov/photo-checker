# Architecture

How photo-checker is put together. The implementation lives in the
`photo_checker` package; `photo.py` at the repository root is a
compatibility shim that re-exports the old module-level API.

## The shape

| Module | What it is responsible for |
| --- | --- |
| `photo_checker/models.py` | `ImageSize`, `Metadata`, `Result`, `CheckFailure`, `FaceData`, `PhotoContext`. The context is what checks share inside one run; `Metadata.extra` is the free-form dict plugins write measurements into. |
| `photo_checker/detectors.py` | `IFaceDetector` (`detect` / `detect_all`) and `YuNetFaceDetector`. The YuNet constructor downloads nothing; the model is fetched lazily into the user cache on first use, atomically, with the notice on stderr. |
| `photo_checker/checks.py` | The built-in checks: `background`, `face`, `image_size`, `face_size`, `centering`, `tilt`, `sharpness`. Each returns `None` or a `CheckFailure`. Old names (`BackgroundValidator`, …) are aliases. |
| `photo_checker/registry.py` | `CheckRegistry`: name → factory. Registration by decorator, by import path (`module:Class`), or by the `photo_checker.checks` entry-point group of an installed package. |
| `photo_checker/pipeline.py` | `ValidationPipeline`: dependency validation at construction, then `fail_fast` or `collect_all` execution. |
| `photo_checker/config.py` | `AnalyzerConfig`, the `default` and `document` profiles, JSON/TOML loading. |
| `photo_checker/visualizer.py` | Draws the failure onto a copy of the photo, letterboxed to preserve aspect ratio. |
| `photo_checker/analyzer.py` | `PhotoAnalyzer`: loads the file (or an array), builds the pipeline from explicit checks / validators / config, runs it, writes the annotated image on failure. The detector is built lazily. |
| `photo_checker/cli.py` | Argument parsing, batch expansion, output formats, exit codes. The only module that prints results. |

## The data flow

```
photo-checker <path> [<path> ...]
  PhotoAnalyzer.analyze()
    cv2.imread -> PhotoContext
    ValidationPipeline.execute(context)
      checks in order, each filling context.metadata / context.extra
    DebugVisualizer     only when a check failed
  JSON (or text) on stdout; exit 0 pass / 1 check failed / 2 run failure
```

## Decisions worth knowing about

### A check returns a CheckFailure or None

`validate(context)` returns `None` to pass and a `CheckFailure(code,
text)` to fail. For compatibility the pipeline also accepts the old style
— a check returning a whole `Result` — and turns it into a failure.
The old silent-pass trap is closed twice: checks that need a face fail
with `face_not_recognized` when there is none, and the pipeline refuses
at construction to place a `requires_face` check before the check that
finds the face.

### The pipeline has two modes

`fail_fast` is the original behaviour: stop at the first failure, and the
result carries only the measurements taken before it. `collect_all` runs
everything that can run (face-dependent checks are skipped and named in
`metadata.extra.skipped_checks` when no face was found), fills in all
measurements, and returns every failure in `Result.failures`;
`code`/`text` still name the first one. In both modes a check that raises
becomes a `check_error` failure instead of crashing the run.

### Checks are plugins, resolved through a registry

Profiles are lists of specs (`{"name": ..., "params": {...}}`); an
explicit `checks` list in config replaces the profile entirely. Specs
resolve through `CheckRegistry.create`, which also accepts import paths,
so an external check needs no registration code in this repository.
Built-in checks are additionally declared as entry points of this
distribution, which is exactly the mechanism external packages use.
Registration is idempotent for the same class and refuses a *different*
class under an occupied name.

### The detector sits behind an interface, and counts

`IFaceDetector.detect_all` returns every face found. The old
implementation raised `ValueError` on multiple faces and the check caught
it, losing the count; now `faces_count` is the real number. The YuNet
implementation caches one `cv2.FaceDetectorYN` per image size and takes
`score_threshold` / `nms_threshold` / `top_k` parameters. Model lookup
order: explicit path, `$PHOTO_CHECKER_YUNET_MODEL`, a model file in the
working directory (legacy), then the user cache where downloads land.

### Thresholds are arguments, defaults are the product

The four original defaults (30% white, ±10%/±25% centering, ±15°) are
unchanged and are the `default` profile. Stricter rules live in the
`document` profile or in per-check parameters. Changing a default
changes which photographs pass, so that stays an owner's decision.

### The annotated image preserves the photograph

The old visualizer stretched the photo into a square frame. The new one
letterboxes: the photo is scaled (never distorted) onto a dark canvas,
then the face box, landmarks with white outlines, the eye line, the nose
ring, the centre cross, the centering tolerance rectangle and a banner
with the failure code are drawn. The tolerance rectangle follows the
configured centering thresholds when a centering check is in the
pipeline. Banner text uses a system font with Cyrillic when one is
available and degrades to the ASCII code alone otherwise.

### Exit codes are part of the interface

0 — all passed; 1 — a check failed; 2 — the run failed (missing file,
bad config, unknown check). `--exit-zero` restores the legacy always-0
behaviour. stdout carries only the result (one JSON object for one file,
an array for several); notices and configuration errors go to stderr.

## Boundaries

- Detectors know about OpenCV and the model file; nothing about checks.
- Checks know about `PhotoContext` and their own measurements; a check
  never calls another check.
- The registry knows names and factories; it never runs a check.
- The pipeline knows order, dependencies and modes; it knows nothing
  about what a check measures.
- The visualizer draws; it does not decide.
- The analyzer is the only class that knows files, detectors, checks and
  the visualizer together.
- The CLI is the only place that prints.
