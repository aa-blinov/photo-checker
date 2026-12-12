# AGENTS.md — agent context for `photo-checker`

An installable Python package (`photo_checker`) plus a CLI that checks a
portrait photograph against pluggable rules and prints the verdict as JSON.
Checks are plugins resolved through a registry. Tests: unit tests and
integration tests over real downloaded photographs.

This file is what you need to work on the project without reading all of it.

## Run / build / test

```bash
uv sync --extra dev                              # install runtime + dev deps
uv run photo-checker <photo>                     # check one photo (also: uv run photo.py <photo>)
uv run pytest -q -m "not integration"            # unit tests
uv run python scripts/fetch_test_images.py       # download real photos into tests/fixtures/real/
uv run pytest -q                                 # unit + integration over downloaded photos
uv run ruff check photo_checker photo.py tests scripts examples
uv run python -m build                           # wheel + sdist
```

Python 3.10 or newer. Runtime dependencies: opencv-python, numpy, pydantic,
Pillow, and tomli on Python < 3.11 (tomllib is stdlib from 3.11).

## Where things live

| Path | What it holds |
| --- | --- |
| `photo_checker/` | The package: `models`, `detectors`, `checks`, `registry`, `pipeline`, `config`, `analyzer`, `visualizer`, `cli`. |
| `photo.py` | Compatibility shim re-exporting the old module API; runs the same CLI. Kept so `uv run photo.py <photo>` and old imports keep working. |
| `examples/custom_check.py` | A complete external check plugin (mean brightness). |
| `scripts/fetch_test_images.py` | Downloads real test photos (Wikimedia, randomuser.me, picsum) into `tests/fixtures/real/` (gitignored) and derives rotated/shifted/blurred/tiled variants. |
| `tests/` | Unit tests (`test_checks`, `test_pipeline_plugins`, `test_config`, `test_analyzer`, `test_cli`, `test_visualizer`) and integration tests over the downloaded photos (`test_real_images`, marked `integration`, skipped when fixtures are absent). |
| `faces/img/border_black.png` | Optional reference frame for the annotated image. Not in the repository; the visualizer works without it. |
| the YuNet model | Downloaded on first face detection into `~/.cache/photo-checker/` from the public bucket `photo-checker-models` (Backblaze B2, `f003.backblazeb2.com/file/photo-checker-models/face_detection_yunet_2023mar.onnx`), GitHub opencv_zoo as fallback, verified against the pinned sha256 in `detectors.py`. Overrides: `$PHOTO_CHECKER_YUNET_MODEL` (path), `$PHOTO_CHECKER_MODEL_URL` + `$PHOTO_CHECKER_MODEL_SHA256` (mirror). A model file in the working directory also wins when present. |

## Traps

- **Exit codes are 0/1/2 now.** 0 = all passed, 1 = a check failed,
  2 = the run failed. `--exit-zero` restores the legacy always-0. A CI
  step must not assume the old behaviour when the flag is absent.
- **stdout carries only the result.** The model download notice goes to
  stderr. JSON is printed with `ensure_ascii=True` so it survives any
  console encoding. JSONL-style piping of a single file is one object;
  several files produce one array.
- **The default profile is the contract.** `default` = background, face,
  centering, tilt with the original thresholds (30% white, ±10%/±25%,
  ±15°) in the original order, `fail_fast`. Changing a default changes
  which photographs pass: that is an owner decision, not a refactor.
  Stricter behaviour belongs in the `document` profile or in parameters.
- **`code` strings are the public interface**: `background_not_white`,
  `face_not_recognized`, `multiple_faces`, `centering_*`, `tilt_*`,
  `load_error`, plus `image_too_small`, `image_too_large`, `face_too_small`,
  `face_too_large`, `image_too_blurry`, `check_error`, `too_dark` (example
  plugin). `text` beside them is a Russian message and may be translated.
- **Dependencies are validated at pipeline construction.** A check with
  `requires_face=True` before any `provides_face` check raises
  `ConfigurationError`. Checks also fail (not silently pass) when called
  directly on a context without a face or without an image.
- **Metadata still only carries what was measured**, but in `collect_all`
  mode that is everything measurable; skipped face-dependent checks are
  named in `metadata.extra.skipped_checks`. Every metadata field is
  optional to a consumer; `exclude_unset=True` is load-bearing.
- **A plugin that raises becomes `check_error`**, it does not crash the
  run. Duplicate registry names with a different class are rejected;
  re-registering the same class (built-ins are also entry points) is fine.
- **The detector is lazy.** `YuNetFaceDetector()` constructs nothing and
  downloads nothing; the download happens on first `detect`, atomically
  (`.onnx.part` then rename) into the user cache. `PhotoAnalyzer` only
  builds a detector when the selected checks need one — verify with
  `test_custom_checks_do_not_construct_detector` before touching `__init__`.
- **The annotated image is letterboxed, not stretched.** Canvas = border
  file size when `faces/img/border_black.png` exists, else the photo size
  capped at 1600 px. Banner text needs a Cyrillic system font; without one
  only the ASCII code is drawn (the old tofu-boxes bug).
- **Integration expectations are measured, not guessed.** If a detector or
  OpenCV upgrade flips an integration test, re-measure with the fetch
  script's photos before changing the assertion, and say so in the commit.
- **Detector input is capped at 1280px by default** (`max_dimension`,
  coordinates mapped back) and the score threshold defaults to **0.7**
  (measured on the 200-portrait dataset: recall 93.5% → 100%, zero false
  faces on 30 landscapes; see `docs/evaluation.md`). Lower caps lose tiny
  faces on the group fixture count-wise (180 → 156 at 1280 → 16 at 640,
  verdict `multiple_faces` preserved at the 0.7 threshold). Do not change
  these defaults without re-running `scripts/evaluate_dataset.py` and a
  face-only benchmark — default-profile verdict diffs mask face loss
  behind `background_not_white`. `--jobs > 1` gives each thread its own
  analyzer/detector and caps OpenCV at 1 thread; explicit checks/detectors
  always run serially in batches.
- **Identifiers are English, comments and docstrings are Russian.** Keep
  one language per layer. New imports that are not stdlib need a dependency
  in `pyproject.toml` and a lock update; the CI also runs ruff.

## Where the product truth lives

`PRODUCT.md` holds it. Read it before changing the behaviour of the module,
and write the change there when the behaviour changes.
