# photo-checker

Check a portrait photograph against pluggable rules and get the verdict as
JSON: the background is white, exactly one face is found, the nose is near
the middle, and the head is not tilted. When a rule fails, the run also
writes an annotated copy of the photo — face box, landmarks, eye line,
centre target and the failure banner — so a rejection can be looked at
instead of guessed at.

Checks are plugins. The four original rules are the `default` profile;
a stricter `document` profile adds image size, face size and sharpness.
You can pick checks by name on the command line, reorder or retune them in
a JSON/TOML config file, drop in your own check class, or publish it as an
entry-point plugin. Nothing else changes: the JSON verdict, the `code`
strings and the default thresholds are the original ones.

[![CI](https://github.com/aa-blinov/photo-checker/actions/workflows/ci.yml/badge.svg)](https://github.com/aa-blinov/photo-checker/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Quick start

```bash
pip install photo-checker        # or: uv sync, in a checkout
photo-checker path/to/photo.jpg
```

Python 3.10 or newer. In a checkout:

```bash
uv sync
uv run photo-checker path/to/photo.jpg
uv run photo.py path/to/photo.jpg   # legacy entry point, same CLI
```

The first run downloads the YuNet face detector (232 KB) into your user
cache (`~/.cache/photo-checker/`); the notice goes to stderr, so stdout
always carries nothing but the result. The download comes from the project's
public bucket (`photo-checker-models` on Backblaze B2) with the GitHub
opencv_zoo copy as fallback, and the file is verified against a pinned
sha256 before use. Set `PHOTO_CHECKER_YUNET_MODEL` to use a model file of
your own, `PHOTO_CHECKER_MODEL_URL` to point at a mirror (e.g. an internal
one for offline sites), or `--model` on the command line.

A photo that passes every rule:

```json
{
  "success": true,
  "metadata": {
    "image_size": {"width_px": 512, "height_px": 512},
    "background_white_ratio_percent": 33.0,
    "faces_count": 1,
    "centering_horizontal_percent": 3.3,
    "centering_vertical_percent": 10.7,
    "eye_angle_degrees": -0.62,
    "pitch_angle_degrees": -3.43,
    "duration_ms": 34.6
  }
}
```

A photo that fails has a stable machine-readable `code`, a Russian `text`
message, the measurements taken before the failure, every failure found
(in the default mode there is exactly one), and the path to the annotated
image:

```json
{
  "success": false,
  "code": "background_not_white",
  "text": "Фон не белый",
  "metadata": {
    "image_size": {"width_px": 640, "height_px": 640},
    "background_white_ratio_percent": 0.0,
    "duration_ms": 12.3
  },
  "debug_image_path": "outputs/cn_dark.jpg",
  "failures": [{"code": "background_not_white", "text": "Фон не белый", "check": "background"}]
}
```

## Exit codes and output formats

| Exit code | Meaning |
| --- | --- |
| `0` | every photograph passed |
| `1` | at least one photograph failed a check |
| `2` | the run itself failed: missing file, bad config, unknown check |

`--exit-zero` restores the old behaviour (always `0`). With several files
the JSON payload is an array; with one file it is a single object, as
before. `--format text` prints one human line per photo instead:

```
OK   portrait.jpg  [white=33.0%, faces=1, centering=(3.3%, 10.7%), roll=-0.62° pitch=-3.43°]
FAIL tilted.jpg  [tilt_right] Голова наклонена вправо
     annotated: outputs/cn_tilted.jpg
```

Directories are accepted as arguments (add `--recursive` to walk them);
only image files inside are processed. A batch reuses one analyzer session
for all files; `--jobs N` parallelizes it (each worker gets its own
detector), and `--max-dimension PX` caps the detector input size — 1280 by
default, which keeps verdicts on portraits while bounding detector cost on
weak CPUs. Details and measurements: [docs/performance.md](docs/performance.md).

## What it does

Run `photo-checker --list-checks` for the live list. Built-in checks:

| Name | What it measures | Default threshold | Failure codes |
| --- | --- | --- | --- |
| `background` | share of near-white, low-saturation pixels | at least 30% | `background_not_white` |
| `face` | YuNet finds exactly one face | exactly 1 | `face_not_recognized`, `multiple_faces` |
| `centering` | nose landmark vs. frame centre | ±10% horizontal, ±25% vertical | `centering_left/right/up/down` |
| `tilt` | eye-line roll and nose pitch | ±15° | `tilt_left/right/up/down` |
| `image_size` | frame dimensions | at least 300×300 px | `image_too_small`, `image_too_large` |
| `face_size` | face box height vs. frame height | 15%–95% | `face_too_small`, `face_too_large` |
| `sharpness` | Laplacian variance | at least 100 | `image_too_blurry` |

The first four rows are the original rules with the original defaults;
the last three appear only in the `document` profile (or when you ask for
them by name). The `code` strings are the public contract and never
change; `text` is a message and may be translated.

### Profiles and modes

- `--profile default` — the four original checks, original order.
- `--profile document` — stricter set for ID-style photos: minimum
  400×400 px, over 50% white background, face at least 25% of the frame
  height, sharpness at least 100, plus the original centering/tilt.
- `--mode fail_fast` (default) — stop at the first failure; `metadata`
  carries only what was measured before it.
- `--mode collect_all` — run every check that can run, fill in all
  measurements, and list every failure in `failures`. Checks that need a
  face are skipped (and named in `metadata.extra.skipped_checks`) when no
  face was found.

## Writing your own check (plugin)

A check is a class with a `name`, a `description`, optional `requires_face`
/ `provides_face` flags, and a `validate(context)` method that returns
`None` to pass or a `CheckFailure(code, text)` to fail. Measurements go to
`context.metadata` fields or to the free-form `context.set_extra(key,
value)` dict, which lands in `metadata.extra`. See
[`examples/custom_check.py`](examples/custom_check.py) for a complete,
runnable example (mean brightness).

Three ways to plug it in:

1. **Config file** — name the class by import path:

   ```json
   {"checks": [
     {"name": "background"},
     {"name": "face"},
     {"name": "examples.custom_check:PhotographerCheck", "params": {"min_brightness": 100}}
   ]}
   ```

2. **Library code** — pass instances (or a detector of your own) to
   `PhotoAnalyzer(checks=[...])`. The detector is created lazily: custom
   checks without a face check never touch YuNet.

3. **Entry point** — declare your check in your own package:

   ```toml
   [project.entry-points."photo_checker.checks"]
   photographer = "my_package.checks:PhotographerCheck"
   ```

   It is discovered automatically and shows up in `--list-checks`.

The pipeline validates dependencies at construction: a check with
`requires_face=True` placed before any face-producing check is a
configuration error, not a silent pass. A plugin that raises is reported
as a `check_error` failure instead of crashing the run.

## Configuration file

`--config photo.json` (or `.toml`, same structure) sets the profile, the
mode, an explicit check list with per-check parameters, the detector and
the debug output:

```json
{
  "profile": "document",
  "mode": "collect_all",
  "checks": [
    {"name": "background", "params": {"min_white_ratio": 0.5}},
    {"name": "face"},
    {"name": "centering", "params": {"horizontal_threshold": 0.15}},
    {"name": "tilt", "params": {"max_angle": 20}}
  ],
  "detector": {"score_threshold": 0.85},
  "debug": {"enabled": true, "output_dir": "annotated"}
}
```

Command-line options (`--profile`, `--check`, `--exclude-check`,
`--mode`, `--no-debug`, `--output-dir`, `--model`, `--score-threshold`)
override the file. `--check background,face` runs exactly those checks, in
that order.

## Library use

```python
from photo_checker import PhotoAnalyzer, AnalyzerConfig

# defaults
result = PhotoAnalyzer("photo.jpg").analyze()

# profile + collect everything you can measure
result = PhotoAnalyzer("photo.jpg", config=AnalyzerConfig(profile="document", mode="collect_all")).analyze()

# your own rule set (old `validators=` spelling still works)
from photo_checker import BackgroundCheck, FaceDetectionCheck, CenteringCheck
result = PhotoAnalyzer("photo.jpg", checks=[BackgroundCheck(), FaceDetectionCheck(), CenteringCheck()]).analyze()
```

`PhotoAnalyzer.analyze_image(image)` accepts an already decoded BGR array.

## Development

```bash
uv sync --extra dev
uv run pytest -q -m "not integration"   # unit tests
uv run python scripts/fetch_test_images.py   # download real photos + derived variants
uv run pytest -q                        # everything, incl. real-photo integration
uv run ruff check photo_checker photo.py tests scripts examples
python -m build                         # wheel + sdist
```

The integration tests run against real downloaded photographs (Wikimedia
Commons portraits and a group photo, randomuser.me portraits, a picsum
landscape) plus deterministic variants derived from them — rotated,
shifted, blurred, tiled. The pictures live in `tests/fixtures/real/`,
are gitignored, and are fetched by the script above.

| Path | What it holds |
| --- | --- |
| `photo_checker/` | The package: models, detector, registry, checks, pipeline, config, analyzer, visualizer, CLI. |
| `photo.py` | Compatibility shim: re-exports the old module API and runs the same CLI. |
| `examples/custom_check.py` | A complete external check plugin. |
| `scripts/fetch_test_images.py` | Downloads the real test photographs and builds the derived variants. |
| `tests/` | Unit tests plus integration tests over the real photographs. |

## License

MIT, © Alexander Blinov. See [LICENSE](LICENSE).

Test photographs are downloaded at test time from their sources and are
not redistributed by this repository; see `scripts/fetch_test_images.py`
for sources and terms.
