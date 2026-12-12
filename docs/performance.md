# Performance and weak CPUs

Where the time goes on a typical run, in order:

1. **JPEG decode** (`cv2.imread`) — unavoidable, grows with megapixels.
2. **YuNet face detection** — the only expensive step once the image is
   large; its cost grows with the *detector input* size.
3. **Background measurement** — one HSV conversion over the full frame.
4. Everything else (landmark geometry, JSON) — negligible.
   The annotated image is the exception: skip it in batches with
   `--no-debug` when nobody will look at the pictures.

## What the architecture does about it

- **One session per batch.** `PhotoAnalyzer.analyze_many()` builds the
  pipeline and the detector once and reuses them for every file; the CLI
  uses it for whole directories. (The previous CLI built a fresh analyzer
  — fresh detector object, fresh pipeline — per photograph.)
- **Capped detector input.** `DetectorConfig.max_dimension` (default
  **1280**) shrinks large frames before YuNet and maps the box and
  landmarks back to original coordinates, so measurements are unchanged
  while detector cost stops depending on the photograph's megapixels.
  A 12-megapixel phone photo costs the same detector time as a 1280px one.
- **Bounded parallelism.** `--jobs N` (default 1) processes a batch in N
  worker threads. Each worker owns its detector — a shared
  `cv2.FaceDetectorYN` across threads is not safe — and OpenCV's internal
  thread pool is capped at 1 per worker so total contention stays ≈ N.
  Explicitly supplied checks/detectors are never shared across threads:
  such analyzers fall back to serial execution.
- **Fail-fast by default.** A dark background never reaches the detector.

## Measured

Dev machine, 16 logical CPUs, best of 3 runs, `scripts/benchmark.py`.
Two sets: the 12 committed fixtures (`tests/fixtures/real`, ≤1920px) and
a large variant set (3200px-wide copies). Verdict differences are counted
against the uncapped single-threaded run in the default profile.

Fixtures (12 photos):

| max_dimension | jobs | best total | ms/photo | verdict diffs |
| --- | --- | --- | --- | --- |
| none | 1 | 0.203 s | 16.9 | 0 |
| 1280 | 1 | 0.176 s | 14.7 | 0 |
| 640 | 1 | 0.145 s | 12.1 | 0 |
| 1280 | 2 | 0.129 s | 10.8 | 0 |
| 640 | 2 | 0.125 s | 10.4 | 0 |
| 640 | 4 | 0.099 s | 8.2 | 0 |

Large set (5 photos at 3200px):

| max_dimension | jobs | best total | ms/photo | verdict diffs |
| --- | --- | --- | --- | --- |
| none | 1 | 0.180 s | 36.1 | 0 |
| 1280 | 1 | 0.168 s | 33.6 | 0 |
| 640 | 1 | 0.175 s | 35.0 | 0 |
| 640 | 4 | 0.112 s | 22.4 | 0 |

With OpenCV restricted to one thread (closer to a weak CPU), the large
set drops from 71 ms/photo uncapped to **44 ms/photo at the 1280 cap** —
the cap is what buys predictability there, not raw desktop speed.

Reproduce:

```bash
uv run python scripts/fetch_test_images.py
uv run python scripts/benchmark.py --repeat 3
uv run python scripts/benchmark.py --dir path/to/large/photos --repeat 3
```

## The honest limitation

Capping trades away tiny faces — the count drops before the verdict does.
Face-only runs over the group photograph (1920px wide, well over a hundred
small faces) at the current 0.7 score threshold:

| max_dimension | faces found |
| --- | --- |
| none | 180 |
| 1280 (default) | 156 |
| 1024 | 124 |
| 800 | 61 |
| 640 | 16 |

Every row still verdicts `multiple_faces`, so for the portrait task the
cap is safe; the loss is in *counting* small faces accurately. (At the
old 0.9 threshold the same table was 38 / 5 / 0 / 0 / 0 — the threshold
change in `docs/evaluation.md` is what makes 640 survivable at all.)
For crowd-like frames where the count itself matters, pass
`--max-dimension 0`. 1280 stays the default: it keeps 156 of 180 faces
here and bounds detector cost on weak CPUs.

## Recipe for a weak CPU

```bash
photo-checker --jobs 1 --no-debug --mode fail_fast dir-with-photos
# 2 jobs if the machine truly has ≥2 idle cores; never more than cores.
# Detector cap (1280) and score threshold stay at defaults.
```

Expect roughly one core-second per few dozen ordinary portraits; the
detector cap keeps a 12 MP phone photo from becoming a multi-second
outlier. Memory stays bounded: images are processed and released one at
a time per worker, results stream out as one JSON array at the end.

Offline sites: pre-seed the model cache from the public bucket and the
first run needs no network at all.

```bash
mkdir -p ~/.cache/photo-checker
curl -o ~/.cache/photo-checker/face_detection_yunet_2023mar.onnx \
  https://f003.backblazeb2.com/file/photo-checker-models/face_detection_yunet_2023mar.onnx
```

The download path in code verifies the pinned sha256
(`detectors._MODEL_SHA256`) and falls back from the bucket to GitHub;
`PHOTO_CHECKER_MODEL_URL` overrides the source for internal mirrors.
