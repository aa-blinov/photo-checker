#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Оценка надёжности на скачанном датасете (scripts/fetch_dataset.py).

Часть A: полнота детектора на 200 портретах (в кадре по одному лицу) для
разных размера входа и score_threshold; ложные лица на 30 пейзажах.
Часть B: распределения roll/pitch/центрирования на найденных лицах.
Часть C: свипы с известной разметкой — поворот (угол известен),
сдвиг (смещение известно), размытие (сигма известна): чувствительность
проверок и ошибка оценок.

    uv run python scripts/evaluate_dataset.py [--json]
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from photo_checker import PhotoAnalyzer
from photo_checker.config import AnalyzerConfig, CheckSpec
from photo_checker.detectors import YuNetFaceDetector
from photo_checker.models import ImageSize

DATASET = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "dataset"


def load_all(folder):
    return [(p.name, cv2.imread(str(p))) for p in sorted(folder.glob("*.jpg"))]


def count_faces(detector, image):
    size = ImageSize(width_px=image.shape[1], height_px=image.shape[0])
    return len(detector.detect_all(image, size))


def recall_block(images, detector):
    found = exact = multiple = 0
    for _name, image in images:
        n = count_faces(detector, image)
        found += n >= 1
        exact += n == 1
        multiple += n > 1
    total = len(images)
    return {
        "any_face_recall": round(found / total, 3),
        "exactly_one": round(exact / total, 3),
        "multiple": round(multiple / total, 3),
        "missed": total - found,
    }


def percentiles(values):
    if not values:
        return {}
    values = sorted(values)

    def pct(p):
        return round(values[min(len(values) - 1, int(p / 100 * len(values)))], 2)

    return {
        "p50": pct(50),
        "p90": pct(90),
        "p95": pct(95),
        "max": round(max(values), 2),
        "mean_abs": round(statistics.fmean(abs(v) for v in values), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--sweep-portraits", type=int, default=25)
    args = parser.parse_args()

    portraits = load_all(DATASET / "randomuser")
    landscapes = load_all(DATASET / "landscapes")
    if len(portraits) < 200 or len(landscapes) < 30:
        print("Датасет не скачан: scripts/fetch_dataset.py", file=sys.stderr)
        return 2

    report = {}

    # --- A: recall по размеру входа и порогу ---
    recall = {}
    for label, target in (("native128", None), ("upscale256", 256), ("upscale512", 512)):
        detector = YuNetFaceDetector(score_threshold=0.9, max_dimension=None)
        if target is None:
            recall[label] = recall_block(portraits, detector)
        else:
            resized = [
                (name, cv2.resize(img, (target, target), interpolation=cv2.INTER_LINEAR))
                for name, img in portraits
            ]
            recall[label] = recall_block(resized, detector)
    for threshold in (0.8, 0.7, 0.5, 0.3):
        detector = YuNetFaceDetector(score_threshold=threshold, max_dimension=None)
        recall[f"native128_score{threshold}"] = recall_block(portraits, detector)
    detector = YuNetFaceDetector(score_threshold=0.7, max_dimension=None)
    resized256 = [
        (name, cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR))
        for name, img in portraits
    ]
    recall["upscale256_score0.7"] = recall_block(resized256, detector)
    report["portrait_recall"] = recall

    fp = {}
    for threshold in (0.9, 0.7, 0.5, 0.3):
        detector = YuNetFaceDetector(score_threshold=threshold, max_dimension=None)
        total_faces = sum(count_faces(detector, img) for _n, img in landscapes)
        fp[str(threshold)] = total_faces
    report["landscape_false_faces_total"] = fp

    # --- B: распределения на родном размере через проверки ---
    # collect_all обязателен: в fail_fast наклон не измеряется, если
    # центрирование уже отказало, и распределения оказываются усечены.
    config = AnalyzerConfig(
        checks=[CheckSpec(name=n) for n in ("face", "centering", "tilt")], mode="collect_all"
    )
    config.debug.enabled = False
    analyzer = PhotoAnalyzer(config=config)
    rolls, pitches, ch, cv_ = [], [], [], []
    centering_fails = tilt_fails = 0
    for _name, image in portraits:
        result = analyzer.analyze_image(image)
        meta = result.metadata
        if meta.eye_angle_degrees is not None:
            rolls.append(meta.eye_angle_degrees)
            pitches.append(meta.pitch_angle_degrees)
            ch.append(meta.centering_horizontal_percent)
            cv_.append(meta.centering_vertical_percent)
            codes = [f.code for f in (result.failures or [])]
            centering_fails += any(c.startswith("centering_") for c in codes)
            tilt_fails += any(c.startswith("tilt_") for c in codes)
    report["distributions"] = {
        "n_with_face": len(rolls),
        "roll_abs": percentiles([abs(v) for v in rolls]),
        "pitch_abs": percentiles([abs(v) for v in pitches]),
        "pitch_signed_mean": round(statistics.fmean(pitches), 2) if pitches else None,
        "roll_signed_mean": round(statistics.fmean(rolls), 2) if rolls else None,
        "centering_h": percentiles(ch),
        "centering_v": percentiles(cv_),
        "centering_fail_rate": round(centering_fails / max(1, len(rolls)), 3),
        "tilt_fail_rate": round(tilt_fails / max(1, len(rolls)), 3),
    }

    # --- C: свипы с известной разметкой на подмножестве ---
    # Базы — нативные 128px кадры: апскейл в свипах мылит изображение
    # и занижает и детект, и резкость (замерено отдельно).
    base_detector = YuNetFaceDetector(max_dimension=None)
    bases = []
    for name, image in portraits:
        if len(bases) >= args.sweep_portraits:
            break
        if count_faces(base_detector, image) == 1:
            bases.append((name, image))

    rotation = {}
    for degrees in (-30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30):
        errors = []
        detected = 0
        for _name, image in bases:
            matrix = cv2.getRotationMatrix2D((64, 64), degrees, 1.0)
            rotated = cv2.warpAffine(
                image,
                matrix,
                (128, 128),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            result = analyzer.analyze_image(rotated)
            if result.metadata.eye_angle_degrees is not None:
                # warpAffine(+угол) = против часовой: крен глаз растёт со знаком минус.
                errors.append(abs(result.metadata.eye_angle_degrees + degrees))
                codes = [f.code for f in (result.failures or [])]
                detected += any(c.startswith("tilt_") for c in codes)
        rotation[str(degrees)] = {
            "roll_mae_degrees": round(statistics.fmean(errors), 2) if errors else None,
            "tilt_detected": detected,
            "n": len(errors),
        }
    report["rotation_sweep"] = rotation

    shifts = {}
    for fraction in (-0.3, -0.15, 0.0, 0.15, 0.3):
        detected = 0
        measured = []
        for _name, image in bases:
            matrix = cv2.getRotationMatrix2D((64, 64), 0, 1.0)
            matrix[0, 2] += fraction * 128
            shifted = cv2.warpAffine(
                image,
                matrix,
                (128, 128),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            result = analyzer.analyze_image(shifted)
            if result.metadata.centering_horizontal_percent is not None:
                measured.append(result.metadata.centering_horizontal_percent)
                codes = [f.code for f in (result.failures or [])]
                detected += any(c.startswith("centering_") for c in codes)
        shifts[str(fraction)] = {
            "detected": detected,
            "n": len(measured),
            "median_centering_h_percent": round(statistics.median(measured), 1)
            if measured
            else None,
        }
    report["shift_sweep"] = shifts

    blur = {}
    sharp_config = AnalyzerConfig(
        checks=[CheckSpec(name="sharpness", params={"min_sharpness": 100.0})]
    )
    sharp_config.debug.enabled = False
    sharp_analyzer = PhotoAnalyzer(config=sharp_config)
    for sigma in (0, 1, 2, 4, 8):
        values = []
        rejected = 0
        for _name, image in bases:
            blurred = image if sigma == 0 else cv2.GaussianBlur(image, (0, 0), sigma)
            result = sharp_analyzer.analyze_image(blurred)
            values.append(result.metadata.sharpness_laplacian)
            rejected += result.code == "image_too_blurry"
        blur[str(sigma)] = {
            "median_sharpness": round(statistics.median(values), 1),
            "rejected_at_100": rejected,
            "n": len(values),
        }
    report["blur_sweep"] = blur

    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
