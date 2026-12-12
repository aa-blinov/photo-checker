# -*- coding: utf-8 -*-
"""Устойчивость на слабом CPU и к похожим задачам: свипы по реальному фото.

Интеграционные тесты (нужны скачанные фотографии): поворот, размытие и
масштаб реального портрета; одинаковость вердиктов при уменьшении входа
детектора до 640px и при параллельной пачке. Ожидания — измеренные
свойства (монотонность резкости, коды при повороте ±25°), а не допущения.
"""

from pathlib import Path

import cv2
import pytest

from photo_checker import PhotoAnalyzer
from photo_checker.config import AnalyzerConfig, CheckSpec, DetectorConfig

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "real"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (FIXTURES / "portrait_white.jpg").exists(),
        reason="реальные фотографии не скачаны: uv run python scripts/fetch_test_images.py",
    ),
]


def analyzer_with(check_names, **detector_kwargs):
    config = AnalyzerConfig(
        checks=[CheckSpec(name=n) for n in check_names],
        detector=DetectorConfig(**detector_kwargs),
    )
    config.debug.enabled = False
    return PhotoAnalyzer(config=config)


def load(name):
    image = cv2.imread(str(FIXTURES / name))
    assert image is not None
    return image


def rotated(image, degrees):
    center = (image.shape[1] / 2, image.shape[0] / 2)
    matrix = cv2.getRotationMatrix2D(center, degrees, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def test_rotation_sweep_tilt_codes():
    analyzer = analyzer_with(["face", "centering", "tilt"])
    base = load("portrait_white.jpg")
    assert analyzer.analyze_image(base).success
    for degrees in (-25, 25):
        result = analyzer.analyze_image(rotated(base, degrees))
        assert result.code in ("tilt_left", "tilt_right"), (degrees, result.code)
    for degrees in (-10, 10):
        result = analyzer.analyze_image(rotated(base, degrees))
        assert not (result.code or "").startswith("tilt_"), (degrees, result.code)


def test_blur_sweep_sharpness_monotonic():
    analyzer = analyzer_with(["sharpness"])
    base = load("portrait_white.jpg")
    values = []
    for sigma in (0, 1, 2, 4, 8):
        image = base if sigma == 0 else cv2.GaussianBlur(base, (0, 0), sigma)
        result = analyzer.analyze_image(image)
        values.append(result.metadata.sharpness_laplacian)
    assert all(a > b for a, b in zip(values, values[1:])), values


def test_scale_sweep_face_found_at_all_sizes():
    # База — нативное крупное фото: вниз по масштабу лицо обязано находиться.
    # (Апскейл 128px-оригинала в 1024 детектор честно не берёт — это каша,
    # а не масштабный тест.)
    analyzer = analyzer_with(["face"])
    base = load("obama.jpg")
    for width in (240, 480, 960):
        height = round(base.shape[0] * width / base.shape[1])
        image = cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA)
        result = analyzer.analyze_image(image)
        assert result.success, (width, result.code)


def test_downscaled_detector_keeps_face_verdicts():
    # Сравнение именно по проверке лица: в fail_fast-профиле тёмный фон
    # маскирует детектор, и сравнение кодов ничего не докажет.
    files = sorted(FIXTURES.glob("*.jpg"))
    full = analyzer_with(["face"], max_dimension=None)
    capped = analyzer_with(["face"], max_dimension=1280)
    for path in files:
        assert full.analyze_path(path).code == capped.analyze_path(path).code, path.name


def test_tiny_faces_survive_640_but_count_drops():
    # Измерено при пороге 0.7: групповое фото на 640 всё ещё multiple_faces,
    # но число найденных лиц падает (16 против 180 без потолка).
    # Вердикт для задачи проверки не меняется, счёт мелких лиц — да.
    capped = analyzer_with(["face"], max_dimension=640)
    full = analyzer_with(["face"], max_dimension=None)
    capped_result = capped.analyze_path(FIXTURES / "group_wiki.jpg")
    full_result = full.analyze_path(FIXTURES / "group_wiki.jpg")
    assert capped_result.code == "multiple_faces"
    assert 2 <= capped_result.metadata.faces_count < full_result.metadata.faces_count


def test_batch_jobs_keep_verdicts_and_order():
    files = sorted(FIXTURES.glob("*.jpg"))
    analyzer = analyzer_with(["background", "face", "centering", "tilt"])
    serial = analyzer.analyze_many(files, jobs=1)
    parallel = analyzer.analyze_many(files, jobs=2)
    assert [(r.code, r.metadata.faces_count) for r in serial] == [
        (r.code, r.metadata.faces_count) for r in parallel
    ]
