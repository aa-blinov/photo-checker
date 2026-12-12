# -*- coding: utf-8 -*-
"""Интеграция на реальных фотографиях (scripts/fetch_test_images.py).

Тесты помечены ``integration`` и пропускаются, если фотографии не
скачаны. Ожидания выведены из фактических замеров детектора YuNet
на этих снимках, а не из предположений: одно лицо там, где оно есть,
несколько — на групповом фото, tilt_* — после поворота и т.д.
"""

from pathlib import Path

import pytest

from photo_checker import PhotoAnalyzer
from photo_checker.config import AnalyzerConfig, CheckSpec

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "real"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (FIXTURES / "portrait_white.jpg").exists(),
        reason="реальные фотографии не скачаны: uv run python scripts/fetch_test_images.py",
    ),
]


def analyze(name, config=None):
    analyzer = PhotoAnalyzer(
        FIXTURES / name,
        config=config or AnalyzerConfig(),
        write_debug=False,
    )
    return analyzer.analyze()


def face_only():
    return AnalyzerConfig(checks=[CheckSpec(name="face")])


def test_white_portrait_passes_default_profile():
    result = analyze("portrait_white.jpg")
    assert result.success, result.model_dump(exclude_unset=True)
    assert result.metadata.faces_count == 1
    assert result.metadata.background_white_ratio_percent >= 30.0


def test_dark_background_codes():
    assert analyze("ru_men32.jpg").code == "background_not_white"
    assert analyze("obama.jpg").code == "background_not_white"


def test_obama_has_exactly_one_face():
    result = analyze("obama.jpg", face_only())
    assert result.success
    assert result.metadata.faces_count == 1


def test_centering_left_real_portrait():
    result = analyze("ru_women44.jpg")
    assert result.code == "centering_left"
    assert result.metadata.centering_horizontal_percent > 10.0


def test_shifted_variant_centering_right():
    assert analyze("portrait_shifted.jpg").code == "centering_right"


def test_rotated_variant_tilt():
    result = analyze("portrait_tilted.jpg")
    assert result.code in ("tilt_left", "tilt_right")
    assert abs(result.metadata.eye_angle_degrees) > 15.0


def test_no_face_landscape():
    result = analyze("landscape.jpg", face_only())
    assert result.code == "face_not_recognized"
    assert result.metadata.faces_count == 0


def test_group_photo_multiple_faces():
    result = analyze("group_wiki.jpg", face_only())
    assert result.code == "multiple_faces"
    assert result.metadata.faces_count >= 2


def test_tiled_portrait_multiple_faces():
    result = analyze("portrait_pair.jpg")
    assert result.code == "multiple_faces"
    assert result.metadata.faces_count == 2


def test_document_profile_rejects_small_image():
    result = analyze("portrait_small.jpg", AnalyzerConfig(profile="document"))
    assert result.code == "image_too_small"


def test_sharpness_distinguishes_blur():
    sharp = analyze(
        "portrait_white.jpg",
        AnalyzerConfig(checks=[CheckSpec(name="sharpness", params={"min_sharpness": 5.0})]),
    )
    blurred = analyze(
        "portrait_blurred.jpg",
        AnalyzerConfig(checks=[CheckSpec(name="sharpness", params={"min_sharpness": 5.0})]),
    )
    assert sharp.success
    assert blurred.code == "image_too_blurry"
    assert blurred.metadata.sharpness_laplacian < sharp.metadata.sharpness_laplacian


def test_collect_all_reports_more_than_first_failure():
    result = analyze("obama.jpg", AnalyzerConfig(mode="collect_all"))
    codes = [f.code for f in result.failures]
    assert "background_not_white" in codes
    assert len(codes) >= 2
    # Измерения после первой неудачи тоже заполнены — старая цепочка их не давала.
    assert result.metadata.faces_count == 1


def test_all_fixtures_produce_valid_results():
    for path in sorted(FIXTURES.glob("*.jpg")):
        result = analyze(path.name)
        dumped = result.model_dump(mode="json", exclude_unset=True)
        assert isinstance(dumped["success"], bool)
        assert "metadata" in dumped
        if not dumped["success"]:
            assert dumped["code"]
