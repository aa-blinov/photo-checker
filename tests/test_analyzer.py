# -*- coding: utf-8 -*-
"""Фасад PhotoAnalyzer: ленивый детектор, загрузка, debug."""

import cv2
from conftest import FakeDetector, make_face, make_image

from photo_checker import PhotoAnalyzer
from photo_checker.checks import BackgroundCheck, BackgroundValidator
from photo_checker.config import AnalyzerConfig


def write_photo(tmp_path, name="photo.jpg", value=255):
    path = tmp_path / name
    assert cv2.imwrite(str(path), make_image(value=value))
    return path


def test_missing_file_is_load_error(tmp_path):
    analyzer = PhotoAnalyzer(tmp_path / "nope.jpg", checks=[BackgroundCheck()])
    result = analyzer.analyze()
    assert result.success is False
    assert result.code == "load_error"


def test_custom_checks_do_not_construct_detector(tmp_path, monkeypatch):
    def exploding_detector(*args, **kwargs):
        raise AssertionError("YuNetFaceDetector не должна создаваться")

    monkeypatch.setattr("photo_checker.analyzer.YuNetFaceDetector", exploding_detector)
    analyzer = PhotoAnalyzer(write_photo(tmp_path), checks=[BackgroundCheck()])
    assert analyzer._detector is None
    result = analyzer.analyze()
    assert result.success


def test_legacy_signature_with_validators(tmp_path):
    path = write_photo(tmp_path, value=0)
    analyzer = PhotoAnalyzer(
        path,
        detector=FakeDetector([make_face()]),
        validators=[BackgroundValidator()],
    )
    result = analyzer.analyze()
    assert result.code == "background_not_white"


def test_analyze_image_with_fake_detector():
    config = AnalyzerConfig()
    config.debug.enabled = False
    analyzer = PhotoAnalyzer(detector=FakeDetector([make_face()]), config=config)
    result = analyzer.analyze_image(make_image())
    assert result.success
    assert result.metadata.faces_count == 1
    assert result.metadata.duration_ms is not None


def test_debug_image_written_on_failure(tmp_path):
    analyzer = PhotoAnalyzer(
        write_photo(tmp_path, value=0),
        config=AnalyzerConfig(),
        checks=[BackgroundCheck()],
        output_dir=tmp_path / "out",
    )
    result = analyzer.analyze()
    assert not result.success
    assert result.debug_image_path
    assert cv2.imread(result.debug_image_path) is not None


def test_analyze_many_serial_order(tmp_path):
    analyzer = PhotoAnalyzer(checks=[BackgroundCheck()], write_debug=False)
    paths = [
        write_photo(tmp_path, "white.jpg", value=255),
        write_photo(tmp_path, "black.jpg", value=0),
        write_photo(tmp_path, "also_white.jpg", value=255),
    ]
    results = analyzer.analyze_many(paths)
    assert [r.success for r in results] == [True, False, True]
    assert results[1].code == "background_not_white"


def test_analyze_many_jobs_falls_back_for_explicit_checks(tmp_path):
    # Явные проверки/детектор между потоками не разделяются: jobs>1 молча
    # не должен ломать результат, пачка идёт последовательно.
    analyzer = PhotoAnalyzer(checks=[BackgroundCheck()], write_debug=False)
    paths = [write_photo(tmp_path, "a.jpg"), write_photo(tmp_path, "b.jpg", value=0)]
    results = analyzer.analyze_many(paths, jobs=2)
    assert [r.success for r in results] == [True, False]


def test_detector_prepare_scales_and_reports_factor():
    from photo_checker.detectors import YuNetFaceDetector
    from photo_checker.models import ImageSize

    detector = YuNetFaceDetector(model_path="unused.onnx", max_dimension=200)
    image = make_image(width=800, height=400)
    prepared, size, scale = detector._prepare(image, ImageSize(width_px=800, height_px=400))
    assert prepared.shape[:2] == (100, 200)
    assert (size.width_px, size.height_px) == (200, 100)
    assert scale == 0.25


def test_no_debug_when_disabled(tmp_path):
    analyzer = PhotoAnalyzer(
        write_photo(tmp_path, value=0),
        checks=[BackgroundCheck()],
        write_debug=False,
        output_dir=tmp_path / "out",
    )
    result = analyzer.analyze()
    assert not result.success
    assert result.debug_image_path is None
