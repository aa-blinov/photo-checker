# -*- coding: utf-8 -*-
"""Конфигурация: профили, JSON/TOML, явный список проверок."""

import pytest

from photo_checker.config import PROFILES, AnalyzerConfig, CheckSpec, DetectorConfig, load_config
from photo_checker.registry import ConfigurationError


def test_default_profile_preserves_legacy_order_and_names():
    config = AnalyzerConfig()
    assert [s.name for s in config.check_specs()] == ["background", "face", "centering", "tilt"]


def test_document_profile_has_extra_checks():
    names = [s["name"] for s in PROFILES["document"]]
    assert names[0] == "image_size"
    assert "face_size" in names and "sharpness" in names


def test_unknown_profile_rejected():
    with pytest.raises(ConfigurationError, match="профил"):
        AnalyzerConfig(profile="nope").check_specs()


def test_string_spec_normalized():
    config = AnalyzerConfig(checks=["background"])
    assert config.check_specs()[0] == CheckSpec(name="background")


def test_disabled_check_filtered_out():
    config = AnalyzerConfig(
        checks=[CheckSpec(name="background"), CheckSpec(name="tilt", enabled=False)]
    )
    assert [s.name for s in config.check_specs()] == ["background"]


def test_load_json_config(tmp_path):
    path = tmp_path / "photo.json"
    path.write_text(
        '{"profile": "document", "mode": "collect_all",'
        ' "checks": [{"name": "background", "params": {"min_white_ratio": 0.5}}]}',
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.mode == "collect_all"
    assert config.checks[0].params["min_white_ratio"] == 0.5


def test_load_toml_config(tmp_path):
    path = tmp_path / "photo.toml"
    path.write_text(
        'profile = "default"\nmode = "collect_all"\n\n[[checks]]\nname = "background"\n',
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.mode == "collect_all"
    assert [s.name for s in config.check_specs()] == ["background"]


def test_load_missing_config(tmp_path):
    with pytest.raises(ConfigurationError):
        load_config(tmp_path / "missing.json")


def test_build_checks_with_params():
    config = AnalyzerConfig(checks=[CheckSpec(name="background", params={"min_white_ratio": 0.7})])
    checks = config.build_checks()
    assert checks[0].min_white_ratio == 0.7


def test_detector_config_reaches_face_check():
    config = AnalyzerConfig(detector=DetectorConfig(model_path="custom.onnx", score_threshold=0.5))
    face_check = [c for c in config.build_checks() if c.name == "face"][0]
    assert str(face_check.detector.model_path).endswith("custom.onnx")
    assert face_check.detector.score_threshold == 0.5
    assert face_check.detector.max_dimension == 1280  # дефолт конфига доходит до детектора


def test_build_checks_unknown_name():
    config = AnalyzerConfig(checks=[CheckSpec(name="no_such_check")])
    with pytest.raises(ConfigurationError):
        config.build_checks()
