# -*- coding: utf-8 -*-
"""Пайплайн, реестр плагинов, зависимости и режимы работы."""

import pytest
from conftest import FakeDetector, make_context, make_face, make_image

from photo_checker.checks import BackgroundCheck, CenteringCheck, FaceDetectionCheck, ICheck
from photo_checker.models import CheckFailure, Result
from photo_checker.pipeline import ValidationPipeline
from photo_checker.registry import CheckRegistry, ConfigurationError, register_check


class SpyCheck(ICheck):
    """Проверка-наблюдатель: считает вызовы, возвращает заданный код."""

    name = "spy"
    description = "test spy"

    def __init__(self, label="spy", code=None):
        self.name = label
        self._code = code
        self.calls = 0

    def validate(self, context):
        self.calls += 1
        if self._code:
            return CheckFailure(code=self._code, text=f"failed {self._code}")
        return None


class TestModes:
    def test_fail_fast_stops_at_first_failure(self):
        first, second = SpyCheck("a", "fail_a"), SpyCheck("b", "fail_b")
        pipeline = ValidationPipeline([first, second])
        result = pipeline.execute(make_context())
        assert result.code == "fail_a"
        assert second.calls == 0
        assert [f.code for f in result.failures] == ["fail_a"]

    def test_collect_all_gathers_every_failure(self):
        pipeline = ValidationPipeline(
            [SpyCheck("a", "fail_a"), SpyCheck("b", "fail_b")], mode="collect_all"
        )
        result = pipeline.execute(make_context())
        assert result.code == "fail_a"  # первая неудача — главный код
        assert [f.code for f in result.failures] == ["fail_a", "fail_b"]

    def test_collect_all_skips_face_checks_without_face(self):
        pipeline = ValidationPipeline(
            [FaceDetectionCheck(FakeDetector([])), CenteringCheck()], mode="collect_all"
        )
        result = pipeline.execute(make_context())
        assert [f.code for f in result.failures] == ["face_not_recognized"]
        assert result.metadata.extra.get("skipped_checks") == ["centering"]

    def test_collect_all_fills_metadata_beyond_first_failure(self):
        context = make_context(make_image(value=0))  # тёмный фон и нет лица внутри фейка
        pipeline = ValidationPipeline(
            [BackgroundCheck(), FaceDetectionCheck(FakeDetector([]))], mode="collect_all"
        )
        result = pipeline.execute(context)
        assert result.metadata.background_white_ratio_percent == 0.0
        assert result.metadata.faces_count == 0

    def test_crashing_plugin_becomes_check_error(self):
        class Boom(ICheck):
            name = "boom"
            description = ""

            def validate(self, context):
                raise RuntimeError("kaput")

        result = ValidationPipeline([Boom()]).execute(make_context())
        assert result.code == "check_error"
        assert "kaput" in result.text


class TestDependencies:
    def test_centering_without_face_check_is_configuration_error(self):
        with pytest.raises(ConfigurationError, match="centering"):
            ValidationPipeline([CenteringCheck()])

    def test_face_before_centering_is_fine(self):
        ValidationPipeline([FaceDetectionCheck(FakeDetector([])), CenteringCheck()])

    def test_unknown_mode_rejected(self):
        with pytest.raises(ConfigurationError):
            ValidationPipeline([], mode="sometimes")


class TestLegacyValidator:
    def test_result_returning_validator_still_works(self):
        class Legacy:
            name = "legacy"

            def validate(self, context):
                context.metadata.faces_count = 7
                return Result(
                    success=False,
                    code="legacy_code",
                    text="старая проверка",
                    metadata=context.metadata,
                )

        result = ValidationPipeline([Legacy()]).execute(make_context())
        assert result.code == "legacy_code"
        assert result.metadata.faces_count == 7


class TestRegistry:
    def test_register_and_create(self):
        registry = CheckRegistry()
        registry.register(SpyCheck, "spy")
        check = registry.create("spy", label="custom", code="x")
        assert check.name == "custom"
        assert "spy" in registry.names()

    def test_duplicate_name_with_other_class_rejected(self):
        registry = CheckRegistry()
        registry.register(SpyCheck, "spy")

        class Other(SpyCheck):
            pass

        with pytest.raises(ConfigurationError):
            registry.register(Other, "spy")

    def test_unknown_check_lists_available(self):
        registry = CheckRegistry()
        registry.register(SpyCheck, "spy")
        with pytest.raises(ConfigurationError, match="spy"):
            registry.create("nope")

    def test_bad_params_become_configuration_error(self):
        registry = CheckRegistry()
        registry.register(BackgroundCheck)
        with pytest.raises(ConfigurationError):
            registry.create("background", no_such_param=1)

    def test_register_check_decorator_on_global_registry(self):
        @register_check(name="test_spy_decorator")
        class Decorated(SpyCheck):
            pass

        from photo_checker.registry import default_registry

        assert "test_spy_decorator" in default_registry.names()

    def test_load_by_module_path(self, tmp_path, monkeypatch):
        (tmp_path / "myplugin.py").write_text(
            "from photo_checker.checks import ICheck\n"
            "from photo_checker.models import CheckFailure\n"
            "class AlwaysSpider(ICheck):\n"
            "    name = 'spider'\n"
            "    description = 'always fails'\n"
            "    def validate(self, context):\n"
            "        return CheckFailure(code='spider', text='паук')\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        registry = CheckRegistry()
        check = registry.load_class_path("myplugin:AlwaysSpider")
        assert check.validate(make_context()).code == "spider"

    def test_create_with_path_registers_by_class_name(self, tmp_path, monkeypatch):
        (tmp_path / "plug2.py").write_text(
            "from photo_checker.checks import ICheck\n"
            "class Plug2(ICheck):\n"
            "    name = 'plug2'\n"
            "    description = ''\n"
            "    def validate(self, context):\n"
            "        return None\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        registry = CheckRegistry()
        check = registry.create("plug2.Plug2")
        assert check.name == "plug2"

    def test_example_plugin_from_examples(self, monkeypatch):
        from pathlib import Path

        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
        registry = CheckRegistry()
        check = registry.load_class_path(
            "examples.custom_check:PhotographerCheck", min_brightness=250
        )
        context = make_context(make_image(value=255))
        assert check.validate(context) is None
        assert context.extra["mean_brightness"] == 255.0
        dark = make_context(make_image(value=0))
        assert check.validate(dark).code == "too_dark"

    def test_entry_point_discovery(self, monkeypatch):
        class FakeEntryPoint:
            name = "spy"

            def load(self):
                return SpyCheck

        monkeypatch.setattr(
            "photo_checker.registry.entry_points", lambda group=None: [FakeEntryPoint()]
        )
        registry = CheckRegistry()
        assert registry.discover_entry_points() == ["spy"]
        assert registry.discover_entry_points() == []  # повторно — без ошибок и дублей
        assert registry.create("spy").name == "spy"

    def test_full_face_chain_on_synthetic_context(self):
        context = make_context(face=None)
        pipeline = ValidationPipeline(
            [BackgroundCheck(), FaceDetectionCheck(FakeDetector([make_face()])), CenteringCheck()]
        )
        result = pipeline.execute(context)
        assert result.success
        assert result.metadata.faces_count == 1


def test_context_extra_merged_into_metadata():
    class ExtraCheck(ICheck):
        name = "extra"
        description = ""

        def validate(self, context):
            context.set_extra("custom_measurement", 42)
            return None

    result = ValidationPipeline([ExtraCheck()]).execute(make_context())
    assert result.metadata.extra["custom_measurement"] == 42
    assert result.model_dump(exclude_unset=True)["metadata"]["extra"] == {"custom_measurement": 42}
