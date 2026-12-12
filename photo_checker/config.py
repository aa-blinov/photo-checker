# -*- coding: utf-8 -*-
"""Конфигурация анализатора: профили, список проверок, загрузка из JSON/TOML.

Пример конфига (JSON или TOML с той же структурой)::

    {
      "profile": "document",
      "mode": "collect_all",
      "checks": [
        {"name": "background", "params": {"min_white_ratio": 0.5}},
        {"name": "face"},
        {"name": "centering", "params": {"horizontal_threshold": 0.15}},
        {"name": "tilt", "params": {"max_angle": 20}},
        {"name": "examples.custom_check:PhotographerCheck", "params": {"min_brightness": 80}}
      ],
      "debug": {"enabled": false, "output_dir": "annotated"}
    }

Если ``checks`` задан, он заменяет профиль полностью; запись со строкой —
имя или путь ``модуль:Класс``, запись с объектом — имя, параметры и флаг
``enabled``.
"""

import json
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from photo_checker.registry import ConfigurationError, default_registry

#: Встроенные профили: имя -> список спецификаций проверок в порядке выполнения.
#: Профиль "default" — исходные четыре правила в исходном порядке и с исходными порогами.
PROFILES: dict[str, list[dict[str, Any]]] = {
    "default": [
        {"name": "background"},
        {"name": "face"},
        {"name": "centering"},
        {"name": "tilt"},
    ],
    "document": [
        {"name": "image_size", "params": {"min_width": 400, "min_height": 400}},
        {"name": "background", "params": {"min_white_ratio": 0.5}},
        {"name": "face"},
        {"name": "face_size", "params": {"min_face_height_ratio": 0.25}},
        {"name": "centering"},
        {"name": "tilt"},
        {"name": "sharpness", "params": {"min_sharpness": 100.0}},
    ],
}


class CheckSpec(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class DetectorConfig(BaseModel):
    model_path: Optional[str] = None
    score_threshold: float = 0.7  # измерено на датасете: см. docs/evaluation.md
    # Потолок стороны входа детектора (None — без уменьшения). На слабом
    # CPU дефолт 1280 по замерам benchmark: вердикты на тестах не меняются,
    # а цена детектора не зависит от мегапикселей; см. docs/performance.md.
    max_dimension: Optional[int] = 1280


class DebugConfig(BaseModel):
    enabled: bool = True
    output_dir: str = "outputs"
    border_path: Optional[str] = None


class AnalyzerConfig(BaseModel):
    profile: str = "default"
    mode: Literal["fail_fast", "collect_all"] = "fail_fast"
    checks: Optional[list[CheckSpec | str]] = None
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    debug: DebugConfig = Field(default_factory=DebugConfig)

    @model_validator(mode="after")
    def _normalize_checks(self) -> "AnalyzerConfig":
        if self.checks is not None:
            normalized = []
            for item in self.checks:
                normalized.append(CheckSpec(name=item) if isinstance(item, str) else item)
            self.checks = normalized
        return self

    def check_specs(self) -> list[CheckSpec]:
        """Спецификации включённых проверок: явный список или профиль."""
        if self.checks is not None:
            return [spec for spec in self.checks if spec.enabled]
        profile = PROFILES.get(self.profile)
        if profile is None:
            available = ", ".join(sorted(PROFILES))
            raise ConfigurationError(
                f"Неизвестный профиль {self.profile!r}. Доступные профили: {available}"
            )
        return [CheckSpec(**{**spec, "params": spec.get("params", {})}) for spec in profile]

    def build_checks(self, detector=None, registry=None):
        """Создать экземпляры проверок по спецификациям через реестр."""
        from photo_checker import checks as _builtins  # noqa: F401  (регистрирует встроенные)

        registry = registry or default_registry
        registry.discover_entry_points()
        built = []
        for spec in self.check_specs():
            params = dict(spec.params)
            if spec.name == "face" and "detector" not in params:
                if detector is None:
                    # Конфиг детектора обязан доходить до проверки лица:
                    # явный аргумент важнее, дальше — DetectorConfig.
                    # Конструктор YuNet ничего не скачивает, цена как у объекта.
                    from photo_checker.detectors import YuNetFaceDetector

                    detector = YuNetFaceDetector(
                        model_path=self.detector.model_path,
                        score_threshold=self.detector.score_threshold,
                        max_dimension=self.detector.max_dimension,
                    )
                params["detector"] = detector
            built.append(registry.create(spec.name, **params))
        return built


def load_config(path: str | Path) -> AnalyzerConfig:
    """Загрузить конфигурацию из файла .json или .toml."""
    path = Path(path)
    if not path.exists():
        raise ConfigurationError(f"Файл конфигурации не найден: {path}")
    try:
        if path.suffix.lower() == ".toml":
            import tomllib
        elif path.suffix.lower() == ".json":
            pass
        else:
            raise ConfigurationError(f"Неподдерживаемый формат конфигурации: {path.suffix}")
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # Python 3.10: tomllib появился в 3.11
        except ModuleNotFoundError as exc:
            raise ConfigurationError(
                "Для чтения TOML в Python 3.10 нужен пакет tomli (уже есть в зависимостях от 3.10)"
            ) from exc
    if path.suffix.lower() == ".toml":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    return AnalyzerConfig.model_validate(data)
