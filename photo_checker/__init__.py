# -*- coding: utf-8 -*-
"""photo-checker: проверка портретной фотографии по настраиваемым правилам.

Публичный API: ``PhotoAnalyzer``, проверки из реестра (профили default и
document, имена — ``--list-checks``), ``ValidationPipeline`` и модели.
Старые имена (``BackgroundValidator`` и т.п.) сохранены как алиасы.
"""

from photo_checker import checks as _checks_module  # noqa: F401  (регистрирует встроенные проверки)
from photo_checker.analyzer import PhotoAnalyzer
from photo_checker.checks import (
    BackgroundCheck,
    BackgroundValidator,
    CenteringCheck,
    CenteringValidator,
    FaceDetectionCheck,
    FaceDetectionValidator,
    FaceSizeCheck,
    ICheck,
    ImageSizeCheck,
    IValidator,
    SharpnessCheck,
    TiltCheck,
    TiltValidator,
)
from photo_checker.config import (
    PROFILES,
    AnalyzerConfig,
    CheckSpec,
    DebugConfig,
    DetectorConfig,
    load_config,
)
from photo_checker.detectors import IFaceDetector, YuNetFaceDetector
from photo_checker.models import (
    CheckFailure,
    FaceData,
    ImageSize,
    Metadata,
    PhotoContext,
    Result,
)
from photo_checker.pipeline import ValidationPipeline
from photo_checker.registry import (
    CheckRegistry,
    ConfigurationError,
    default_registry,
    register_check,
)
from photo_checker.visualizer import DebugVisualizer

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AnalyzerConfig",
    "PROFILES",
    "BackgroundCheck",
    "BackgroundValidator",
    "CenteringCheck",
    "CenteringValidator",
    "CheckFailure",
    "CheckRegistry",
    "CheckSpec",
    "ConfigurationError",
    "DebugConfig",
    "DebugVisualizer",
    "DetectorConfig",
    "FaceData",
    "FaceDetectionCheck",
    "FaceDetectionValidator",
    "FaceSizeCheck",
    "ICheck",
    "IFaceDetector",
    "IValidator",
    "ImageSize",
    "ImageSizeCheck",
    "Metadata",
    "PhotoAnalyzer",
    "PhotoContext",
    "Result",
    "SharpnessCheck",
    "TiltCheck",
    "TiltValidator",
    "ValidationPipeline",
    "YuNetFaceDetector",
    "default_registry",
    "load_config",
    "register_check",
]
