#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Совместимый вход: реализация переехала в пакет ``photo_checker``.

Старые имена (PhotoAnalyzer, BackgroundValidator, ...) импортируются
отсюда как раньше; сам пакет можно ставить через pip и использовать
как ``photo_checker``, а консольная команда — ``photo-checker``.
"""

import sys

from photo_checker import *  # noqa: F401,F403
from photo_checker.analyzer import PhotoAnalyzer
from photo_checker.checks import (
    BackgroundValidator,
    CenteringValidator,
    FaceDetectionValidator,
    TiltValidator,
)
from photo_checker.cli import main
from photo_checker.detectors import IFaceDetector, YuNetFaceDetector
from photo_checker.models import FaceData, ImageSize, Metadata, PhotoContext, Result
from photo_checker.pipeline import ValidationPipeline
from photo_checker.visualizer import DebugVisualizer

__all__ = [
    "BackgroundValidator",
    "CenteringValidator",
    "DebugVisualizer",
    "FaceData",
    "FaceDetectionValidator",
    "IFaceDetector",
    "ImageSize",
    "Metadata",
    "PhotoAnalyzer",
    "PhotoContext",
    "Result",
    "TiltValidator",
    "ValidationPipeline",
    "YuNetFaceDetector",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
