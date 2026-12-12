# -*- coding: utf-8 -*-
"""Датасет scripts/fetch_dataset.py: детектор держит recall и не врёт на пейзажах.

Интеграционные тесты: пропускаются без скачанного датасета. Нормы взяты
из замеров scripts/evaluate_dataset.py на этой же выборке: при пороге
0.7 по умолчанию находятся все 200 портретов и ноль лиц на 30 пейзажах.
Запас в один пропуск оставлен на смену версии OpenCV.
"""

from pathlib import Path

import cv2
import pytest

from photo_checker.detectors import YuNetFaceDetector
from photo_checker.models import ImageSize

DATASET = Path(__file__).resolve().parent / "fixtures" / "dataset"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (DATASET / "randomuser").exists(),
        reason="датасет не скачан: uv run python scripts/fetch_dataset.py",
    ),
]


def count_faces(detector, path):
    image = cv2.imread(str(path))
    size = ImageSize(width_px=image.shape[1], height_px=image.shape[0])
    return len(detector.detect_all(image, size))


def test_portrait_recall_at_default_threshold():
    detector = YuNetFaceDetector(max_dimension=None)
    portraits = sorted((DATASET / "randomuser").glob("*.jpg"))
    assert len(portraits) == 200
    found = sum(count_faces(detector, p) >= 1 for p in portraits)
    assert found >= 199


def test_no_false_faces_on_landscapes_at_default_threshold():
    detector = YuNetFaceDetector(max_dimension=None)
    landscapes = sorted((DATASET / "landscapes").glob("*.jpg"))
    assert len(landscapes) == 30
    assert sum(count_faces(detector, p) for p in landscapes) == 0
