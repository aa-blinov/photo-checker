# -*- coding: utf-8 -*-
"""Общие фикстуры: синтетические кадры, фейковый детектор, контекст с лицом."""

import numpy as np
import pytest

from photo_checker.models import FaceData, ImageSize, PhotoContext

# Ключевые точки для кадра 400x400: нос точно в центре, глаза горизонтально.
GOOD_LANDMARKS = np.array(
    [
        [160.0, 180.0],  # правый глаз
        [240.0, 180.0],  # левый глаз
        [200.0, 210.0],  # нос
        [170.0, 260.0],
        [230.0, 260.0],
    ]
)


def make_image(width=400, height=400, value=255):
    return np.full((height, width, 3), value, dtype=np.uint8)


def make_face(landmarks=None, bbox=(120.0, 100.0, 160.0, 200.0)):
    return FaceData(
        bbox=bbox,
        landmarks=np.array(landmarks if landmarks is not None else GOOD_LANDMARKS, dtype=float),
    )


def make_context(image=None, face=None):
    image = make_image() if image is None else image
    context = PhotoContext()
    context.image = image
    context.image_size = ImageSize(width_px=image.shape[1], height_px=image.shape[0])
    context.metadata.image_size = context.image_size
    context.face_data = face
    return context


class FakeDetector:
    """Детектор, возвращающий заранее заданный список лиц."""

    def __init__(self, faces):
        self._faces = faces

    def detect_all(self, image, image_size):
        return list(self._faces)

    def detect(self, image, image_size):
        return self._faces[0] if self._faces else None


@pytest.fixture
def context_with_face():
    return make_context(face=make_face())


@pytest.fixture
def fake_detector_factory():
    return lambda faces: FakeDetector(faces)
