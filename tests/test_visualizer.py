# -*- coding: utf-8 -*-
"""Визуализатор: пропорции сохраняются, файл пишется, пустой контекст — нет."""

import cv2
from conftest import make_context, make_face, make_image
from PIL import Image

from photo_checker.models import PhotoContext
from photo_checker.visualizer import DebugVisualizer


def test_aspect_ratio_preserved(tmp_path):
    context = make_context(make_image(width=800, height=400), face=make_face())
    out = DebugVisualizer().create_debug_image(
        context, tmp_path / "annotated.jpg", code="x", text="тест"
    )
    with Image.open(out) as img:
        assert img.size == (800, 400)  # без растягивания в квадрат


def test_writes_readable_jpeg(tmp_path):
    context = make_context(face=make_face())
    out = DebugVisualizer().create_debug_image(context, tmp_path / "sub" / "a.jpg")
    assert cv2.imread(out) is not None


def test_no_image_returns_empty_string(tmp_path):
    out = DebugVisualizer().create_debug_image(PhotoContext(), tmp_path / "a.jpg")
    assert out == ""
    assert not (tmp_path / "a.jpg").exists()
