# -*- coding: utf-8 -*-
"""Визуализатор неудачи: размеченное фото, по которому видно причину отказа.

Фото вписывается в холст с сохранением пропорций (letterbox вместо
растягивания): тёмные поля сверху и снизу, если пропорции холста и фото
различаются. Поверх — рамка лица, пять точек с белой обводкой, линия глаз,
кольцо носа, крест центра и прямоугольник допуска центрирования; сверху
плашка с кодом и текстом неудачи.
"""

import os
from pathlib import Path
from typing import Optional

import cv2
from PIL import Image, ImageDraw, ImageFont

from photo_checker.models import PhotoContext

_LANDMARK_COLORS = [
    (255, 80, 80),  # правый глаз
    (255, 80, 80),  # левый глаз
    (0, 220, 255),  # нос
    (255, 80, 80),  # уголок рта
    (255, 80, 80),  # уголок рта
]
_BANNER_COLOR = (18, 18, 22)
_BANNER_TEXT = (255, 255, 255)
_BOX_COLOR = (255, 255, 255)
_TOLERANCE_COLOR = (255, 215, 0)

_FONT_CANDIDATES = [
    os.environ.get("PHOTO_CHECKER_FONT", ""),
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]


def _banner_font_path() -> Optional[str]:
    for candidate in _FONT_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _load_banner_font(size: int):
    """Системный шрифт с кириллицей для плашки; None, если такого нет."""
    path = _banner_font_path()
    if path is None:
        return None
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return None


class DebugVisualizer:
    """Рисует разметку неудачи на копии фотографии."""

    def __init__(
        self,
        border_path: Optional[str | Path] = None,
        horizontal_threshold: float = 0.1,
        vertical_threshold: float = 0.25,
    ):
        self.border_path = Path(border_path) if border_path else None
        self.horizontal_threshold = horizontal_threshold
        self.vertical_threshold = vertical_threshold

    def create_debug_image(
        self,
        context: PhotoContext,
        output_path: str | Path = "debug_output.jpg",
        code: Optional[str] = None,
        text: Optional[str] = None,
    ) -> str:
        """Сохранить размеченное фото; вернуть путь (пустая строка, если фото нет)."""
        if context.image is None:
            return ""
        output_path = Path(output_path)
        canvas_w, canvas_h = self._canvas_size(context.image.shape)
        scale = min(canvas_w / context.image.shape[1], canvas_h / context.image.shape[0])
        photo_w = max(1, round(context.image.shape[1] * scale))
        photo_h = max(1, round(context.image.shape[0] * scale))
        offset_x = (canvas_w - photo_w) // 2
        offset_y = (canvas_h - photo_h) // 2

        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
        resized = cv2.resize(context.image, (photo_w, photo_h), interpolation=cv2.INTER_AREA)
        photo = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        canvas.paste(photo, (offset_x, offset_y))
        draw = ImageDraw.Draw(canvas)
        unit = max(1.0, min(canvas_w, canvas_h) / 1000.0)

        def map_point(point) -> tuple[float, float]:
            return (offset_x + float(point[0]) * scale, offset_y + float(point[1]) * scale)

        if context.face_data is not None:
            self._draw_face(canvas, draw, context, map_point, unit, scale)
        self._draw_centre(draw, offset_x, offset_y, photo_w, photo_h, unit)
        if code or text:
            self._draw_banner(draw, canvas_w, code, text, unit)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path, quality=92)
        return str(output_path)

    def _canvas_size(self, image_shape) -> tuple[int, int]:
        if self.border_path is not None and self.border_path.exists():
            border = cv2.imread(str(self.border_path))
            if border is not None:
                return border.shape[1], border.shape[0]
        img_h, img_w = image_shape[:2]
        longest = max(img_w, img_h)
        if longest > 1600:
            factor = 1600 / longest
            return max(1, round(img_w * factor)), max(1, round(img_h * factor))
        return img_w, img_h

    def _draw_face(self, canvas, draw, context, map_point, unit, scale) -> None:
        face = context.face_data
        landmarks = face.landmarks
        width = max(2, round(3 * unit))
        # Рамка лица.
        bx, by, bw, bh = face.bbox
        draw.rectangle(
            [map_point((bx, by)), map_point((bx + bw, by + bh))],
            outline=_BOX_COLOR,
            width=width,
        )
        # Линия глаз.
        draw.line(
            [map_point(landmarks[0]), map_point(landmarks[1])], fill=(0, 230, 120), width=width
        )
        # Точки: цветная заливка с белой обводкой, отдельно — кольцо носа.
        for index, point in enumerate(landmarks):
            x, y = map_point(point)
            radius = (11 if index == 2 else 8) * unit
            color = _LANDMARK_COLORS[index]
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=color,
                outline=(255, 255, 255),
                width=max(1, round(2 * unit)),
            )
        nose_x, nose_y = map_point(landmarks[2])
        ring = 18 * unit
        draw.ellipse(
            [nose_x - ring, nose_y - ring, nose_x + ring, nose_y + ring],
            outline=_LANDMARK_COLORS[2],
            width=max(2, round(3 * unit)),
        )

    def _draw_centre(self, draw, offset_x, offset_y, photo_w, photo_h, unit) -> None:
        cx = offset_x + photo_w / 2
        cy = offset_y + photo_h / 2
        arm = 22 * unit
        width = max(2, round(3 * unit))
        draw.line([(cx - arm, cy), (cx + arm, cy)], fill=_TOLERANCE_COLOR, width=width)
        draw.line([(cx, cy - arm), (cx, cy + arm)], fill=_TOLERANCE_COLOR, width=width)
        half_w = photo_w / 2 * self.horizontal_threshold
        half_h = photo_h / 2 * self.vertical_threshold
        draw.rectangle(
            [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
            outline=_TOLERANCE_COLOR,
            width=max(1, round(2 * unit)),
        )

    def _draw_banner(self, draw, canvas_w, code, text, unit) -> None:
        font_size = max(14, round(30 * unit))
        font = _load_banner_font(font_size)
        # Встроенный шрифт PIL не знает кириллицу и рисует квадраты;
        # без системного шрифта в плашке остаётся только код (ASCII).
        if font is None:
            label = (code or "").strip()
            font = ImageFont.load_default()
        else:
            label = "  ".join(p for p in (code, ("— " + text if text else "")) if p).strip()
            # Текст обязан помещаться в плашку целиком: уменьшаем шрифт.
            while font_size > 10 and draw.textlength(label, font=font) > canvas_w - 32 * unit:
                font_size = round(font_size * 0.9)
                font = _load_banner_font(font_size) or font
        if not label:
            return
        height = round(58 * unit) + font_size // 2
        draw.rectangle([0, 0, canvas_w, height], fill=_BANNER_COLOR)
        draw.text((round(16 * unit), round(10 * unit)), label, fill=_BANNER_TEXT, font=font)
