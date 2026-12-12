# -*- coding: utf-8 -*-
"""Модели данных: результат, метаданные, контекст и лицо."""

from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ImageSize(BaseModel):
    width_px: int
    height_px: int


class Metadata(BaseModel):
    """Измерения, собранные проверками по ходу прогона.

    Все поля опциональны: в результат попадают только те измерения,
    которые успели снять до первой неудачи (при режиме fail_fast).
    Поле ``extra`` — свободный словарь для плагинов: каждая внешняя
    проверка пишет туда свои измерения, не меняя схему.
    """

    image_size: Optional[ImageSize] = None
    background_white_ratio_percent: Optional[float] = None
    faces_count: Optional[int] = None
    centering_horizontal_percent: Optional[float] = None
    centering_vertical_percent: Optional[float] = None
    eye_angle_degrees: Optional[float] = None
    pitch_angle_degrees: Optional[float] = None
    face_area_percent: Optional[float] = None
    sharpness_laplacian: Optional[float] = None
    duration_ms: Optional[float] = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CheckFailure(BaseModel):
    """Одна неудавшаяся проверка: стабильный код и текст для человека."""

    code: str
    text: str
    check: Optional[str] = None


class Result(BaseModel):
    success: bool
    code: Optional[str] = None
    text: Optional[str] = None
    metadata: Metadata
    debug_image_path: Optional[str] = None
    # Все неудачи прогона. В режиме fail_fast здесь одна запись,
    # совпадающая с code/text; в collect_all — каждая неудавшаяся проверка.
    failures: Optional[list[CheckFailure]] = None


class FaceData(BaseModel):
    """Данные обнаруженного лица: рамка и пять ключевых точек YuNet."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bbox: tuple[float, float, float, float]  # x, y, w, h
    landmarks: np.ndarray  # 5 landmarks: глаза, нос, уголки рта
    score: Optional[float] = None


class PhotoContext(BaseModel):
    """Контекст, который проверки передают друг другу в одном прогоне."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    image: Optional[np.ndarray] = None
    image_size: Optional[ImageSize] = None
    face_data: Optional[FaceData] = None
    metadata: Metadata = Field(default_factory=Metadata)
    # Свободные измерения плагинов; пайплайн сольёт их в metadata.extra.
    extra: dict[str, Any] = Field(default_factory=dict)

    def set_extra(self, key: str, value: Any) -> None:
        self.extra[key] = value
