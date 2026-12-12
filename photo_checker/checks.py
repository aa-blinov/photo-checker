# -*- coding: utf-8 -*-
"""Встроенные проверки (плагины по умолчанию) и интерфейс проверки.

Каждая проверка: имя, описание, классовые флаги ``requires_face`` /
``provides_face`` и метод ``validate(context)``, возвращающий None при
успехе или ``CheckFailure`` при неудаче. Пороги по умолчанию — правила,
с которыми модуль был написан; меняются параметрами конструктора.
"""

import math
from abc import ABC, abstractmethod
from typing import ClassVar, Optional

import cv2
import numpy as np

from photo_checker.models import CheckFailure, PhotoContext
from photo_checker.registry import register_check


class ICheck(ABC):
    """Интерфейс проверки. Внешние плагины реализуют этот класс."""

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    requires_face: ClassVar[bool] = False
    provides_face: ClassVar[bool] = False

    @abstractmethod
    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        """None — проверка пройдена; CheckFailure — нет."""


def _fail(code: str, text: str) -> CheckFailure:
    return CheckFailure(code=code, text=text)


def _require_image(context: PhotoContext) -> Optional[CheckFailure]:
    if context.image is None or context.image_size is None:
        return _fail("load_error", "Ошибка загрузки файла")
    return None


def _require_face(context: PhotoContext) -> Optional[CheckFailure]:
    # Пайплайн не даст проверке без лица молча пройти: либо лицо уже
    # найдено предыдущей проверкой, либо это ошибка конфигурации.
    if context.face_data is None:
        return _fail("face_not_recognized", "Лицо не распознано")
    return None


@register_check
class BackgroundCheck(ICheck):
    """Доля белых пикселей (низкая насыщенность, высокая яркость) не ниже порога."""

    name = "background"
    description = "Фон белый: не менее min_white_ratio пикселей светлые и ненасыщенные"

    def __init__(
        self, min_white_ratio: float = 0.3, saturation_max: int = 30, value_min: int = 200
    ):
        if not 0.0 <= min_white_ratio <= 1.0:
            raise ValueError("min_white_ratio должен быть между 0 и 1")
        self.min_white_ratio = min_white_ratio
        self.saturation_max = saturation_max
        self.value_min = value_min

    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        missing = _require_image(context)
        if missing is not None:
            return missing
        hsv = cv2.cvtColor(context.image, cv2.COLOR_BGR2HSV)
        white_mask = (hsv[:, :, 1] < self.saturation_max) & (hsv[:, :, 2] > self.value_min)
        white_ratio = cv2.countNonZero(white_mask.astype(np.uint8)) / (
            context.image_size.width_px * context.image_size.height_px
        )
        context.metadata.background_white_ratio_percent = round(white_ratio * 100, 1)
        if white_ratio < self.min_white_ratio:
            return _fail("background_not_white", "Фон не белый")
        return None


@register_check
class FaceDetectionCheck(ICheck):
    """Ровно одно лицо на фотографии."""

    name = "face"
    description = "Детектор находит ровно одно лицо"
    provides_face = True

    def __init__(self, detector=None):
        # Без явного детектора создаётся YuNet; его конструктор модель
        # не скачивает, загрузка произойдёт только при первом detect.
        if detector is None:
            from photo_checker.detectors import YuNetFaceDetector

            detector = YuNetFaceDetector()
        self.detector = detector

    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        missing = _require_image(context)
        if missing is not None:
            return missing
        faces = self.detector.detect_all(context.image, context.image_size)
        context.metadata.faces_count = len(faces)
        if len(faces) == 0:
            return _fail("face_not_recognized", "Лицо не распознано")
        if len(faces) > 1:
            return _fail("multiple_faces", "Найдено несколько лиц")
        context.face_data = faces[0]
        return None


@register_check
class ImageSizeCheck(ICheck):
    """Разрешение и пропорции изображения в допустимых границах (плагин по профилю document)."""

    name = "image_size"
    description = "Ширина и высота изображения не меньше заданных минимумов"

    def __init__(
        self,
        min_width: int = 300,
        min_height: int = 300,
        max_width: Optional[int] = None,
        max_height: Optional[int] = None,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.max_width = max_width
        self.max_height = max_height

    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        missing = _require_image(context)
        if missing is not None:
            return missing
        width = context.image_size.width_px
        height = context.image_size.height_px
        context.set_extra("image_size_px", [width, height])
        if width < self.min_width or height < self.min_height:
            return _fail("image_too_small", "Изображение слишком маленькое")
        if (self.max_width is not None and width > self.max_width) or (
            self.max_height is not None and height > self.max_height
        ):
            return _fail("image_too_large", "Изображение слишком большое")
        return None


@register_check
class FaceSizeCheck(ICheck):
    """Лицо занимает разумную долю кадра: не слишком мелкое и не во весь кадр."""

    name = "face_size"
    description = "Высота рамки лица между min_face_height_ratio и max_face_height_ratio кадра"
    requires_face = True

    def __init__(self, min_face_height_ratio: float = 0.15, max_face_height_ratio: float = 0.95):
        if not 0.0 <= min_face_height_ratio <= 1.0 or not 0.0 <= max_face_height_ratio <= 1.0:
            raise ValueError("Пороги face_size должны быть между 0 и 1")
        if min_face_height_ratio > max_face_height_ratio:
            raise ValueError("min_face_height_ratio не может превышать max_face_height_ratio")
        self.min_face_height_ratio = min_face_height_ratio
        self.max_face_height_ratio = max_face_height_ratio

    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        missing = _require_face(context)
        if missing is not None:
            return missing
        _x, _y, w, h = context.face_data.bbox
        image_area = context.image_size.width_px * context.image_size.height_px
        context.metadata.face_area_percent = round(float(w * h / image_area * 100), 1)
        ratio = h / context.image_size.height_px
        if ratio < self.min_face_height_ratio:
            return _fail("face_too_small", "Лицо слишком маленькое")
        if ratio > self.max_face_height_ratio:
            return _fail("face_too_large", "Лицо слишком крупное")
        return None


@register_check
class CenteringCheck(ICheck):
    """Нос вблизи центра кадра."""

    name = "centering"
    description = (
        "Нос в пределах horizontal_threshold по горизонтали и vertical_threshold по вертикали"
    )
    requires_face = True

    def __init__(self, horizontal_threshold: float = 0.1, vertical_threshold: float = 0.25):
        if not 0.0 <= horizontal_threshold <= 1.0 or not 0.0 <= vertical_threshold <= 1.0:
            raise ValueError("Пороги centering должны быть между 0 и 1")
        self.horizontal_threshold = horizontal_threshold
        self.vertical_threshold = vertical_threshold

    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        missing = _require_face(context)
        if missing is not None:
            return missing
        nose = context.face_data.landmarks[2]
        center_x = context.image_size.width_px / 2
        center_y = context.image_size.height_px / 2
        # round(float(...), 1), а не float(round(...)): landmarks приходят
        # np.float32, и round() от них даёт 3.299999952316284 вместо 3.3.
        context.metadata.centering_horizontal_percent = round(
            float(abs(nose[0] - center_x) / center_x * 100), 1
        )
        context.metadata.centering_vertical_percent = round(
            float(abs(nose[1] - center_y) / center_y * 100), 1
        )
        if nose[0] > center_x + self.horizontal_threshold * center_x:
            return _fail("centering_right", "Лицо смещено вправо")
        if nose[0] < center_x - self.horizontal_threshold * center_x:
            return _fail("centering_left", "Лицо смещено влево")
        if nose[1] < center_y - self.vertical_threshold * center_y:
            return _fail("centering_up", "Лицо смещено вверх")
        if nose[1] > center_y + self.vertical_threshold * center_y:
            return _fail("centering_down", "Лицо смещено вниз")
        return None


@register_check
class TiltCheck(ICheck):
    """Голова не наклонена: угол глаз и носа не выходят за max_angle."""

    name = "tilt"
    description = "Крен по глазам и наклон по носу не больше max_angle градусов"
    requires_face = True

    def __init__(self, max_angle: float = 15.0, pitch_max_angle: Optional[float] = None):
        if max_angle <= 0:
            raise ValueError("max_angle должен быть положительным")
        if pitch_max_angle is not None and pitch_max_angle <= 0:
            raise ValueError("pitch_max_angle должен быть положительным")
        self.max_angle = max_angle
        # Pitch по пяти точкам шумнее крена (на фронтальных портретах
        # p90 ≈ 21°), поэтому порог у него отдельный; по умолчанию — тот же.
        self.pitch_max_angle = pitch_max_angle if pitch_max_angle is not None else max_angle

    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        missing = _require_face(context)
        if missing is not None:
            return missing
        landmarks = context.face_data.landmarks
        right_eye, left_eye, nose = landmarks[0], landmarks[1], landmarks[2]
        eye_angle = math.degrees(math.atan2(left_eye[1] - right_eye[1], left_eye[0] - right_eye[0]))
        context.metadata.eye_angle_degrees = round(eye_angle, 2)
        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        eye_center_y = (left_eye[1] + right_eye[1]) / 2
        pitch_angle = math.degrees(math.atan2(nose[1] - eye_center_y, nose[0] - eye_center_x)) - 90
        context.metadata.pitch_angle_degrees = round(pitch_angle, 2)
        if eye_angle > self.max_angle:
            return _fail("tilt_left", "Голова наклонена влево")
        if eye_angle < -self.max_angle:
            return _fail("tilt_right", "Голова наклонена вправо")
        if pitch_angle > self.pitch_max_angle:
            return _fail("tilt_down", "Голова наклонена вниз")
        if pitch_angle < -self.pitch_max_angle:
            return _fail("tilt_up", "Голова наклонена вверх")
        return None


@register_check
class SharpnessCheck(ICheck):
    """Резкость кадра по дисперсии отклика Лапласа не ниже порога.

    Порог рассчитан на нативное разрешение: апскейл маленького исходника
    честно снижает дисперсию в разы (замерено на датасете), и такая
    фотография будет отклонена — это свойство метрики, а не баг.
    """

    name = "sharpness"
    description = "Дисперсия Лапласа не ниже min_sharpness: фотография не смазана"

    def __init__(self, min_sharpness: float = 100.0):
        if min_sharpness < 0:
            raise ValueError("min_sharpness не может быть отрицательным")
        self.min_sharpness = min_sharpness

    def validate(self, context: PhotoContext) -> Optional[CheckFailure]:
        missing = _require_image(context)
        if missing is not None:
            return missing
        gray = cv2.cvtColor(context.image, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        context.metadata.sharpness_laplacian = round(sharpness, 1)
        if sharpness < self.min_sharpness:
            return _fail("image_too_blurry", "Фотография нерезкая")
        return None


# --- Имена старого API: валидаторы были переименованы в проверки. ---

IValidator = ICheck
BackgroundValidator = BackgroundCheck
FaceDetectionValidator = FaceDetectionCheck
CenteringValidator = CenteringCheck
TiltValidator = TiltCheck


__all__ = [
    "ICheck",
    "IValidator",
    "BackgroundCheck",
    "BackgroundValidator",
    "FaceDetectionCheck",
    "FaceDetectionValidator",
    "ImageSizeCheck",
    "FaceSizeCheck",
    "CenteringCheck",
    "CenteringValidator",
    "TiltCheck",
    "TiltValidator",
    "SharpnessCheck",
]
