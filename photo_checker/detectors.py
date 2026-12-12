# -*- coding: utf-8 -*-
"""Детекторы лиц: интерфейс и реализация на YuNet (OpenCV)."""

import hashlib
import os
import sys
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from photo_checker.models import FaceData, ImageSize

_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
# Публичный бакет проекта (Backblaze B2): модель отдаётся анонимно по HTTPS.
_MODEL_URL = (
    "https://f003.backblazeb2.com/file/photo-checker-models/face_detection_yunet_2023mar.onnx"
)
_GITHUB_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def _candidate_urls() -> list[str]:
    """Откуда качать модель: PHOTO_CHECKER_MODEL_URL, затем бакет, затем GitHub."""
    primary = os.environ.get("PHOTO_CHECKER_MODEL_URL") or _MODEL_URL
    urls = [primary]
    for fallback in (_MODEL_URL, _GITHUB_MODEL_URL):
        if fallback not in urls:
            urls.append(fallback)
    return urls


def _expected_sha256(url: str) -> Optional[str]:
    """Хэш, которому обязан соответствовать файл с этого адреса (если задан)."""
    env_sha = os.environ.get("PHOTO_CHECKER_MODEL_SHA256")
    if env_sha:
        return env_sha.lower()
    if url in (_MODEL_URL, _GITHUB_MODEL_URL):
        return _MODEL_SHA256
    return None


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_model_path() -> Path:
    """Путь к модели YuNet: явный путь, переменная окружения, кэш пользователя.

    Порядок поиска: ``PHOTO_CHECKER_YUNET_MODEL``; файл модели в рабочем
    каталоге (совместимость со старым поведением); каталог кэша
    ``~/.cache/photo-checker`` (туда модель и скачается при отсутствии).
    """
    env_path = os.environ.get("PHOTO_CHECKER_YUNET_MODEL")
    if env_path:
        return Path(env_path)
    local = Path.cwd() / _MODEL_FILENAME
    if local.exists():
        return local
    return Path.home() / ".cache" / "photo-checker" / _MODEL_FILENAME


class IFaceDetector(ABC):
    """Интерфейс детектора лиц."""

    @abstractmethod
    def detect(self, image: np.ndarray, image_size: ImageSize) -> Optional[FaceData]:
        """Вернуть первое лицо или None, если лиц не найдено."""

    def detect_all(self, image: np.ndarray, image_size: ImageSize) -> list[FaceData]:
        """Вернуть все найденные лица. По умолчанию — не больше одного."""
        face = self.detect(image, image_size)
        return [face] if face is not None else []


class YuNetFaceDetector(IFaceDetector):
    """Детектор лиц на YuNet.

    Конструктор ничего не скачивает: модель загружается при первом
    вызове ``detect``/``detect_all``. Скачивание идёт в кэш пользователя
    атомарно (во временный файл с последующим переименованием), а
    уведомление о загрузке пишется в stderr, чтобы stdout оставался
    чистым JSON.

    ``max_dimension`` ограничивает сторону входа детектора: большие кадры
    уменьшаются перед YuNet, а рамка и точки возвращаются в исходные
    координаты делением на масштаб. Дефолт 1280 выбран по замерам
    scripts/benchmark.py и docs/performance.md: вердикты на всех тестовых
    фото сохраняются, а цена детектора перестаёт зависеть от мегапикселей
    исходника. Потолок ниже (640-1024) теряет мелкие лица на групповых
    фото издалека — для таких кадров ставьте None или больше.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        # 0.7, а не дефолт OpenCV 0.9: на 200 портретах датасета recall
        # растёт 93.5% -> 100% при нуле ложных лиц на 30 пейзажах
        # (scripts/evaluate_dataset.py, docs/evaluation.md).
        score_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        max_dimension: Optional[int] = 1280,
    ):
        if max_dimension is not None and max_dimension < 32:
            raise ValueError("max_dimension должен быть не меньше 32 пикселей")
        self.model_path = Path(model_path) if model_path else default_model_path()
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.max_dimension = max_dimension
        self._detectors: dict[tuple[int, int], cv2.FaceDetectorYN] = {}

    def _ensure_model(self) -> None:
        if self.model_path.exists() and self.model_path.stat().st_size > 0:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        print("Скачивание модели YuNet...", file=sys.stderr)
        tmp_path = self.model_path.with_suffix(".onnx.part")
        errors = []
        for url in _candidate_urls():
            try:
                urllib.request.urlretrieve(url, tmp_path)
                expected = _expected_sha256(url)
                if expected is not None and _sha256_of(tmp_path) != expected:
                    raise ValueError(f"sha256 не совпал с ожидаемым для {url}")
                tmp_path.replace(self.model_path)
                return
            except Exception as exc:  # следующий адрес в списке — запасной
                errors.append(f"{url}: {exc}")
                tmp_path.unlink(missing_ok=True)
                print(f"Не удалось скачать модель с {url}: {exc}", file=sys.stderr)
        raise RuntimeError(
            "Не удалось скачать модель YuNet ни с одного адреса. "
            "Положите файл в кэш вручную или задайте PHOTO_CHECKER_YUNET_MODEL. "
            + "; ".join(errors)
        )

    def _get_detector(self, image_size: ImageSize) -> cv2.FaceDetectorYN:
        key = (image_size.width_px, image_size.height_px)
        if key not in self._detectors:
            self._ensure_model()
            self._detectors[key] = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (image_size.width_px, image_size.height_px),
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
            )
        return self._detectors[key]

    def _prepare(self, image: np.ndarray, image_size: ImageSize):
        """Кадр для детектора с учётом max_dimension; возвращает масштаб обратно."""
        if self.max_dimension is None:
            return image, image_size, 1.0
        longest = max(image_size.width_px, image_size.height_px)
        if longest <= self.max_dimension:
            return image, image_size, 1.0
        scale = self.max_dimension / longest
        scaled_size = ImageSize(
            width_px=max(1, round(image_size.width_px * scale)),
            height_px=max(1, round(image_size.height_px * scale)),
        )
        scaled = cv2.resize(
            image, (scaled_size.width_px, scaled_size.height_px), interpolation=cv2.INTER_AREA
        )
        return scaled, scaled_size, scale

    def detect_all(self, image: np.ndarray, image_size: ImageSize) -> list[FaceData]:
        prepared, prepared_size, scale = self._prepare(image, image_size)
        detector = self._get_detector(prepared_size)
        faces = detector.detect(prepared)[1]
        if faces is None or len(faces) == 0:
            return []
        result = []
        for face in faces:
            result.append(
                FaceData(
                    bbox=tuple(float(v) / scale for v in face[:4]),
                    landmarks=(face[4:14].reshape(5, 2).astype(np.float64) / scale),
                    score=float(face[14]) if len(face) > 14 else None,
                )
            )
        return result

    def detect(self, image: np.ndarray, image_size: ImageSize) -> Optional[FaceData]:
        faces = self.detect_all(image, image_size)
        return faces[0] if faces else None
