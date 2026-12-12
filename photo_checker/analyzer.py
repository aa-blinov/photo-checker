# -*- coding: utf-8 -*-
"""Фасад анализа: загрузка фото, пайплайн проверок, debug-изображение."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from photo_checker.config import AnalyzerConfig
from photo_checker.detectors import IFaceDetector, YuNetFaceDetector
from photo_checker.models import ImageSize, Metadata, PhotoContext, Result
from photo_checker.pipeline import ValidationPipeline
from photo_checker.visualizer import DebugVisualizer


class PhotoAnalyzer:
    """Фасад: одно фото на входе, Result на выходе.

    Детектор создаётся лениво: если проверки переданы явно и среди них
    нет проверки лица, YuNet даже не конструируется (и модель не
    скачивается). Порядок аргументов сохранён совместимо со старой
    сигнатурой: ``PhotoAnalyzer(image_path, detector, validators)``.
    """

    def __init__(
        self,
        image_path: Optional[str | Path] = None,
        detector: Optional[IFaceDetector] = None,
        validators=None,
        checks=None,
        config: Optional[AnalyzerConfig] = None,
        mode: Optional[str] = None,
        output_dir: Optional[str | Path] = None,
        write_debug: Optional[bool] = None,
        border_path: Optional[str | Path] = None,
    ):
        self.image_path = Path(image_path) if image_path is not None else None
        self._detector = detector
        self.config = config or AnalyzerConfig()
        if mode is not None:
            self.config = self.config.model_copy(update={"mode": mode})
        if output_dir is not None:
            debug = self.config.debug.model_copy(update={"output_dir": str(output_dir)})
            self.config = self.config.model_copy(update={"debug": debug})
        if write_debug is not None:
            debug = self.config.debug.model_copy(update={"enabled": write_debug})
            self.config = self.config.model_copy(update={"debug": debug})
        if border_path is not None:
            debug = self.config.debug.model_copy(update={"border_path": str(border_path)})
            self.config = self.config.model_copy(update={"debug": debug})

        explicit = checks if checks is not None else validators
        self._explicit = explicit is not None or detector is not None
        if explicit is not None:
            pipeline_checks = list(explicit)
        else:
            pipeline_checks = self.config.build_checks(detector=detector)
        self.pipeline = ValidationPipeline(pipeline_checks, mode=self.config.mode)
        self._sync_visualizer_thresholds()

    @property
    def detector(self) -> IFaceDetector:
        """Детектор лиц; YuNet создаётся только при первом обращении."""
        if self._detector is None:
            det_cfg = self.config.detector
            self._detector = YuNetFaceDetector(
                model_path=det_cfg.model_path,
                score_threshold=det_cfg.score_threshold,
                max_dimension=det_cfg.max_dimension,
            )
        return self._detector

    @property
    def visualizer(self) -> DebugVisualizer:
        return DebugVisualizer(
            border_path=self.config.debug.border_path,
            horizontal_threshold=self._centering_thresholds[0],
            vertical_threshold=self._centering_thresholds[1],
        )

    def _sync_visualizer_thresholds(self) -> None:
        self._centering_thresholds = (0.1, 0.25)
        for check in self.pipeline.checks:
            if getattr(check, "name", "") == "centering":
                self._centering_thresholds = (
                    getattr(check, "horizontal_threshold", 0.1),
                    getattr(check, "vertical_threshold", 0.25),
                )

    def analyze(self) -> Result:
        """Прочитать файл ``image_path`` и проверить его."""
        if self.image_path is None:
            raise ValueError(
                "PhotoAnalyzer без image_path: используйте analyze_image() или analyze_path()"
            )
        return self.analyze_path(self.image_path)

    def analyze_path(self, path: str | Path) -> Result:
        """Прочитать файл по пути и проверить его этим же пайплайном."""
        path = Path(path)
        image = cv2.imread(str(path))
        if image is None:
            return Result(
                success=False,
                code="load_error",
                text="Ошибка загрузки файла",
                metadata=Metadata(),
            )
        result = self._run(image)
        if not result.success and self.config.debug.enabled:
            debug_filename = f"cn_{path.stem}{path.suffix}"
            result.debug_image_path = (
                self.visualizer.create_debug_image(
                    self._last_context,
                    Path(self.config.debug.output_dir) / debug_filename,
                    code=result.code,
                    text=result.text,
                )
                or None
            )
        return result

    def analyze_many(self, paths: Sequence[str | Path], *, jobs: int = 1) -> list[Result]:
        """Проверить пачку файлов одним пайплайном, сохранив входной порядок.

        Один анализатор на пачку вместо нового на файл: детектор и его
        кэш по размерам переиспользуются. При ``jobs > 1`` каждый рабочий
        поток получает собственный анализатор с собственным детектором
        (общий экземпляр cv2-детектора между потоками небезопасен), а
        OpenCV переводится на один внутренний поток, чтобы суммарная
        конкуренция за ядра не превышала ``jobs``. Параллелизм доступен
        только анализаторам, собранным из конфига: с явными проверками
        или своим детектором пачка выполняется последовательно — это
        надёжнее, чем разделять чужой объект между потоками.
        """
        paths = list(paths)
        if jobs <= 1 or len(paths) <= 1 or self._explicit:
            return [self.analyze_path(path) for path in paths]
        cv2.setNumThreads(1)
        local = threading.local()

        def worker_analyzer() -> "PhotoAnalyzer":
            clone = getattr(local, "analyzer", None)
            if clone is None:
                clone = PhotoAnalyzer(config=self.config)
                local.analyzer = clone
            return clone

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return list(pool.map(lambda p: worker_analyzer().analyze_path(p), paths))

    def analyze_image(self, image: np.ndarray, name: str = "image") -> Result:
        """Проверить уже загруженный кадр (BGR, как возвращает cv2.imread)."""
        result = self._run(image)
        if not result.success and self.config.debug.enabled:
            stem = Path(name).stem or "image"
            suffix = Path(name).suffix or ".jpg"
            debug_path = Path(self.config.debug.output_dir) / f"cn_{stem}{suffix}"
            result.debug_image_path = (
                self.visualizer.create_debug_image(
                    self._last_context, debug_path, code=result.code, text=result.text
                )
                or None
            )
        return result

    def _run(self, image: np.ndarray) -> Result:
        context = PhotoContext()
        started = time.perf_counter()
        height, width = image.shape[:2]
        context.image = image
        context.image_size = ImageSize(width_px=int(width), height_px=int(height))
        context.metadata.image_size = context.image_size
        result = self.pipeline.execute(context)
        # duration_ms измеряется после пайплайна; присвоение после снимка
        # включает поле в дамп и не трогает остальные измерения.
        result.metadata.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        self._last_context = context
        return result
