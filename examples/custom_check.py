# -*- coding: utf-8 -*-
"""Пример внешней проверки-плагина: средняя яркость кадра.

Подключить можно тремя способами:

1. Конфиг (JSON/TOML), запись ``{"name": "examples.custom_check:PhotographerCheck",
   "params": {"min_brightness": 100}}`` — при условии, что каталог с
   ``examples`` в PYTHONPATH или это файл в рабочем каталоге проекта.
2. Передачей экземпляра в ``PhotoAnalyzer(checks=[...])``.
3. Entry point ``photo_checker.checks`` в своём пакете: регистрация
   произойдёт автоматически при первом создании проверок.

Проверка реализует интерфейс ``ICheck``: имя, описание и ``validate``,
возвращающий None при успехе или CheckFailure при неудаче. Измерения
плагин пишет в ``context.metadata.extra`` или ``context.set_extra``.
"""

import cv2

from photo_checker.checks import ICheck
from photo_checker.models import CheckFailure, PhotoContext


class PhotographerCheck(ICheck):
    name = "photographer"
    description = "Средняя яркость кадра не ниже min_brightness"

    def __init__(self, min_brightness: float = 80.0):
        if not 0.0 <= min_brightness <= 255.0:
            raise ValueError("min_brightness должен быть между 0 и 255")
        self.min_brightness = min_brightness

    def validate(self, context: PhotoContext):
        if context.image is None:
            return CheckFailure(code="load_error", text="Ошибка загрузки файла")
        gray = cv2.cvtColor(context.image, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        context.set_extra("mean_brightness", round(brightness, 1))
        if brightness < self.min_brightness:
            return CheckFailure(code="too_dark", text="Фотография слишком тёмная")
        return None
