#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Скачать реальные фотографии для интеграционных тестов и собрать производные варианты.

Источники (все — настоящие фотографии, не синтетика):

- ``obama.jpg`` — официальный портрет Барака Обамы (Wikimedia Commons,
  работа правительства США), тёмный фон, одно лицо.
- ``group_wiki.jpg`` — групповая фотография Wikimedia Summit 2019
  (Wikimedia Commons, автор Jason Krüger), десятки лиц.
- ``ru_*.jpg`` — портреты randomuser.me (128x128): men/11 проходит
  профиль по умолчанию, women/44 смещён влево, men/32 — тёмный фон.
- ``landscape.jpg`` — случайный пейзаж picsum.photos, лиц нет.

Производные варианты строятся из увеличенного ru_men11 (белый фон):
поворот на 25 градусов, сдвиг кадра, размытие, плитка 2x2 и маленькая
копия. Они детерминированны и нужны, чтобы тесты могли ожидать
конкретные коды (tilt_*, centering_*, image_too_blurry, ...).

Фотографии не коммитятся в репозиторий (tests/fixtures/real/ в
.gitignore): скрипт скачивает их на месте. Запуск:

    uv run python scripts/fetch_test_images.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

DEST = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "real"
USER_AGENT = "photo-checker-test-images/0.2 (https://github.com/aa-blinov/photo-checker)"

SOURCES = {
    "obama.jpg": (
        "https://commons.wikimedia.org/wiki/Special:FilePath/President_Barack_Obama.jpg?width=800"
    ),
    "group_wiki.jpg": (
        "https://commons.wikimedia.org/wiki/Special:FilePath/"
        "Wikimedia%20Summit%202019%20-%20Group%20photo%204.jpg?width=1600"
    ),
    "ru_men11.jpg": "https://randomuser.me/api/portraits/men/11.jpg",
    "ru_women44.jpg": "https://randomuser.me/api/portraits/women/44.jpg",
    "ru_men32.jpg": "https://randomuser.me/api/portraits/men/32.jpg",
    "landscape.jpg": "https://picsum.photos/seed/photo-checker-land/800/600",
}


def download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    dest.write_bytes(data)


def save(image: np.ndarray, name: str) -> None:
    path = DEST / name
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Не удалось записать {path}")


def make_derived() -> None:
    base = cv2.imread(str(DEST / "ru_men11.jpg"))
    if base is None:
        raise RuntimeError("ru_men11.jpg не загрузился, производные варианты невозможны")
    big = cv2.resize(base, (512, 512), interpolation=cv2.INTER_CUBIC)

    save(big, "portrait_white.jpg")

    center = (256, 256)
    rotated = cv2.warpAffine(
        big,
        cv2.getRotationMatrix2D(center, 25, 1.0),
        (512, 512),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    save(rotated, "portrait_tilted.jpg")

    shifted = cv2.warpAffine(
        big,
        np.float32([[1, 0, 110], [0, 1, 0]]),
        (512, 512),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    save(shifted, "portrait_shifted.jpg")

    blurred = cv2.GaussianBlur(big, (0, 0), 6)
    save(blurred, "portrait_blurred.jpg")

    save(np.tile(big, (1, 2, 1)), "portrait_pair.jpg")
    save(cv2.resize(big, (96, 96), interpolation=cv2.INTER_AREA), "portrait_small.jpg")


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        dest = DEST / name
        download(url, dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()[:12]
        print(f"{name:<18} {dest.stat().st_size:>8} bytes  sha256:{digest}")
    make_derived()
    print(f"Производные варианты готовы: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
