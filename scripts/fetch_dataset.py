#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Скачать оценочный датасет: 200 портретов и 30 пейзажей без лиц.

- ``randomuser/menNN.jpg``, ``womenNN.jpg`` (0..99) — реальные
  портретные фотографии randomuser.me, по одной персоне в кадре,
  в основном фронтальные. Это и есть целевая популяция проверки:
  портретные фото. Служит разметкой «в кадре ровно одно лицо» для
  замера полноты детектора и распределений roll/pitch/центрирования.
- ``landscapes/seedNN.jpg`` — случайные фотографии picsum.photos
  (преимущественно пейзажи), размечены как «лиц нет» для замера
  ложных срабатываний. Перед использованием скрипт оценки честно
  показывает, сколько лиц детектор там нашёл, а не прячет.

Фотографии не коммитятся (tests/fixtures/dataset/ в .gitignore),
скрипт скачивает их на месте и печатает контрольные хэши.

    uv run python scripts/fetch_dataset.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "dataset"
USER_AGENT = "photo-checker-dataset/0.2 (https://github.com/aa-blinov/photo-checker)"


def download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        dest.write_bytes(response.read())


def main() -> int:
    (DEST / "randomuser").mkdir(parents=True, exist_ok=True)
    (DEST / "landscapes").mkdir(parents=True, exist_ok=True)
    total = 0
    for gender in ("men", "women"):
        for index in range(100):
            dest = DEST / "randomuser" / f"{gender}{index:02d}.jpg"
            download(f"https://randomuser.me/api/portraits/{gender}/{index}.jpg", dest)
            total += 1
    for seed in range(30):
        dest = DEST / "landscapes" / f"seed{seed:02d}.jpg"
        download(f"https://picsum.photos/seed/photo-checker-eval-{seed}/800/600", dest)
        total += 1
    digest = hashlib.sha256()
    for path in sorted(DEST.rglob("*.jpg")):
        digest.update(path.read_bytes())
    print(f"Скачано файлов: {total}")
    print(f"Общий sha256 (по содержимому): {digest.hexdigest()}")
    print(f"Каталог: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
