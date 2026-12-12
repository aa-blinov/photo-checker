#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Бенчмарк пачки реальных фото: max_dimension x jobs -> время и вердикты.

Гоняет одни и те же фотографии через PhotoAnalyzer.analyze_many с разными
настройками детектора и числа потоков, печатает таблицу (лучшее из повторов)
и число отличий вердиктов от базового прогона (без уменьшения, один поток).
Нужен, чтобы дефолты для слабого CPU выбирались по цифрам, а не на глаз:
см. docs/performance.md.

    uv run python scripts/benchmark.py [--repeat 3] [--dir tests/fixtures/real]

Порядок важен: сначала все последовательные конфигурации, потом
параллельные — analyze_many(jobs>1) ставит cv2.setNumThreads(1) глобально.
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from photo_checker import PhotoAnalyzer
from photo_checker.config import AnalyzerConfig, DetectorConfig

CONFIGS = [
    # (max_dimension, jobs)
    (None, 1),
    (1280, 1),
    (640, 1),
    (1280, 2),
    (640, 2),
    (640, 4),
]


def run_once(files, max_dimension, jobs):
    config = AnalyzerConfig(detector=DetectorConfig(max_dimension=max_dimension))
    config.debug.enabled = False
    analyzer = PhotoAnalyzer(config=config)
    started = time.perf_counter()
    results = analyzer.analyze_many(files, jobs=jobs)
    elapsed = time.perf_counter() - started
    verdicts = [(r.code, r.metadata.faces_count) for r in results]
    return elapsed, verdicts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="tests/fixtures/real")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    files = sorted(Path(args.dir).glob("*.jpg"))
    if not files:
        print(f"Нет фото в {args.dir}; запустите scripts/fetch_test_images.py", file=sys.stderr)
        return 2

    # Прогрев: загрузка модели и первые cv2-детекторы не должны попадать в замеры.
    run_once(files[:1], None, 1)

    rows = []
    baseline = None
    for max_dimension, jobs in CONFIGS:
        times = []
        verdicts = None
        for _ in range(args.repeat):
            elapsed, verdicts = run_once(files, max_dimension, jobs)
            times.append(elapsed)
        if baseline is None:
            baseline = verdicts
        diffs = sum(1 for a, b in zip(verdicts, baseline) if a != b)
        rows.append(
            {
                "max_dimension": max_dimension,
                "jobs": jobs,
                "seconds_best": round(min(times), 3),
                "seconds_median": round(statistics.median(times), 3),
                "ms_per_photo": round(min(times) / len(files) * 1000, 1),
                "verdict_diffs_vs_baseline": diffs,
                "verdicts": [list(v) for v in verdicts],
            }
        )

    if args.json:
        print(
            json.dumps({"cpu_count": os.cpu_count(), "files": len(files), "rows": rows}, indent=2)
        )
    else:
        print(f"Фотографий: {len(files)}, CPU: {os.cpu_count()}, повторов: {args.repeat}")
        print(
            f"{'max_dim':>8} {'jobs':>5} {'best s':>8} {'median s':>9} {'ms/photo':>9} {'diff':>5}"
        )
        for row in rows:
            print(
                f"{str(row['max_dimension']):>8} {row['jobs']:>5} {row['seconds_best']:>8} "
                f"{row['seconds_median']:>9} {row['ms_per_photo']:>9} {row['verdict_diffs_vs_baseline']:>5}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
