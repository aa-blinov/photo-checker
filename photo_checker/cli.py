# -*- coding: utf-8 -*-
"""Командная строка photo-checker.

stdout всегда несёт только результат: одно JSON-значение в режиме ``json``
(объект для одного файла, массив для нескольких) или человекочитаемые
строки в режиме ``text``. Все уведомления и ошибки конфигурации — в stderr.

Коды выхода: 0 — все фотографии прошли; 1 — хотя бы одна не прошла
проверку; 2 — ошибка запуска (нет файла, плохой конфиг, неизвестная
проверка). Флаг ``--exit-zero`` возвращает старое поведение (всегда 0).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from photo_checker import __version__
from photo_checker.analyzer import PhotoAnalyzer
from photo_checker.config import PROFILES, AnalyzerConfig, CheckSpec, load_config
from photo_checker.models import Result
from photo_checker.registry import ConfigurationError, default_registry

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _expand_paths(paths: list[str], recursive: bool) -> tuple[list[Path], list[Path]]:
    files: list[Path] = []
    missing: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            files.extend(
                sorted(
                    p
                    for p in path.glob(pattern)
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                )
            )
        elif path.exists():
            files.append(path)
        else:
            missing.append(path)
    return files, missing


def _print_check_list(as_json: bool) -> int:
    from photo_checker import checks as _builtins  # noqa: F401

    default_registry.discover_entry_points()
    rows = default_registry.describe()
    if as_json:
        print(json.dumps(rows, ensure_ascii=True, indent=2))
    else:
        print(f"{'NAME':<14} {'FACE':<6} DESCRIPTION")
        for row in rows:
            face = "needs" if row["requires_face"] else ("makes" if row["provides_face"] else "-")
            print(f"{row['name']:<14} {face:<6} {row['description']}")
        print(f"\nProfiles: {', '.join(sorted(PROFILES))}")
    return 0


def _apply_overrides(config: AnalyzerConfig, args) -> AnalyzerConfig:
    updates = {}
    if args.profile:
        updates["profile"] = args.profile
    if args.mode:
        updates["mode"] = args.mode
    if args.check:
        names = []
        for chunk in args.check:
            names.extend(part.strip() for part in chunk.split(",") if part.strip())
        updates["checks"] = [CheckSpec(name=name) for name in names]
    if args.exclude_check:
        excluded = {name.strip() for chunk in args.exclude_check for name in chunk.split(",")}
        specs = [s for s in config.check_specs() if s.name not in excluded]
        updates["checks"] = specs
    if args.no_debug:
        updates["debug"] = config.debug.model_copy(update={"enabled": False})
    if args.output_dir:
        updates["debug"] = (updates.get("debug") or config.debug).model_copy(
            update={"output_dir": args.output_dir}
        )
    if args.model:
        updates["detector"] = config.detector.model_copy(update={"model_path": args.model})
    if args.score_threshold is not None:
        updates["detector"] = (updates.get("detector") or config.detector).model_copy(
            update={"score_threshold": args.score_threshold}
        )
    if args.max_dimension is not None:
        updates["detector"] = (updates.get("detector") or config.detector).model_copy(
            update={"max_dimension": args.max_dimension or None}
        )
    return config.model_copy(update=updates) if updates else config


def _format_text(result: Result, path: Path) -> str:
    meta = result.metadata
    details = []
    if meta.background_white_ratio_percent is not None:
        details.append(f"white={meta.background_white_ratio_percent}%")
    if meta.faces_count is not None:
        details.append(f"faces={meta.faces_count}")
    if meta.centering_horizontal_percent is not None:
        details.append(
            f"centering=({meta.centering_horizontal_percent}%, {meta.centering_vertical_percent}%)"
        )
    if meta.eye_angle_degrees is not None:
        details.append(f"roll={meta.eye_angle_degrees}° pitch={meta.pitch_angle_degrees}°")
    suffix = f"  [{', '.join(details)}]" if details else ""
    if result.success:
        return f"OK   {path}{suffix}"
    line = f"FAIL {path}  [{result.code}] {result.text or ''}{suffix}"
    if result.failures and len(result.failures) > 1:
        line += "\n     also: " + ", ".join(f.code for f in result.failures[1:])
    if result.debug_image_path:
        line += f"\n     annotated: {result.debug_image_path}"
    return line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-checker",
        description="Check a portrait photograph against pluggable rules; verdict as JSON.",
    )
    parser.add_argument("paths", nargs="*", help="Photograph files or directories with photographs")
    parser.add_argument(
        "--profile", choices=sorted(PROFILES), help="Built-in check profile (default)"
    )
    parser.add_argument(
        "--check",
        action="append",
        metavar="NAME[,NAME...]",
        help="Run only these checks, in the given order (repeatable). Names from --list-checks, or module:Class",
    )
    parser.add_argument(
        "--exclude-check",
        action="append",
        metavar="NAME[,NAME...]",
        help="Drop checks from the profile/config (repeatable)",
    )
    parser.add_argument("--mode", choices=["fail_fast", "collect_all"], help="Pipeline mode")
    parser.add_argument("--config", help="Path to a JSON or TOML config file")
    parser.add_argument("--format", choices=["json", "text"], default="json", help="Output format")
    parser.add_argument("--output-dir", help="Directory for annotated failure images")
    parser.add_argument("--no-debug", action="store_true", help="Do not write annotated images")
    parser.add_argument("--model", help="Path to the YuNet ONNX model")
    parser.add_argument("--score-threshold", type=float, help="YuNet score threshold (0..1)")
    parser.add_argument(
        "--max-dimension",
        type=int,
        help="Cap the detector input's longest side in pixels (0 = unlimited); coordinates are mapped back. For weak CPUs",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Worker threads for batches (default 1; each worker has its own detector, OpenCV is capped at 1 thread)",
    )
    parser.add_argument("--recursive", action="store_true", help="Recurse into directory arguments")
    parser.add_argument("--list-checks", action="store_true", help="List available checks and exit")
    parser.add_argument("--exit-zero", action="store_true", help="Always exit 0 (legacy behaviour)")
    parser.add_argument("--version", action="version", version=f"photo-checker {__version__}")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_checks:
        return _print_check_list(args.format == "json")
    if not args.paths:
        build_parser().print_usage(sys.stderr)
        print("photo-checker: error: no photograph paths given", file=sys.stderr)
        return 2

    try:
        config = load_config(args.config) if args.config else AnalyzerConfig()
        config = _apply_overrides(config, args)
        # Собираем проверки один раз здесь, чтобы ошибки конфигурации
        # падали до обработки файлов, а не внутри первого снимка.
        config.build_checks()
    except ConfigurationError as exc:
        print(f"photo-checker: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # кривой конфиг пользователя — не трейсбек в продакшне
        print(f"photo-checker: error: {exc}", file=sys.stderr)
        return 2

    files, missing = _expand_paths(args.paths, args.recursive)
    results: list[tuple[Path, Result]] = []
    has_load_error = bool(missing)
    for path in missing:
        results.append(
            (
                path,
                Result(
                    success=False,
                    code="load_error",
                    text="Ошибка загрузки файла",
                    metadata=_empty_metadata(),
                ),
            )
        )
        print(f"photo-checker: error: file not found: {path}", file=sys.stderr)
    if args.jobs < 1:
        print("photo-checker: error: --jobs must be at least 1", file=sys.stderr)
        return 2
    # Один анализатор на всю пачку: пайплайн и детектор переиспользуются,
    # а не строятся заново на каждый файл (на слабом CPU это дорого).
    analyzer = PhotoAnalyzer(config=config)
    for path, result in zip(files, analyzer.analyze_many(files, jobs=args.jobs)):
        if result.code == "load_error":
            has_load_error = True
        results.append((path, result))

    failed = any(not r.success for _, r in results)
    if args.format == "json":
        payload = [r.model_dump(mode="json", exclude_unset=True) for _, r in results]
        print(json.dumps(payload[0] if len(payload) == 1 else payload, ensure_ascii=True, indent=2))
    else:
        for path, result in results:
            print(_format_text(result, path))

    if args.exit_zero:
        return 0
    if has_load_error:
        return 2
    return 1 if failed else 0


def _empty_metadata():
    from photo_checker.models import Metadata

    return Metadata()


if __name__ == "__main__":
    raise SystemExit(main())
