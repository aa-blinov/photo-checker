# -*- coding: utf-8 -*-
"""Пайплайн проверок: порядок, зависимости, режимы fail_fast / collect_all."""

from typing import Literal, Optional

from photo_checker.models import CheckFailure, Metadata, PhotoContext, Result
from photo_checker.registry import ConfigurationError

Mode = Literal["fail_fast", "collect_all"]


def _check_name(check) -> str:
    return getattr(check, "name", "") or type(check).__name__


def _requires_face(check) -> bool:
    return bool(getattr(check, "requires_face", False))


def _provides_face(check) -> bool:
    return bool(getattr(check, "provides_face", False)) or _check_name(check) == "face"


def _failure_of(check, outcome) -> Optional[CheckFailure]:
    """Привести итог проверки (None / CheckFailure / старый Result) к CheckFailure."""
    if outcome is None:
        return None
    if isinstance(outcome, Result):
        if outcome.success:
            return None
        return CheckFailure(
            code=outcome.code or "check_failed", text=outcome.text or "", check=_check_name(check)
        )
    if isinstance(outcome, CheckFailure):
        return outcome.model_copy(update={"check": outcome.check or _check_name(check)})
    # Плагин вернул что-то неожиданное — считаем это его неудачей.
    return CheckFailure(
        code="check_failed",
        text=f"Проверка {_check_name(check)} вернула {outcome!r}",
        check=_check_name(check),
    )


def _snapshot_metadata(context: PhotoContext) -> Metadata:
    """Снимок метаданных на момент результата (сохраняет exclude_unset)."""
    if context.extra:
        merged = dict(context.metadata.extra)
        merged.update(context.extra)
        context.metadata.extra = merged
    data = context.metadata.model_dump(exclude_unset=True)
    return Metadata(**data)


class ValidationPipeline:
    """Выполняет проверки в заданном порядке.

    Режим ``fail_fast`` (по умолчанию, поведение старой версии): цепочка
    останавливается на первой неудаче. Режим ``collect_all``: выполняются
    все проверки, которые могут выполниться, и результат содержит список
    всех неудач; ``code``/``text`` при этом — первая из них.

    Конструкция пайплайна проверяет зависимости: проверка с
    ``requires_face=True`` обязана стоять после проверки, которая лицо
    находит. Иначе она тихо проходила бы (старая ловушка), теперь это
    явная ошибка конфигурации.
    """

    def __init__(self, checks, *, mode: Mode = "fail_fast"):
        if mode not in ("fail_fast", "collect_all"):
            raise ConfigurationError(f"Неизвестный режим пайплайна: {mode!r}")
        self.checks = list(checks)
        # Совместимость со старым именем атрибута.
        self.validators = self.checks
        self.mode = mode
        self._validate_dependencies()

    def _validate_dependencies(self) -> None:
        face_seen = False
        for check in self.checks:
            if _requires_face(check) and not face_seen:
                raise ConfigurationError(
                    f"Проверка {_check_name(check)!r} требует лицо, но ни одна предыдущая "
                    "проверка его не находит. Поставьте проверку 'face' раньше неё."
                )
            if _provides_face(check):
                face_seen = True

    def execute(self, context: PhotoContext) -> Result:
        failures: list[CheckFailure] = []
        skipped: list[str] = []
        for check in self.checks:
            name = _check_name(check)
            if self.mode == "collect_all" and _requires_face(check) and context.face_data is None:
                skipped.append(name)
                continue
            try:
                outcome = check.validate(context)
            except Exception as exc:  # плагин не должен ронять прогон целиком
                outcome = CheckFailure(
                    code="check_error",
                    text=f"Проверка {name} завершилась ошибкой: {exc}",
                    check=name,
                )
            failure = _failure_of(check, outcome)
            if failure is not None:
                failures.append(failure)
                if self.mode == "fail_fast":
                    break
        if skipped:
            context.set_extra("skipped_checks", skipped)
        metadata = _snapshot_metadata(context)
        if not failures:
            return Result(success=True, metadata=metadata)
        first = failures[0]
        return Result(
            success=False,
            code=first.code,
            text=first.text,
            metadata=metadata,
            failures=failures,
        )
