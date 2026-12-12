# -*- coding: utf-8 -*-
"""Реестр проверок: регистрация по имени, загрузка плагинов, поиск по entry points.

Проверка регистрируется под именем (например ``"centering"``) и создаётся
по имени с параметрами: ``registry.create("centering", horizontal_threshold=0.15)``.
Внешние проверки подключаются тремя способами:

- классом с декоратором ``@register_check``;
- строковой ссылкой ``"модуль:Класс"`` или ``"модуль.Класс"`` в конфиге;
- entry point группы ``photo_checker.checks`` установленного пакета.
"""

import importlib
from importlib.metadata import entry_points
from typing import Any, Callable, Optional

ENTRY_POINT_GROUP = "photo_checker.checks"


class ConfigurationError(ValueError):
    """Некорректная конфигурация проверок: неизвестное имя, плохие параметры."""


class CheckRegistry:
    """Именованный каталог фабрик проверок."""

    def __init__(self):
        self._factories: dict[str, Callable[..., Any]] = {}

    def register(
        self, factory: Callable[..., Any], name: Optional[str] = None
    ) -> Callable[..., Any]:
        """Зарегистрировать класс проверки под именем (по умолчанию — атрибут ``name``)."""
        check_name = name or getattr(factory, "name", None)
        if not check_name:
            raise ConfigurationError(
                f"Проверка {factory!r} не имеет имени и не зарегистрирована явно"
            )
        existing = self._factories.get(check_name)
        if existing is not None and existing is not factory:
            raise ConfigurationError(
                f"Имя проверки {check_name!r} уже занято: {existing!r}, "
                f"нельзя зарегистрировать {factory!r}"
            )
        self._factories[check_name] = factory
        return factory

    def create(self, check_name: str, **params: Any) -> Any:
        """Создать проверку по имени с параметрами конструктора."""
        factory = self._factories.get(check_name)
        if factory is None:
            if ":" in check_name or "." in check_name:
                return self.load_class_path(check_name, **params)
            available = ", ".join(sorted(self._factories)) or "<пусто>"
            raise ConfigurationError(
                f"Неизвестная проверка {check_name!r}. Доступные проверки: {available}"
            )
        try:
            return factory(**params)
        except TypeError as exc:
            raise ConfigurationError(f"Проверка {check_name!r}: неверные параметры: {exc}") from exc

    def load_class_path(self, path: str, name: Optional[str] = None, **params: Any) -> Any:
        """Загрузить проверку по пути ``модуль:Класс`` или ``модуль.Класс`` и создать её."""
        factory = _load_factory(path)
        if name:
            self.register(factory, name)
        return factory(**params)

    def discover_entry_points(self) -> list[str]:
        """Зарегистрировать проверки из entry points группы photo_checker.checks.

        Возвращает имена только что зарегистрированных проверок.
        Повторный вызов безопасен: уже зарегистрированные классы пропускаются.
        """
        found: list[str] = []
        for entry_point in entry_points(group=ENTRY_POINT_GROUP):
            factory = entry_point.load()
            check_name = getattr(factory, "name", entry_point.name)
            if check_name not in self._factories:
                self.register(factory, check_name)
                found.append(check_name)
        return found

    def names(self) -> list[str]:
        return sorted(self._factories)

    def describe(self) -> list[dict[str, Any]]:
        """Описание всех зарегистрированных проверок для CLI и документации."""
        rows = []
        for name in self.names():
            factory = self._factories[name]
            rows.append(
                {
                    "name": name,
                    "description": getattr(factory, "description", ""),
                    "requires_face": bool(getattr(factory, "requires_face", False)),
                    "provides_face": bool(getattr(factory, "provides_face", False)),
                    "module": getattr(factory, "__module__", ""),
                    "class": getattr(factory, "__qualname__", ""),
                }
            )
        return rows


def _load_factory(path: str) -> Callable[..., Any]:
    if ":" in path:
        module_path, _, attr = path.partition(":")
    else:
        module_path, _, attr = path.rpartition(".")
    if not module_path or not attr:
        raise ConfigurationError(f"Неверный путь к классу проверки: {path!r}")
    try:
        module = importlib.import_module(module_path)
        return getattr(module, attr)
    except (ImportError, AttributeError) as exc:
        raise ConfigurationError(f"Не удалось загрузить проверку {path!r}: {exc}") from exc


#: Глобальный реестр, в который встроенные проверки регистрируются при импорте.
default_registry = CheckRegistry()


def register_check(factory=None, *, name: Optional[str] = None):
    """Декоратор регистрации проверки в глобальном реестре.

    Использование: ``@register_check`` или ``@register_check(name="моя")``.
    """

    def wrap(cls):
        return default_registry.register(cls, name)

    return wrap(factory) if factory is not None else wrap
