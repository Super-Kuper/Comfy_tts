"""Стабильные коды ошибок воркера (contract/worker-contract.md §4).

Ошибка handler'а проваливает RunPod job (FAILED); код виден в сообщении и в
логах. Никаких «тихих» успехов: пустой/битый результат и не то число дублей —
исключение.
"""

from __future__ import annotations


class WorkerError(Exception):
    """Видимая ошибка воркера: стабильный код + человекочитаемое сообщение."""

    def __init__(self, code: str, message: str, details: dict | None = None) -> None:
        self.code = code
        self.message = message
        self.details = dict(details) if isinstance(details, dict) else None
        super().__init__(self._render())

    def _render(self) -> str:
        base = f"{self.code}: {self.message}"
        if self.details:
            import json

            base += " diagnostics=" + json.dumps(self.details, ensure_ascii=False, sort_keys=True)
        return base

    def add_details(self, details: dict) -> None:
        merged = dict(self.details or {})
        merged.update(details)
        self.details = merged
        self.args = (self._render(),)


__all__ = ["WorkerError"]
