"""tts_worker — RunPod serverless воркер озвучки (contract tts-serverless/v1.6, worker 0.7.4).

Пакет не импортирует runpod/httpx/torch на уровне модулей: handler и тесты
работают без GPU, сети и модели; тяжёлое — ленивые импорты в ``engine``/
``aligner`` и инъекции.
"""

from __future__ import annotations

__version__ = "0.7.4"

__all__ = ["__version__"]
