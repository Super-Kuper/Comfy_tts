"""Независимая проверка хвоста по PCM-энергии (без GigaAM/CTC).

P0: отделяет «aligner не уверен» от реального дефекта хвоста. Используется
вместе с trim/aligner; не заменяет trim_safe и не режет аудио.
"""

from __future__ import annotations

import array
import io
import math
import wave
from typing import Any

MIN_TAIL_SILENCE_MS = 20
SPEECH_RMS_RATIO = 0.02
WINDOW_MS = 20


def _pcm_mono(audio: bytes) -> tuple[list[int], int]:
    """Прочитать WAV (PCM16/24/32/float32) в mono int-масштаб; вернуть samples, rate."""
    with wave.open(io.BytesIO(audio), "rb") as handle:
        rate = int(handle.getframerate())
        channels = int(handle.getnchannels())
        width = int(handle.getsampwidth())
        frames = handle.readframes(handle.getnframes())
    if width == 2:
        samples = list(array.array("h", frames))
    elif width == 1:
        samples = [int((byte - 128) << 8) for byte in frames]
    elif width == 4:
        ints = list(array.array("i", frames))
        peak = max(1, max(abs(v) for v in ints)) if ints else 1
        samples = [int(v * 32767 / peak) for v in ints]
    else:
        raise ValueError(f"неподдерживаемая ширина сэмпла {width}")
    if channels > 1:
        samples = [
            int(sum(samples[i : i + channels]) / channels)
            for i in range(0, len(samples) - channels + 1, channels)
        ]
    return samples, rate


def assess_tail(audio: bytes, *, last_word_end_ms: int | None = None) -> dict[str, Any]:
    """Вернуть независимый tail-факт по PCM.

    ``status``: ``ok`` | ``tail_speech`` | ``tail_cut`` | ``unknown``.
    """
    result: dict[str, Any] = {
        "status": "unknown",
        "reason": None,
        "tail_silence_ms": None,
        "speech_end_ms": None,
        "last_word_end_ms": int(last_word_end_ms) if last_word_end_ms is not None else None,
        "source": "pcm_energy",
    }
    if not audio:
        result["reason"] = "empty_audio"
        return result
    try:
        samples, rate = _pcm_mono(audio)
    except Exception as error:  # noqa: BLE001 — WAV может быть не PCM16
        result["reason"] = f"decode_failed:{type(error).__name__}"
        return result
    if not samples or rate <= 0:
        result["reason"] = "empty_audio"
        return result
    duration_ms = int(round(len(samples) * 1000.0 / rate))
    peak = max(abs(value) for value in samples)
    if peak <= 1:
        result.update(
            {"status": "unknown", "reason": "silent_audio", "tail_silence_ms": duration_ms, "speech_end_ms": 0}
        )
        return result
    window = max(1, int(rate * WINDOW_MS / 1000))
    threshold = max(1.0, peak * SPEECH_RMS_RATIO)
    speech_end_ms = 0
    for index in range(0, len(samples), window):
        chunk = samples[index : index + window]
        rms = math.sqrt(sum(value * value for value in chunk) / max(1, len(chunk)))
        if rms >= threshold:
            speech_end_ms = min(duration_ms, int(round((index + len(chunk)) * 1000.0 / rate)))
    tail_silence_ms = max(0, duration_ms - speech_end_ms)
    result.update({"tail_silence_ms": tail_silence_ms, "speech_end_ms": speech_end_ms})
    word_end = result["last_word_end_ms"]
    if word_end is not None and speech_end_ms - word_end > 350:
        result.update({"status": "tail_speech", "reason": f"speech_after_last_word_ms={speech_end_ms - word_end}"})
    elif tail_silence_ms < MIN_TAIL_SILENCE_MS:
        result.update(
            {"status": "tail_cut", "reason": f"tail_silence_ms={tail_silence_ms}<{MIN_TAIL_SILENCE_MS}"}
        )
    else:
        result.update({"status": "ok", "reason": None})
    return result


__all__ = ["MIN_TAIL_SILENCE_MS", "assess_tail"]
