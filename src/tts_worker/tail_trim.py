"""``trim_safe``: обрезка хвоста/тишины сегмента по GigaAM CTC-фактам.

Правила — ``docs/tasks/2026-12-01-voice-vad-gigaam-implementation.md`` §5.3:

* ``off``  — ничего не делает (старый путь);
* ``warn`` — только факты, WAV не меняется;
* ``safe`` — режет только при **всех** гейтах (coverage/WER/точное последнее
  слово/confidence/терминальный знак/размер обрезки); иначе ``warn``;
* ``trim`` — ручной эксперимент без гейтов (не по умолчанию).

``head_extra`` в v1 не режется даже при ``trim``: частичная фонема ICL в
начале не должна срезать законное первое слово. Обрезка — stdlib ``wave``,
без ресемпла: sample_rate/channels/ширина сохраняются.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Sequence

from .aligner import Alignment, WordTiming

TRIM_MODES = ("off", "warn", "safe", "trim")
COVERAGE_MIN = 0.9
WER_MAX = 0.15
EXTRA_MIN_MS = 150
CUT_MIN_MS = 200
CONFIDENCE_MIN = 0.8
#: Запас после конца промпта: 240 мс вместо 120 мс, чтобы затухание последней
#: гласной/реверберация не превращались в 0–20 мс хвоста (tail_cut у
#: верификатора). Синхронизировано с FIX-03.
CUT_PAD_MS = 240
#: Не резать хвост, если после pad остаётся меньше этого остатка: иначе
#: получается файл «впритык» с нулевой тишиной (ложный tail_cut).
MIN_TAIL_REMAINDER_MS = 100
TERMINAL_CHARS = ".!?…"


@dataclass(frozen=True)
class TrimResult:
    """Факт и (возможно) обрезанный WAV одного сегмента."""

    audio: bytes
    mode: str
    applied: bool
    reason: str
    cut_ms: int
    prompt_end_ms: int | None
    extra_words: tuple[WordTiming, ...]
    head_extra: tuple[WordTiming, ...]
    extra_duration_ms: int
    coverage: float | None
    confidence: float | None
    wer: float | None
    last_word_exact: bool
    guard: str
    wer_prompt: float | None = None
    oov_tokens: tuple[str, ...] = ()

    @property
    def extra_words_count(self) -> int:
        return len(self.extra_words)

    @property
    def head_extra_count(self) -> int:
        return len(self.head_extra)


def _wav_facts(audio: bytes) -> tuple[int, int, int, int]:
    """``(sample_rate, channels, width, frames)`` из заголовка WAV."""

    if not audio:
        raise ValueError("пустой WAV")
    with wave.open(io.BytesIO(audio), "rb") as handle:
        return (
            int(handle.getframerate()),
            int(handle.getnchannels()),
            int(handle.getsampwidth()),
            int(handle.getnframes()),
        )


def _cut_wav(audio: bytes, cut_ms: int) -> tuple[bytes, int]:
    """Обрезать WAV по ``cut_ms`` без ресемпла; вернуть (bytes, фактический ms)."""

    rate, channels, width, frames = _wav_facts(audio)
    target = max(0, min(frames, int(round(cut_ms * rate / 1000.0))))
    if target <= 0 or target >= frames:
        return audio, 0
    with wave.open(io.BytesIO(audio), "rb") as handle:
        payload = handle.readframes(target)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(payload)
    return buffer.getvalue(), int(round(target * 1000.0 / rate))


def _extra_duration_ms(extra_words: Sequence[WordTiming]) -> int:
    if not extra_words:
        return 0
    return max(0, max(word.end_ms for word in extra_words) - min(word.start_ms for word in extra_words))


def _is_terminal(text: str) -> bool:
    stripped = str(text or "").rstrip()
    return bool(stripped) and stripped[-1] in TERMINAL_CHARS


def _safe_gates(
    alignment: Alignment,
    *,
    duration_ms: int,
    extra_words: Sequence[WordTiming],
    text: str,
) -> tuple[bool, str]:
    """Все гейты ``trim_safe``; ``(ok, reason)``."""

    if alignment.prompt_end_ms is None:
        return False, "aligner_mismatch"
    if alignment.coverage is None or alignment.coverage < COVERAGE_MIN:
        return False, "low_coverage"
    gate_wer = alignment.wer_prompt if alignment.wer_prompt is not None else alignment.wer
    if gate_wer is None or gate_wer > WER_MAX:
        return False, "high_wer"
    if not alignment.last_word_exact:
        return False, "last_word_mismatch"
    if alignment.confidence is None or alignment.confidence < CONFIDENCE_MIN:
        return False, "low_confidence"
    if not _is_terminal(text):
        return False, "no_terminal"
    if extra_words and _extra_duration_ms(extra_words) < EXTRA_MIN_MS:
        return False, "extra_too_short"
    if duration_ms <= 0:
        return False, "aligner_mismatch"
    return True, "ok"


def trim_segment(
    audio: bytes,
    text: str,
    alignment: Alignment | None,
    *,
    mode: str = "safe",
    trim_head: bool = False,
) -> TrimResult:
    """Применить режим к одному сегменту; никогда не бросает на фактах обрезки.

    ``alignment=None`` (aligner выключен) возвращает WAV без изменений с
    ``reason="aligner_mismatch"``; вызывающий сам решает, включать ли факт.
    """

    if mode not in TRIM_MODES:
        raise ValueError(f"trim mode={mode!r}, ожидалось одно из {TRIM_MODES}")
    if alignment is None:
        return TrimResult(
            audio=audio,
            mode=mode,
            applied=False,
            reason="aligner_mismatch",
            cut_ms=0,
            prompt_end_ms=None,
            extra_words=(),
            head_extra=(),
            extra_duration_ms=0,
            coverage=None,
            confidence=None,
            wer=None,
            last_word_exact=False,
            guard=mode,
        )
    try:
        rate, _channels, _width, frames = _wav_facts(audio)
    except Exception:
        # Битый/пустой WAV — не повод падать в trim: combine/audio дадут
        # видимый output_empty/output_invalid, как в старом пути.
        return TrimResult(
            audio=audio,
            mode=mode,
            applied=False,
            reason="aligner_mismatch",
            cut_ms=0,
            prompt_end_ms=alignment.prompt_end_ms,
            extra_words=tuple(alignment.extra_words),
            head_extra=tuple(alignment.head_extra),
            extra_duration_ms=0,
            coverage=alignment.coverage,
            confidence=alignment.confidence,
            wer=alignment.wer,
            last_word_exact=alignment.last_word_exact,
            guard=mode,
            wer_prompt=alignment.wer_prompt,
        )
    duration_ms = int(round(frames * 1000.0 / rate)) if rate > 0 else 0
    extra_words = tuple(alignment.extra_words)
    extra_duration = _extra_duration_ms(extra_words)
    prompt_end = alignment.prompt_end_ms
    base = {
        "mode": mode,
        "prompt_end_ms": prompt_end,
        "extra_words": extra_words,
        "head_extra": tuple(alignment.head_extra),
        "extra_duration_ms": extra_duration,
        "coverage": alignment.coverage,
        "confidence": alignment.confidence,
        "wer": alignment.wer,
        "last_word_exact": alignment.last_word_exact,
        "guard": mode,
        "wer_prompt": alignment.wer_prompt,
        "oov_tokens": tuple(alignment.oov_tokens),
    }
    if mode == "off":
        return TrimResult(audio=audio, applied=False, reason="off", cut_ms=0, **base)
    if mode == "warn":
        return TrimResult(audio=audio, applied=False, reason="warn", cut_ms=0, **base)
    if prompt_end is None:
        return TrimResult(
            audio=audio,
            applied=False,
            reason="aligner_mismatch",
            cut_ms=0,
            **base,
        )

    gates_ok, gate_reason = _safe_gates(
        alignment,
        duration_ms=duration_ms,
        extra_words=extra_words,
        text=text,
    )
    if mode == "safe" and not gates_ok:
        return TrimResult(
            audio=audio,
            applied=False,
            reason=gate_reason,
            cut_ms=0,
            **base,
        )

    if extra_words:
        candidate = int(prompt_end + CUT_PAD_MS)
        first_extra_start = min(word.start_ms for word in extra_words)
        if first_extra_start >= prompt_end + 250:
            candidate = min(candidate, first_extra_start - 40)
        reason = "extra_tail"
        if candidate >= duration_ms - MIN_TAIL_REMAINDER_MS:
            return TrimResult(
                audio=audio,
                applied=False,
                reason="cut_refused",
                cut_ms=0,
                **base,
            )
    else:
        candidate = int(prompt_end + CUT_PAD_MS)
        reason = "tail_silence"
        if candidate >= duration_ms - MIN_TAIL_REMAINDER_MS:
            return TrimResult(
                audio=audio,
                applied=False,
                reason="no_tail",
                cut_ms=0,
                **base,
            )

    if candidate < CUT_MIN_MS or candidate >= duration_ms:
        return TrimResult(
            audio=audio,
            applied=False,
            reason="cut_refused",
            cut_ms=0,
            **base,
        )
    trimmed, actual_cut = _cut_wav(audio, candidate)
    if actual_cut <= 0:
        return TrimResult(
            audio=audio,
            applied=False,
            reason="cut_refused",
            cut_ms=0,
            **base,
        )
    return TrimResult(
        audio=trimmed,
        applied=True,
        reason=reason,
        cut_ms=actual_cut,
        **base,
    )


__all__ = [
    "CONFIDENCE_MIN",
    "COVERAGE_MIN",
    "CUT_MIN_MS",
    "CUT_PAD_MS",
    "EXTRA_MIN_MS",
    "MIN_TAIL_REMAINDER_MS",
    "TERMINAL_CHARS",
    "TRIM_MODES",
    "WER_MAX",
    "TrimResult",
    "trim_segment",
]
