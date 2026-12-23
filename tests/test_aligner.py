"""GigaAM CTC aligner: lazy runtime, Alignment facts, no top-level heavy imports."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from helpers import wav_bytes

from tts_worker.aligner import Alignment, GigaamAligner, WordTiming
from tts_worker.errors import WorkerError


def test_aligner_module_does_not_import_heavy_runtime() -> None:
    import tts_worker.aligner  # noqa: F401

    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    assert "numpy" not in sys.modules


def test_alignment_defaults_are_backward_compatible() -> None:
    """Старый fake/aligner без v1.3-полей остаётся валидным Alignment."""

    words = (WordTiming(text="швы", start_ms=10, end_ms=100),)
    alignment = Alignment(words=words, wer=0.0)
    assert alignment.prompt_end_ms is None
    assert alignment.extra_words == ()
    assert alignment.head_extra == ()
    assert alignment.coverage is None
    assert alignment.confidence is None
    assert alignment.token_count == 0
    assert alignment.last_word_exact is False


def test_missing_runtime_is_visible_aligner_unavailable(tmp_path: Path) -> None:
    aligner = GigaamAligner(tmp_path / "gigaam-v3-ctc", "gigaam-v3-ctc@fake", device="cpu")
    with pytest.raises(WorkerError) as error:
        aligner.word_timestamps(wav_bytes(0.5), "Швы затянуты.", language="ru")
    assert error.value.code == "aligner_unavailable"


def test_normalize_text_preserves_short_i_and_strips_only_stress():
    from tts_worker.aligner import _normalize_text

    value = _normalize_text(
        "Бы́вший техни́ческий дире́ктор предста́вил со́бственный вэпээн."
    )
    assert value == "бывший технический директор представил собственный вэпээн"
    assert "бывшии" not in value and "техническии" not in value
    assert _normalize_text("Меня́й привы́чки из-за ограничений.") == "меняй привычки из за ограничений"


def test_alignment_window_falls_back_to_full_audio_when_prefix_too_short():
    from tts_worker.aligner import _alignment_max_frame, _min_frames

    # 57 символов target + повтор `ээ` = 58? Проверяем формулу на реальном target.
    target = list("бывший технический директор представил собственный вэпээн")
    minimum = _min_frames(target)
    assert minimum >= len(target)
    # greedy-префикс короче target (например, последнее слово не matched)
    assert _alignment_max_frame(180, 1000, len(target)) == 180
    # достаточный префикс остаётся префиксом (6000+200 мс = 155 кадров)
    assert _alignment_max_frame(180, 6000, len(target)) == 155
    # если даже полного аудио меньше target, fallback вернёт все доступные кадры
    assert _alignment_max_frame(120, 1000, len(target)) == 120
