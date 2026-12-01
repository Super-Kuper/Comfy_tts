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
