"""trim_safe: гейты §5.3, WAV без ресемпла, head_extra не режется."""

from __future__ import annotations

import asyncio

import pytest
from helpers import (
    FakeAligner,
    FakeClock,
    FakeEngine,
    FakeNormalizer,
    contract_dir,
    load_json,
    wav_bytes,
)
from jsonschema import Draft202012Validator

from tts_worker.aligner import Alignment, WordTiming
from tts_worker.audio import read_audio_info
from tts_worker.engine import SynthesisTake
from tts_worker.errors import WorkerError
from tts_worker.handler import build_handler
from tts_worker.tail_trim import trim_segment


def _run(coro):
    return asyncio.run(coro)


def _job(**overrides) -> dict:
    payload = {
        "request_id": "3f6c2b7a-1d0e-4c55-9a77-2b1cd4a9e001",
        "text": "Швы затянуты.",
        "language": "ru",
        "voice": {"mode": "preset", "speaker_id": 0},
        "speed": 1.0,
        "takes": 1,
        "seed": None,
        "window": {"start": 0.0, "end": 2.0},
        "render": {"sample_rate": 48000, "channels": 2, "format": "wav"},
        "aligner": {"enabled": True, "word_timestamps": True, "trim": "safe"},
    }
    payload.update(overrides)
    return {"id": "trim-job", "input": payload}


def _alignment(
    *,
    prompt_end_ms: int | None = 400,
    extra_words: tuple[WordTiming, ...] = (),
    head_extra: tuple[WordTiming, ...] = (),
    coverage: float | None = 0.95,
    confidence: float | None = 0.9,
    wer: float | None = 0.05,
    wer_prompt: float | None = None,
    last_word_exact: bool = True,
    words: tuple[WordTiming, ...] | None = None,
) -> Alignment:
    if words is None:
        words = (WordTiming(text="швы", start_ms=80, end_ms=200), WordTiming(text="затянуты", start_ms=220, end_ms=400))
    return Alignment(
        words=words,
        wer=wer,
        prompt_end_ms=prompt_end_ms,
        extra_words=extra_words,
        head_extra=head_extra,
        coverage=coverage,
        confidence=confidence,
        token_count=12,
        last_word_exact=last_word_exact,
        wer_prompt=wer_prompt,
    )


# --- direct trim -------------------------------------------------------------


def test_trim_safe_cuts_extra_tail() -> None:
    audio = wav_bytes(2.0)
    result = trim_segment(
        audio,
        "Швы затянуты.",
        _alignment(extra_words=(WordTiming(text="лишнее", start_ms=600, end_ms=760),)),
        mode="safe",
    )
    assert result.applied is True
    assert result.reason == "extra_tail"
    assert result.cut_ms == 640
    assert result.extra_words_count == 1
    assert read_audio_info(result.audio).duration_seconds == pytest.approx(0.64, abs=1e-6)
    # Формат не менялся: 48 кГц stereo s16.
    info = read_audio_info(result.audio)
    assert (info.sample_rate, info.channels) == (48000, 2)


def test_trim_safe_extra_tail_uses_prompt_wer() -> None:
    # Полный WER высокий из-за лишнего хвоста, но WER участка промпта низкий:
    # safe обязан резать, иначе лишний хвост сам блокирует свою обрезку.
    result = trim_segment(
        wav_bytes(2.0),
        "Швы затянуты.",
        _alignment(
            wer=0.6,
            wer_prompt=0.05,
            extra_words=(WordTiming(text="лишнее", start_ms=600, end_ms=760),),
        ),
        mode="safe",
    )
    assert result.applied is True
    assert result.reason == "extra_tail"
    assert result.wer == 0.6
    assert result.wer_prompt == 0.05


def test_trim_safe_trims_tail_silence_without_extra() -> None:
    result = trim_segment(wav_bytes(2.0), "Швы затянуты.", _alignment(), mode="safe")
    assert result.applied is True
    assert result.reason == "tail_silence"
    assert result.cut_ms == 640
    assert result.extra_words == ()


def test_trim_safe_low_confidence_does_not_cut() -> None:
    result = trim_segment(
        wav_bytes(2.0),
        "Швы затянуты.",
        _alignment(confidence=0.5, extra_words=(WordTiming("лишнее", 600, 760),)),
        mode="safe",
    )
    assert result.applied is False
    assert result.reason == "low_confidence"
    assert result.audio == wav_bytes(2.0)
    assert result.cut_ms == 0


@pytest.mark.parametrize(
    "alignment,reason",
    [
        (_alignment(coverage=0.5), "low_coverage"),
        (_alignment(wer=0.5), "high_wer"),
        (_alignment(last_word_exact=False), "last_word_mismatch"),
        (_alignment(prompt_end_ms=None), "aligner_mismatch"),
    ],
)
def test_trim_safe_gates_are_visible(alignment: Alignment, reason: str) -> None:
    result = trim_segment(wav_bytes(2.0), "Швы затянуты.", alignment, mode="safe")
    assert result.applied is False
    assert result.reason == reason


def test_trim_safe_requires_terminal_punctuation() -> None:
    result = trim_segment(wav_bytes(2.0), "Швы затянуты", _alignment(), mode="safe")
    assert result.applied is False
    assert result.reason == "no_terminal"


def test_trim_safe_cuts_large_extra_tail_after_prompt() -> None:
    # Хвост длиннее 30 % дубля — это нормальный случай: режем после промпта.
    result = trim_segment(
        wav_bytes(2.0),
        "Швы затянуты.",
        _alignment(prompt_end_ms=1200, extra_words=(WordTiming("лишнее", 1400, 1600),)),
        mode="safe",
    )
    assert result.applied is True
    assert result.reason == "extra_tail"
    assert result.cut_ms == 1440


def test_trim_safe_does_not_cut_small_tail() -> None:
    """Малый хвост (< pad + remainder) не режется: иначе получается 0–20 мс тишины."""

    audio = wav_bytes(0.70)
    result = trim_segment(audio, "Швы затянуты.", _alignment(prompt_end_ms=400), mode="safe")
    assert result.applied is False
    assert result.reason == "no_tail"
    assert result.audio == audio


def test_trim_safe_does_not_cut_5afa52a4_like_boundary() -> None:
    """2d6 `5afa52a4`: prompt_end 2640 при duration 2760 — хвост не режется."""

    audio = wav_bytes(2.76)
    result = trim_segment(audio, "Швы затянуты.", _alignment(prompt_end_ms=2640), mode="safe")
    assert result.applied is False
    assert result.reason == "no_tail"
    assert result.audio == audio


def test_trim_pad_is_synchronized_with_verifier_tail() -> None:
    from tts_worker.tail_trim import CUT_PAD_MS, MIN_TAIL_REMAINDER_MS

    assert CUT_PAD_MS >= 200
    assert MIN_TAIL_REMAINDER_MS >= 60


def test_trim_safe_refuses_cut_at_or_after_end() -> None:
    result = trim_segment(
        wav_bytes(2.0),
        "Швы затянуты.",
        _alignment(prompt_end_ms=1900, extra_words=(WordTiming("лишнее", 1920, 2090),)),
        mode="safe",
    )
    assert result.applied is False
    assert result.reason == "cut_refused"


def test_trim_warn_never_cuts() -> None:
    result = trim_segment(
        wav_bytes(2.0),
        "Швы затянуты.",
        _alignment(extra_words=(WordTiming("лишнее", 600, 760),)),
        mode="warn",
    )
    assert result.applied is False
    assert result.reason == "warn"
    assert result.extra_words_count == 1
    assert result.cut_ms == 0


def test_trim_off_never_cuts() -> None:
    result = trim_segment(
        wav_bytes(2.0),
        "Швы затянуты.",
        _alignment(extra_words=(WordTiming("лишнее", 600, 760),)),
        mode="off",
    )
    assert result.applied is False
    assert result.reason == "off"
    assert result.audio == wav_bytes(2.0)


def test_head_extra_is_reported_but_not_cut() -> None:
    # Нет хвостовой тишины (duration == prompt_end), поэтому safe не режет.
    head = WordTiming(text="э", start_ms=0, end_ms=80)
    result = trim_segment(
        wav_bytes(0.42),
        "Швы затянуты.",
        _alignment(head_extra=(head,), prompt_end_ms=400),
        mode="safe",
    )
    assert result.applied is False
    assert result.reason == "no_tail"
    assert result.head_extra == (head,)
    # trim не имеет права трогать начало: audio байт-в-байт.
    assert result.audio == wav_bytes(0.42)


def test_trim_manual_mode_cuts_without_gates() -> None:
    result = trim_segment(
        wav_bytes(2.0),
        "Швы затянуты.",
        _alignment(coverage=0.2, confidence=0.1, wer=0.9, last_word_exact=False),
        mode="trim",
    )
    assert result.applied is True
    assert result.reason == "tail_silence"


def test_broken_wav_is_not_crashed_by_trim() -> None:
    result = trim_segment(b"not-a-wav", "Швы.", _alignment(), mode="safe")
    assert result.applied is False
    assert result.audio == b"not-a-wav"


# --- handler integration -----------------------------------------------------


def _handler(setup, *, engine=None, aligner=None):
    config, manifest, _models = setup
    return build_handler(
        config,
        manifest,
        engine or FakeEngine(),
        aligner or FakeAligner(),
        FakeNormalizer(),
        clock=FakeClock([10.0, 11.7]),
    )


def test_handler_trim_safe_cuts_segment_before_combine(setup) -> None:
    aligner = FakeAligner(
        words=(WordTiming("швы", 80, 200), WordTiming("затянуты", 220, 400)),
        prompt_end_ms=400,
        extra_words=(WordTiming("лишнее", 600, 760),),
        coverage=0.95,
        confidence=0.9,
        last_word_exact=True,
    )
    handler = _handler(setup, aligner=aligner)
    result = _run(handler(_job()))
    take = result["takes"][0]
    assert take["trim"]["applied"] is True
    assert take["trim"]["cut_ms"] == 640
    assert take["trim"]["reason"] == "extra_tail"
    assert take["duration_seconds"] == pytest.approx(0.64, abs=1e-6)
    assert take["words"] == [
        {"text": "швы", "start_ms": 80, "end_ms": 200},
        {"text": "затянуты", "start_ms": 220, "end_ms": 400},
    ]
    assert result["telemetry"]["aligner"]["version"] == "gigaam-v3-ctc@fake"
    assert result["telemetry"]["aligner"]["model_hash"].startswith("sha256:")
    Draft202012Validator(load_json(contract_dir() / "output.schema.json")).validate(result)


def test_handler_warn_keeps_audio_and_reports_extra(setup) -> None:
    aligner = FakeAligner(
        words=(WordTiming("швы", 80, 200),),
        prompt_end_ms=400,
        extra_words=(WordTiming("лишнее", 600, 760),),
        coverage=0.95,
        confidence=0.9,
        last_word_exact=True,
    )
    handler = _handler(setup, aligner=aligner)
    result = _run(handler(_job(aligner={"enabled": True, "word_timestamps": True, "trim": "warn"})))
    take = result["takes"][0]
    assert take["trim"]["applied"] is False
    assert take["trim"]["reason"] == "warn"
    assert take["trim"]["extra_words"][0]["text"] == "лишнее"
    assert take["duration_seconds"] == pytest.approx(2.0, abs=1e-6)


def test_handler_old_v12_payload_has_no_trim(setup) -> None:
    """Старый payload v1.2 без aligner.trim остаётся без trim-полей."""

    aligner = FakeAligner(prompt_end_ms=400, coverage=0.95, confidence=0.9, last_word_exact=True)
    handler = _handler(setup, aligner=aligner)
    result = _run(handler(_job(aligner={"enabled": True, "word_timestamps": True})))
    take = result["takes"][0]
    assert "trim" not in take
    assert "aligner" not in result["telemetry"]


def test_handler_bad_trim_mode_is_input_invalid(setup) -> None:
    handler = _handler(setup)
    with pytest.raises(WorkerError) as error:
        _run(handler(_job(aligner={"enabled": True, "word_timestamps": True, "trim": "aggressive"})))
    assert error.value.code == "input_invalid"


def test_multi_segment_trim_keeps_combine_and_word_offsets(setup) -> None:
    class SegmentEngine(FakeEngine):
        def synthesize(self, text: str, **kwargs):
            self.calls.append({"text": text, **kwargs})
            return [
                SynthesisTake(audio=wav_bytes(2.0), seed=kwargs.get("seed"))
                for _ in range(int(kwargs.get("takes", 1)))
            ]

    class SegmentAligner(FakeAligner):
        def word_timestamps(self, audio: bytes, text: str, *, language: str) -> Alignment:
            self.calls.append({"audio": audio, "text": text, "language": language})
            words = (WordTiming("слово", 80, 400),)
            extra = (WordTiming("лишнее", 600, 760),)
            return Alignment(
                words=words,
                wer=0.05,
                prompt_end_ms=400,
                extra_words=extra,
                head_extra=(),
                coverage=0.95,
                confidence=0.9,
                token_count=8,
                last_word_exact=True,
            )

    handler = _handler(setup, engine=SegmentEngine(), aligner=SegmentAligner())
    result = _run(
        handler(
            _job(
                text="До. [[pause:0.4]] после.",
                takes=1,
                aligner={"enabled": True, "word_timestamps": True, "trim": "safe"},
            )
        )
    )
    take = result["takes"][0]
    # 0.64 + 0.4 + 0.64 = 1.68; пауза вставлена после обрезанных сегментов.
    assert take["duration_seconds"] == pytest.approx(1.68, abs=1e-6)
    assert [word["start_ms"] for word in take["words"]] == [80, 1120]
    assert take["trim"]["segments"][0]["cut_ms"] == 640
    assert take["trim"]["segments"][1]["cut_ms"] == 640
