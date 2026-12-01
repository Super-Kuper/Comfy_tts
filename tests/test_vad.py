"""Silero VAD/кэш: source/prepared, cut policy, cache hit/corrupt, params_hash."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from helpers import (
    FakeReferenceDecoder,
    FakeReferenceDownloader,
    FakeVad,
    reference_bytes,
    reference_sha256,
)

from tts_worker.errors import WorkerError
from tts_worker.reference import prepare_reference
from tts_worker.vad import (
    ReferenceCache,
    SpeechIsland,
    cleanup_params_hash,
    speech_segments,
)

REFERENCE_URL = "https://files.example/voice/reference-001.wav?X-Amz-Signature=test"
REFERENCE_BYTES = reference_bytes(3.0)
REFERENCE_SHA = reference_sha256(REFERENCE_BYTES)


def _voice(**reference_overrides: object) -> dict:
    reference = {
        "url": REFERENCE_URL,
        "sha256": REFERENCE_SHA,
        "text": "Проверка голоса для клонирования.",
        "language": "ru",
        "prepared": False,
        "accept_cut": False,
    }
    reference.update(reference_overrides)
    return {"mode": "clone", "reference": reference}


def _prepare(voice: dict, *, vad=None, cache=None, decoder=None):
    return asyncio.run(
        prepare_reference(
            voice,
            downloader=FakeReferenceDownloader({REFERENCE_URL: REFERENCE_BYTES}),
            decoder=decoder or FakeReferenceDecoder(duration_seconds=2.5),
            vad=vad,
            cache=cache,
        )
    )


def test_vad_speech_segments_hysteresis_and_tail() -> None:
    # 10 кадров по 512 сэмплов = 0.32 с; речь с 2-го по 5-й кадр.
    probabilities = [0.0] * 10
    for index in (2, 3, 4):
        probabilities[index] = 0.95
    islands = speech_segments(
        probabilities,
        total_samples=10 * 512,
        min_speech_ms=60,
        min_silence_ms=30,
    )
    assert islands == [SpeechIsland(start_ms=64, end_ms=160)]


def test_accept_cut_changes_params_hash() -> None:
    assert cleanup_params_hash(REFERENCE_SHA, accept_cut=False) != cleanup_params_hash(
        REFERENCE_SHA, accept_cut=True
    )


def test_source_reference_runs_vad_and_caches(tmp_path: Path) -> None:
    vad = FakeVad(tail_silence_ms=700)
    cache = ReferenceCache(tmp_path / "cache", max_bytes=10_000_000)
    reference = _prepare(_voice(), vad=vad, cache=cache)

    assert len(vad.calls) == 1
    assert reference.prepared is False
    assert reference.cleanup is not None
    assert reference.cleanup.cut_policy == "ok"
    assert reference.cleanup.facts.tail_silence_ms == 700
    assert reference.cache_status == "miss"
    assert list((tmp_path / "cache").rglob("*.wav")), "cleaned WAV должен быть в кэше"


def test_cache_hit_does_not_run_vad_again(tmp_path: Path) -> None:
    vad = FakeVad(tail_silence_ms=700)
    cache = ReferenceCache(tmp_path / "cache", max_bytes=10_000_000)
    first = _prepare(_voice(), vad=vad, cache=cache)
    second = _prepare(_voice(), vad=vad, cache=cache)

    assert len(vad.calls) == 1, "второй job обязан взять cleaned из кэша"
    assert second.cache_status == "hit"
    assert second.cleanup is not None
    assert second.cleanup.cleaned_sha256 == first.cleanup.cleaned_sha256


def test_prepared_reference_skips_vad_and_cleanup(tmp_path: Path) -> None:
    vad = FakeVad()
    cache = ReferenceCache(tmp_path / "cache")
    reference = _prepare(_voice(prepared=True), vad=vad, cache=cache)
    assert vad.calls == []
    assert reference.prepared is True
    assert reference.cleanup is None


def test_source_without_vad_is_visible_reference_cleanup_unavailable() -> None:
    with pytest.raises(WorkerError) as error:
        _prepare(_voice(), vad=None)
    assert error.value.code == "reference_cleanup_unavailable"


def test_cut_below_50_rejects_without_accept(tmp_path: Path) -> None:
    vad = FakeVad(tail_silence_ms=20)
    cache = ReferenceCache(tmp_path / "cache")
    with pytest.raises(WorkerError) as error:
        _prepare(_voice(), vad=vad, cache=cache)
    assert error.value.code == "voiceover_reference_cut"
    assert not list((tmp_path / "cache").rglob("*.wav")), "reject не должен кэшировать"


def test_cut_below_50_with_accept_is_override(tmp_path: Path) -> None:
    vad = FakeVad(tail_silence_ms=20)
    cache = ReferenceCache(tmp_path / "cache")
    reference = _prepare(_voice(accept_cut=True), vad=vad, cache=cache)
    assert reference.cleanup is not None
    assert reference.cleanup.cut_policy == "override"
    assert reference.cleanup.accepted_cut is True


@pytest.mark.parametrize(
    "tail,policy",
    [(50, "warn"), (100, "warn"), (149, "warn"), (150, "ok"), (700, "ok")],
)
def test_cut_policy_boundaries(tmp_path: Path, tail: int, policy: str) -> None:
    cache = ReferenceCache(tmp_path / "cache")
    reference = _prepare(_voice(), vad=FakeVad(tail_silence_ms=tail), cache=cache)
    assert reference.cleanup is not None
    assert reference.cleanup.cut_policy == policy


def test_corrupt_cache_is_removed_and_vad_reruns(tmp_path: Path) -> None:
    vad = FakeVad(tail_silence_ms=700)
    cache = ReferenceCache(tmp_path / "cache")
    _prepare(_voice(), vad=vad, cache=cache)
    wav_path = next((tmp_path / "cache").rglob("*.wav"))
    wav_path.write_bytes(b"broken")
    second = _prepare(_voice(), vad=vad, cache=cache)
    assert len(vad.calls) == 2
    assert second.cleanup is not None
    assert not wav_path.exists() or wav_path.read_bytes() != b"broken"


def test_cache_is_scoped_by_accept_cut(tmp_path: Path) -> None:
    cache = ReferenceCache(tmp_path / "cache")
    _prepare(_voice(accept_cut=True), vad=FakeVad(tail_silence_ms=20), cache=cache)
    assert list((tmp_path / "cache").rglob("*.wav"))
    with pytest.raises(WorkerError):
        _prepare(_voice(accept_cut=False), vad=FakeVad(tail_silence_ms=20), cache=cache)
    # reject не перезаписывает кэш accept=true
    assert len(list((tmp_path / "cache").rglob("*.wav"))) == 1
