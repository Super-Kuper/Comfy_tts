"""Handler v1.4: source → VAD/cache → reference_cleanup; prepared → no VAD."""

from __future__ import annotations

import asyncio
import copy

import pytest
from helpers import (
    FakeAligner,
    FakeClock,
    FakeEngine,
    FakeNormalizer,
    FakeReferenceDecoder,
    FakeReferenceDownloader,
    FakeStorage,
    FakeVad,
    contract_dir,
    load_json,
    reference_bytes,
    reference_sha256,
)
from jsonschema import Draft202012Validator

from tts_worker.errors import WorkerError
from tts_worker.handler import build_handler
from tts_worker.vad import ReferenceCache

REFERENCE_URL = "https://files.example/voice/reference-001.wav?X-Amz-Signature=test"
REFERENCE_BYTES = reference_bytes(3.0)
REFERENCE_SHA = reference_sha256(REFERENCE_BYTES)


def _run(coro):
    return asyncio.run(coro)


def _job(**reference_overrides) -> dict:
    payload = copy.deepcopy(load_json(contract_dir() / "examples" / "request.json")["input"])
    reference = {
        "url": REFERENCE_URL,
        "sha256": REFERENCE_SHA,
        "text": "Проверка голоса для клонирования.",
        "language": "ru",
        "prepared": False,
        "accept_cut": False,
    }
    reference.update(reference_overrides)
    payload["voice"] = {"mode": "clone", "reference": reference}
    return {"id": "cleanup-job", "input": payload}


def _handler(setup, *, storage=None, vad=None, cache=None):
    config, manifest, _models = setup
    return build_handler(
        config,
        manifest,
        FakeEngine(),
        FakeAligner(),
        FakeNormalizer(),
        storage=storage,
        clock=FakeClock([10.0, 11.7]),
        reference_downloader=FakeReferenceDownloader({REFERENCE_URL: REFERENCE_BYTES}),
        reference_decoder=FakeReferenceDecoder(duration_seconds=2.5),
        vad=vad or FakeVad(tail_silence_ms=700),
        reference_cache=cache,
    )


def _cache(tmp_path) -> ReferenceCache:
    return ReferenceCache(tmp_path / "reference-cache", max_bytes=10_000_000)


def test_source_job_returns_cleanup_and_telemetry(setup, tmp_path) -> None:
    storage = FakeStorage()
    vad = FakeVad(tail_silence_ms=700)
    handler = _handler(setup, storage=storage, vad=vad, cache=_cache(tmp_path))
    result = _run(handler(_job()))

    assert len(vad.calls) == 1
    cleanup = result["reference_cleanup"]
    assert cleanup["audio_b64"]
    assert "audio_url" not in cleanup
    assert cleanup["cut_policy"] == "ok"
    assert cleanup["accepted_cut"] is False
    assert cleanup["vad_version"] == "silero-vad-6.3@onnx"
    assert cleanup["duration_seconds"] == pytest.approx(2.5)
    assert storage.cleanup_uploads == []
    assert result["telemetry"]["reference_hash"] == REFERENCE_SHA
    assert result["telemetry"]["reference_cleanup"]["sha256"] == cleanup["sha256"]
    assert "audio_url" not in result["telemetry"]["reference_cleanup"]
    Draft202012Validator(load_json(contract_dir() / "output.schema.json")).validate(result)


def test_second_source_job_uses_cache_but_still_delivers_cleanup(setup, tmp_path) -> None:
    storage = FakeStorage()
    vad = FakeVad(tail_silence_ms=700)
    cache = _cache(tmp_path)
    handler = _handler(setup, storage=storage, vad=vad, cache=cache)
    first = _run(handler(_job()))
    second = _run(handler(_job()))

    assert len(vad.calls) == 1, "кэш обязан исключить второй VAD"
    assert first["reference_cleanup"]["sha256"] == second["reference_cleanup"]["sha256"]
    # cleaned отдаётся всегда, даже из кэша; typical cleaned WAV идёт inline.
    assert first["reference_cleanup"]["audio_b64"] == second["reference_cleanup"]["audio_b64"]
    assert storage.cleanup_uploads == []


def test_prepared_job_has_no_cleanup_and_no_vad(setup, tmp_path) -> None:
    storage = FakeStorage()
    vad = FakeVad()
    handler = _handler(setup, storage=storage, vad=vad, cache=_cache(tmp_path))
    result = _run(handler(_job(prepared=True)))
    assert vad.calls == []
    assert "reference_cleanup" not in result
    assert "reference_cleanup" not in result["telemetry"]
    assert storage.cleanup_uploads == []
    Draft202012Validator(load_json(contract_dir() / "output.schema.json")).validate(result)


def test_cut_below_50_without_accept_fails(setup, tmp_path) -> None:
    handler = _handler(
        setup,
        storage=FakeStorage(),
        vad=FakeVad(tail_silence_ms=20),
        cache=_cache(tmp_path),
    )
    with pytest.raises(WorkerError) as error:
        _run(handler(_job()))
    assert error.value.code == "voiceover_reference_cut"


def test_cut_below_50_with_accept_is_override(setup, tmp_path) -> None:
    handler = _handler(
        setup,
        storage=FakeStorage(),
        vad=FakeVad(tail_silence_ms=20),
        cache=_cache(tmp_path),
    )
    result = _run(handler(_job(accept_cut=True)))
    assert result["reference_cleanup"]["cut_policy"] == "override"
    assert result["reference_cleanup"]["accepted_cut"] is True


def test_cut_50_to_150_is_warn(setup, tmp_path) -> None:
    handler = _handler(
        setup,
        storage=FakeStorage(),
        vad=FakeVad(tail_silence_ms=100),
        cache=_cache(tmp_path),
    )
    result = _run(handler(_job()))
    assert result["reference_cleanup"]["cut_policy"] == "warn"
    assert result["reference_cleanup"]["ends_at_speech"] is True


def test_cleanup_without_storage_is_inline(setup, tmp_path) -> None:
    """Cleaned WAV fits inline, поэтому S3 для reference_cleanup не обязателен."""

    handler = _handler(
        setup, storage=None, vad=FakeVad(tail_silence_ms=700), cache=_cache(tmp_path)
    )
    result = _run(handler(_job()))
    cleanup = result["reference_cleanup"]
    assert cleanup["audio_b64"]
    assert "audio_url" not in cleanup
