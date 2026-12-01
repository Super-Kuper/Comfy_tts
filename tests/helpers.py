"""Test helpers: WAV bytes, pinned manifest, fake engine/aligner/normalizer.

Tests need no GPU, no network, no torch and no runpod SDK: the engine, aligner,
normalizer and storage are injected fakes, exactly like the live worker injects
the pinned model callables.
"""

from __future__ import annotations

import hashlib
import io
import json
import wave
from pathlib import Path
from typing import Any, Callable, Sequence

from tts_worker.aligner import Alignment, WordTiming
from tts_worker.engine import SynthesisTake
from tts_worker.errors import WorkerError
from tts_worker.normalization import NormalizationResult
from tts_worker.reference import REFERENCE_SAMPLE_RATE, DecodedAudio

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contract"
DATA = ROOT / "data"
PIN = "a" * 40

# path under MODELS_ROOT -> (version, license, role)
MODELS: dict[str, tuple[str, str, str]] = {
    "qwen3-tts-1.7b/model.safetensors": ("qwen3-tts-12hz-1.7b@2026-01", "Apache-2.0", "engine"),
    "qwen3-tts-1.7b/config.json": ("qwen3-tts-12hz-1.7b@2026-01", "Apache-2.0", "support"),
    "gigaam-v3-ctc/pytorch_model.bin": ("gigaam-v3-ctc@2026-12-01", "MIT", "aligner"),
    "gigaam-v3-ctc/config.json": ("gigaam-v3-ctc@2026-12-01", "MIT", "support"),
    "silero-vad/silero_vad.onnx": ("silero-vad-6.3@onnx", "MIT", "vad"),
}


def contract_dir() -> Path:
    return CONTRACT


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def wav_bytes(
    duration_seconds: float = 2.0,
    *,
    sample_rate: int = 48000,
    channels: int = 2,
) -> bytes:
    """Valid silent PCM s16le WAV with the requested facts."""

    frames = max(0, int(round(float(duration_seconds) * sample_rate)))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * channels * frames)
    return buffer.getvalue()


def flac_bytes(
    duration_seconds: float = 2.0,
    *,
    sample_rate: int = 48000,
    channels: int = 2,
) -> bytes:
    """Minimal FLAC container with a STREAMINFO block (header facts only)."""

    total_samples = max(1, int(round(float(duration_seconds) * sample_rate)))
    packed = (sample_rate << 44) | ((channels - 1) << 41) | ((16 - 1) << 36) | total_samples
    streaminfo = (
        (4096).to_bytes(2, "big")
        + (4096).to_bytes(2, "big")
        + (0).to_bytes(3, "big")
        + (0).to_bytes(3, "big")
        + packed.to_bytes(8, "big")
        + b"\x00" * 16
    )
    header = bytes([0x80 | 0x00]) + len(streaminfo).to_bytes(3, "big")
    return b"fLaC" + header + streaminfo


def model_content(path: str) -> bytes:
    return f"weights:{path}".encode()


def model_sha(path: str) -> str:
    return hashlib.sha256(model_content(path)).hexdigest()


def manifest_line(path: str) -> str:
    version, license_id, role = MODELS[path]
    url = f"https://huggingface.co/example/repo/resolve/{PIN}/{path}"
    return "\t".join([path, url, model_sha(path), version, license_id, role])


def write_models(models_root: Path) -> Path:
    """Write fake model files and a matching pinned manifest; return manifest path."""

    lines = ["# test manifest", *[manifest_line(path) for path in MODELS]]
    for path in MODELS:
        target = models_root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(model_content(path))
    manifest_path = models_root.parent / "models-manifest.txt"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path


class FakeEngine:
    """Подменяет Qwen3-TTS: без GPU, записывает аргументы вызова."""

    engine_id = "qwen3_tts"

    def __init__(
        self,
        *,
        engine_version: str = "qwen3-tts-12hz-1.7b@fake",
        takes: Sequence[SynthesisTake] | Callable[..., Sequence[SynthesisTake]] | None = None,
    ) -> None:
        self.engine_version = engine_version
        self._takes = takes
        self.calls: list[dict[str, Any]] = []

    def synthesize(self, text: str, **kwargs: Any) -> list[SynthesisTake]:
        self.calls.append({"text": text, **kwargs})
        if callable(self._takes):
            return list(self._takes(text, **kwargs))
        if self._takes is not None:
            return list(self._takes)
        seed = kwargs.get("seed")
        return [
            SynthesisTake(audio=wav_bytes(2.0), seed=seed)
            for _ in range(int(kwargs.get("takes", 1)))
        ]


class FakeAligner:
    """Подменяет GigaAM-v3: слова из фразы, заданный WER, запись вызовов."""

    def __init__(
        self,
        *,
        aligner_version: str = "gigaam-v3-ctc@fake",
        words: Sequence[WordTiming] | None = None,
        wer: float | None = 0.0,
        prompt_end_ms: int | None = None,
        extra_words: Sequence[WordTiming] = (),
        head_extra: Sequence[WordTiming] = (),
        coverage: float | None = None,
        confidence: float | None = None,
        token_count: int = 0,
        last_word_exact: bool = False,
    ) -> None:
        self.aligner_version = aligner_version
        self._words = words
        self.wer = wer
        self._prompt_end_ms = prompt_end_ms
        self._extra_words = tuple(extra_words)
        self._head_extra = tuple(head_extra)
        self._coverage = coverage
        self._confidence = confidence
        self._token_count = token_count
        self._last_word_exact = last_word_exact
        self.calls: list[dict[str, Any]] = []

    def word_timestamps(self, audio: bytes, text: str, *, language: str) -> Alignment:
        self.calls.append({"audio": audio, "text": text, "language": language})
        if self._words is not None:
            words = tuple(self._words)
        else:
            words = tuple(
                WordTiming(text=word, start_ms=40 + 160 * index, end_ms=200 + 160 * index)
                for index, word in enumerate(text.split()[:4])
            )
        return Alignment(
            words=words,
            wer=self.wer,
            prompt_end_ms=self._prompt_end_ms,
            extra_words=self._extra_words,
            head_extra=self._head_extra,
            coverage=self._coverage,
            confidence=self._confidence,
            token_count=self._token_count,
            last_word_exact=self._last_word_exact,
        )


class FakeNormalizer:
    """Подменяет словарную нормализацию: фиксированный текст, запись вызовов."""

    def __init__(
        self,
        output: str | Callable[[str], str] | None = None,
    ) -> None:
        self._output = output
        self.calls: list[tuple[str, str]] = []

    def __call__(self, text: str, language: str) -> NormalizationResult:
        self.calls.append((text, language))
        if callable(self._output):
            result = self._output(text)
        elif self._output is not None:
            result = self._output
        else:
            result = text
        return NormalizationResult(text=result, version="normalizer@fake", applied=("fake",))


class FakeStorage:
    """Подменяет S3: запоминает загруженные байты и отдаёт presigned URL."""

    def __init__(self) -> None:
        self.uploads: list[tuple[bytes, str]] = []
        self.cleanup_uploads: list[tuple[bytes, str, str]] = []

    async def upload(self, data: bytes, content_type: str) -> str:
        self.uploads.append((data, content_type))
        return f"https://storage.example/voiceover/take-{len(self.uploads)}.wav?signature=test"

    async def upload_cleanup(
        self, data: bytes, source_sha256: str, params_hash: str
    ) -> str:
        self.cleanup_uploads.append((data, source_sha256, params_hash))
        return (
            "https://storage.example/reference-cleanup/"
            f"{source_sha256}/{params_hash}.wav?signature=test"
        )


class FakeClock:
    """Детерминированные секунды вместо time.monotonic."""

    def __init__(self, values: Sequence[float]) -> None:
        self._values = list(values)
        self.calls = 0

    def __call__(self) -> float:
        value = self._values[min(self.calls, len(self._values) - 1)]
        self.calls += 1
        return value


# --- Voice-clone reference fixtures (no network, no soundfile/librosa) --------


def reference_bytes(duration_seconds: float = 3.0) -> bytes:
    """Валидный по фактам WAV-референс: 24 кГц mono, нужная длительность."""

    return wav_bytes(duration_seconds, sample_rate=REFERENCE_SAMPLE_RATE, channels=1)


def reference_sha256(data: bytes | None = None) -> str:
    """sha256 референса в нижнем hex — форма контракта ``reference.sha256``."""

    return hashlib.sha256(reference_bytes() if data is None else data).hexdigest()


REFERENCE_PCM = object()


class FakeReferenceDownloader:
    """Подменяет httpx: отдаёт заданные байты и записывает URL."""

    def __init__(
        self,
        payloads: dict[str, bytes] | None = None,
        *,
        default: bytes | None = None,
        error: Exception | None = None,
    ) -> None:
        self._payloads = dict(payloads or {})
        self._default = default
        self._error = error
        self.urls: list[str] = []

    async def download(self, url: str) -> bytes:
        self.urls.append(url)
        if self._error is not None:
            raise self._error
        if url in self._payloads:
            return self._payloads[url]
        if self._default is not None:
            return self._default
        raise WorkerError("reference_invalid", "fake downloader: нет payload для URL")


class FakeReferenceDecoder:
    """Подменяет soundfile/librosa: отдаёт заданный PCM/длительность/частоту."""

    def __init__(
        self,
        *,
        pcm: Any = REFERENCE_PCM,
        sample_rate: int = REFERENCE_SAMPLE_RATE,
        duration_seconds: float = 3.0,
        error: Exception | None = None,
    ) -> None:
        self.pcm = pcm
        self.sample_rate = sample_rate
        self.duration_seconds = duration_seconds
        self.error = error
        self.calls: list[bytes] = []

    def decode(self, data: bytes) -> DecodedAudio:
        self.calls.append(data)
        if self.error is not None:
            raise self.error
        return DecodedAudio(
            pcm=self.pcm,
            sample_rate=self.sample_rate,
            duration_seconds=self.duration_seconds,
        )


class FakeVad:
    """Подменяет Silero VAD: cleaned WAV + факты, запись вызовов."""

    def __init__(
        self,
        *,
        cleaned_bytes: bytes | None = None,
        tail_silence_ms: int = 700,
        speech_ms: int = 2000,
        duration_ms: int = 2700,
        error: Exception | None = None,
    ) -> None:
        self._cleaned_bytes = cleaned_bytes or wav_bytes(
            2.5, sample_rate=24000, channels=1
        )
        self._tail_silence_ms = tail_silence_ms
        self._speech_ms = speech_ms
        self._duration_ms = duration_ms
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def clean(self, data: bytes, filename: str | None, *, accept_cut: bool = False):
        from tts_worker.reference import sha256_bytes
        from tts_worker.vad import (
            CleanedReference,
            SpeechIsland,
            VadFacts,
            cleanup_params,
            cleanup_params_hash,
        )

        self.calls.append(
            {"data": data, "filename": filename, "accept_cut": accept_cut}
        )
        if self._error is not None:
            raise self._error
        source_sha = sha256_bytes(data)
        cleaned_sha = sha256_bytes(self._cleaned_bytes)
        facts = VadFacts(
            duration_ms=self._duration_ms,
            speech_ms=self._speech_ms,
            speech_ratio=self._speech_ms / max(1, self._duration_ms),
            tail_silence_ms=self._tail_silence_ms,
            ends_at_speech=self._tail_silence_ms < 150,
            islands=(
                SpeechIsland(start_ms=0, end_ms=self._speech_ms),
            ),
        )
        return CleanedReference(
            data=self._cleaned_bytes,
            duration_seconds=2.5,
            sample_rate=24000,
            channels=1,
            facts=facts,
            trimmed_ms=self._speech_ms,
            pad_ms=500,
            source_sha256=source_sha,
            cleaned_sha256=cleaned_sha,
            params_hash=cleanup_params_hash(source_sha, accept_cut=accept_cut),
            params=cleanup_params(accept_cut=accept_cut),
            cut_policy="ok",
            accepted_cut=accept_cut,
        )
