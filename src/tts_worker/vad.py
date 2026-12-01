"""Silero VAD 6.3 ONNX в воркере: очистка референса и кэш на томе.

Первый TTS-job с исходным референсом запускает VAD, обрезает края, дописывает
0.5 с тишины и кэширует cleaned-WAV на network volume по
``(sha256 источника, params_hash)``. Следующие job'ы берут кэш; при
``voice.reference.prepared=true`` VAD не запускается вовсе.

Тяжёлые зависимости (``onnxruntime``/``numpy``/``ffmpeg``) ленивые: тесты
подменяют VAD и кэш. Контракт v1.4, план —
``docs/tasks/2026-12-01-voice-vad-worker-cache.md`` §3.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess  # nosec B404 - ffmpeg вызывается с фиксированными аргументами
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import WorkerError

#: Версия VAD и параметры входят в ``params_hash``: смена модели/порогов
#: создаёт новую очистку, а не перезаписывает прежнюю.
VAD_VERSION = "silero-vad-6.3@onnx"
THRESHOLD = 0.5
MIN_SPEECH_MS = 250
MIN_SILENCE_MS = 100
SPEECH_PAD_MS = 30
TRIM_MARGIN_MS = 50
PAD_MS = 500
CUT_REJECT_MS = 50
CUT_WARN_MS = 150
MAX_REFERENCE_SECONDS = 15.0

REFERENCE_SAMPLE_RATE = 24000
VAD_SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64


def _vad_error(code: str, expected: str, actual: object) -> WorkerError:
    """Видимая ошибка VAD с ожиданием и фактом в сообщении."""

    return WorkerError(code, f"{expected}: {actual}")


@dataclass(frozen=True)
class SpeechIsland:
    """Речевой островок в миллисекундах от начала файла."""

    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class VadFacts:
    """Факты VAD: длительность, речь, хвост и островки."""

    duration_ms: int
    speech_ms: int
    speech_ratio: float
    tail_silence_ms: int
    ends_at_speech: bool
    islands: tuple[SpeechIsland, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": VAD_VERSION,
            "duration_ms": self.duration_ms,
            "speech_ms": self.speech_ms,
            "speech_ratio": round(self.speech_ratio, 4),
            "tail_silence_ms": self.tail_silence_ms,
            "ends_at_speech": self.ends_at_speech,
            "islands": [{"start_ms": item.start_ms, "end_ms": item.end_ms} for item in self.islands],
        }


@dataclass(frozen=True)
class CleanedReference:
    """Готовый cleaned-референс: WAV, факты и хеши для снимка/строки очистки."""

    data: bytes
    duration_seconds: float
    sample_rate: int
    channels: int
    facts: VadFacts
    trimmed_ms: int
    pad_ms: int
    source_sha256: str
    cleaned_sha256: str
    params_hash: str
    params: dict[str, Any] = field(default_factory=dict)
    cut_policy: str = "ok"
    accepted_cut: bool = False
    cache_status: str = "miss"

    @property
    def processing(self) -> dict[str, Any]:
        """Факты очистки для ``meta.reference.cleanup``/``processing``."""
        return {
            "vad_version": VAD_VERSION,
            "params_hash": self.params_hash,
            "pad_ms": self.pad_ms,
            "trimmed_ms": self.trimmed_ms,
            "duration_seconds": round(self.duration_seconds, 3),
            "source_sha256": self.source_sha256,
            "cleaned_sha256": self.cleaned_sha256,
            "cut_policy": self.cut_policy,
            "accepted_cut": self.accepted_cut,
            **self.facts.as_dict(),
        }


def _numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - зависимость образа API
        raise _vad_error("reference_cleanup_unavailable", "numpy в образе воркера для Silero VAD",
            "numpy не установлен",
        ) from exc
    return np


def cleanup_params(
    *,
    pad_ms: int = PAD_MS,
    max_seconds: float = MAX_REFERENCE_SECONDS,
    accept_cut: bool = False,
) -> dict[str, Any]:
    """Параметры очистки для ``params_hash`` (кроме длины аудио).

    ``accept_cut`` входит в ``params_hash``: смена разрешения на обрыв — новая
    очистка/строка кэша, файл и текст при этом не меняются.
    """

    return {
        "vad_version": VAD_VERSION,
        "threshold": THRESHOLD,
        "min_speech_ms": MIN_SPEECH_MS,
        "min_silence_ms": MIN_SILENCE_MS,
        "speech_pad_ms": SPEECH_PAD_MS,
        "trim_margin_ms": TRIM_MARGIN_MS,
        "pad_ms": int(pad_ms),
        "max_seconds": float(max_seconds),
        "accept_cut": bool(accept_cut),
    }


def cleanup_params_hash(
    source_sha256: str,
    *,
    pad_ms: int = PAD_MS,
    max_seconds: float = MAX_REFERENCE_SECONDS,
    accept_cut: bool = False,
) -> str:
    """Хеш параметров очистки + источника: ключ кэша cleaned-референса."""

    params = cleanup_params(pad_ms=pad_ms, max_seconds=max_seconds, accept_cut=accept_cut)
    return hashlib.sha256(
        (json.dumps(params, sort_keys=True, ensure_ascii=False) + source_sha256).encode("utf-8")
    ).hexdigest()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise _vad_error("reference_cleanup_unavailable", "ffmpeg в образе воркера для декодирования референса",
            "ffmpeg не найден",
        )
    return path


def decode_pcm(
    data: bytes,
    filename: str | None,
    *,
    sample_rate: int,
    codec: str,
    timeout_seconds: float = 30.0,
) -> Any:
    """Декодировать аудио в PCM mono через ffmpeg (f32le/s16le).

    Аргументы фиксированы, shell=False; временный файл нужен, потому что
    ffmpeg надёжно читает не все форматы из stdin. Ошибка декодера — видимый
    ``reference_invalid`` у вызывающего.
    """

    if not data:
        raise _vad_error("reference_invalid", "непустой аудиофайл", "0 байт")
    suffix = Path(filename or "reference.wav").suffix.lower()
    if suffix not in {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"}:
        suffix = ".wav"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as handle:
            handle.write(data)
            handle.flush()
            result = subprocess.run(  # nosec B603 - аргументы наши, shell=False
                [
                    _ffmpeg(),
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    handle.name,
                    "-ac",
                    "1",
                    "-ar",
                    str(int(sample_rate)),
                    "-f",
                    codec,
                    "-",
                ],
                capture_output=True,
                check=False,
                timeout=timeout_seconds,
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise _vad_error("reference_invalid", "ffmpeg декодирует референс",
            f"{type(exc).__name__}: {exc}",
        ) from exc
    if result.returncode != 0:
        raise _vad_error("reference_invalid", "WAV/FLAC/MP3/OGG, 16–48 кГц, 1–2 канала",
            (result.stderr or b"").decode("utf-8", "replace").strip()[:300] or "ffmpeg error",
        )
    if not result.stdout:
        raise _vad_error("reference_invalid", "непустой PCM", "ffmpeg вернул 0 байт")
    np = _numpy()
    if codec == "f32le":
        return np.frombuffer(result.stdout, dtype="<f4").copy()
    if codec == "s16le":
        return np.frombuffer(result.stdout, dtype="<i2").copy()
    raise _vad_error("reference_cleanup_unavailable", "f32le/s16le", codec)


def encode_wav(samples: Any, *, sample_rate: int) -> bytes:
    """PCM s16le mono WAV из numpy-массива с клиппингом."""

    np = _numpy()
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm)
    return buffer.getvalue()


def speech_segments(
    probabilities: list[float],
    *,
    total_samples: int,
    sample_rate: int = VAD_SAMPLE_RATE,
    threshold: float = THRESHOLD,
    min_speech_ms: int = MIN_SPEECH_MS,
    min_silence_ms: int = MIN_SILENCE_MS,
    speech_pad_ms: int = 0,
) -> list[SpeechIsland]:
    """Собрать островки речи из вероятностей VAD (hysteresis + min длительности).

    ``speech_pad_ms=0`` важен для хвоста: pad маскирует обрыв, поэтому
    ``tail_silence_ms`` считается по сырым границам. Паддинг применяется
    отдельно при обрезке.
    """

    window = WINDOW_SAMPLES
    min_speech = sample_rate * min_speech_ms / 1000.0
    min_silence = sample_rate * min_silence_ms / 1000.0
    negative = max(threshold - 0.15, 0.01)
    triggered = False
    start = 0
    temp_end = 0
    raw: list[tuple[int, int]] = []
    for index, probability in enumerate(probabilities):
        current = index * window
        if probability >= threshold and not triggered:
            triggered = True
            start = current
            temp_end = 0
            continue
        if not triggered:
            continue
        if probability < negative:
            if temp_end == 0:
                temp_end = current
            if current - temp_end >= min_silence:
                end = temp_end
                if end - start >= min_speech:
                    raw.append((start, end))
                triggered = False
                temp_end = 0
        else:
            temp_end = 0
    if triggered:
        end = total_samples
        if end - start >= min_speech:
            raw.append((start, end))
    if not raw:
        return []
    pad = int(sample_rate * speech_pad_ms / 1000.0)
    padded: list[tuple[int, int]] = []
    for start, end in raw:
        left = max(0, start - pad)
        right = min(total_samples, end + pad)
        if padded and left <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], right))
        else:
            padded.append((left, right))
    return [
        SpeechIsland(
            start_ms=round(left * 1000 / sample_rate),
            end_ms=round(right * 1000 / sample_rate),
        )
        for left, right in padded
    ]


class SileroOnnxVad:
    """Silero VAD 6.3 ONNX на CPU.

    ``onnxruntime``/``numpy`` импортируются лениво: тесты подменяют анализатор,
    а API без модели отвечает видимым ``reference_cleanup_unavailable``.
    """

    def __init__(
        self,
        model_path: str | Path,
        model_sha256: str = "",
        *,
        threshold: float = THRESHOLD,
        min_speech_ms: int = MIN_SPEECH_MS,
        min_silence_ms: int = MIN_SILENCE_MS,
        speech_pad_ms: int = SPEECH_PAD_MS,
    ) -> None:
        self._model_path = Path(model_path)
        self._model_sha256 = str(model_sha256 or "").strip().lower()
        self._threshold = float(threshold)
        self._min_speech_ms = int(min_speech_ms)
        self._min_silence_ms = int(min_silence_ms)
        self._speech_pad_ms = int(speech_pad_ms)
        self._session: Any | None = None
        self._np: Any | None = None

    def _load(self) -> tuple[Any, Any]:
        if self._session is not None and self._np is not None:
            return self._session, self._np
        try:
            import numpy as np
            import onnxruntime
        except ImportError as exc:  # pragma: no cover - зависимость образа API
            raise _vad_error("reference_cleanup_unavailable", "onnxruntime/numpy в образе API",
                str(exc),
            ) from exc
        if not self._model_path.is_file():
            raise _vad_error("reference_cleanup_unavailable", f"ONNX-модель {self._model_path}",
                "файл модели не найден",
            )
        actual = hashlib.sha256(self._model_path.read_bytes()).hexdigest()
        if self._model_sha256 and actual != self._model_sha256:
            raise _vad_error("reference_cleanup_unavailable", f"sha256 модели {self._model_sha256}",
                actual,
            )
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        session = onnxruntime.InferenceSession(
            str(self._model_path),
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )
        self._session = session
        self._np = np
        return session, np

    def _probabilities(self, pcm: Any) -> list[float]:
        session, np = self._load()
        data = np.asarray(pcm, dtype=np.float32).reshape(-1)
        total = int(data.size)
        if total <= 0:
            return []
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        inputs = {item.name for item in session.get_inputs()}
        probabilities: list[float] = []
        for start in range(0, total, WINDOW_SAMPLES):
            chunk = data[start : start + WINDOW_SAMPLES]
            if chunk.size < WINDOW_SAMPLES:
                chunk = np.pad(chunk, (0, WINDOW_SAMPLES - int(chunk.size)))
            value = np.concatenate([context, chunk.reshape(1, -1)], axis=1)
            feed: dict[str, Any] = {
                "input": value,
                "state": state,
                "sr": np.array(VAD_SAMPLE_RATE, dtype=np.int64),
            }
            # Имена входов pinned-модели фиксированы; оставляем запас на
            # переименование только для чтения, а не для подмены модели.
            feed = {name: feed[name] for name in feed if name in inputs}
            outputs = session.run(None, feed)
            probabilities.append(float(np.asarray(outputs[0]).reshape(-1)[0]))
            state = np.asarray(outputs[1], dtype=np.float32).reshape(2, 1, 128)
            context = value[:, -CONTEXT_SAMPLES:]
        return probabilities

    def analyze(self, pcm: Any, *, sample_rate: int = VAD_SAMPLE_RATE) -> VadFacts:
        """Факты VAD по PCM 16 кГц mono float32."""

        if int(sample_rate) != VAD_SAMPLE_RATE:
            raise _vad_error("reference_cleanup_unavailable", f"PCM {VAD_SAMPLE_RATE} Гц",
                sample_rate,
            )
        np = _numpy()
        data = np.asarray(pcm, dtype=np.float32).reshape(-1)
        total = int(data.size)
        duration_ms = round(total * 1000 / VAD_SAMPLE_RATE)
        probabilities = self._probabilities(data)
        islands = tuple(
            speech_segments(
                probabilities,
                total_samples=total,
                sample_rate=VAD_SAMPLE_RATE,
                threshold=self._threshold,
                min_speech_ms=self._min_speech_ms,
                min_silence_ms=self._min_silence_ms,
                speech_pad_ms=0,
            )
        )
        speech_ms = sum(item.duration_ms for item in islands)
        last_end = islands[-1].end_ms if islands else 0
        tail = max(0, duration_ms - last_end)
        return VadFacts(
            duration_ms=duration_ms,
            speech_ms=speech_ms,
            speech_ratio=(speech_ms / duration_ms) if duration_ms else 0.0,
            tail_silence_ms=tail,
            ends_at_speech=tail < CUT_WARN_MS,
            islands=islands,
        )

    def analyze_file(self, data: bytes, filename: str | None) -> VadFacts:
        pcm = decode_pcm(
            data,
            filename,
            sample_rate=VAD_SAMPLE_RATE,
            codec="f32le",
        )
        return self.analyze(pcm)

    def clean(
        self,
        data: bytes,
        filename: str | None,
        *,
        pad_ms: int = PAD_MS,
        max_seconds: float = MAX_REFERENCE_SECONDS,
        accept_cut: bool = False,
    ) -> CleanedReference:
        """Обрезать края и дописать тишину; вернуть WAV 24 кГц mono + факты."""

        facts = self.analyze_file(data, filename)
        if facts.duration_ms > round(float(max_seconds) * 1000):
            raise _vad_error(
                "reference_invalid",
                "длительность референса 1–15 с",
                f"{facts.duration_ms} мс",
            )
        if not facts.islands or facts.speech_ms <= 0:
            raise _vad_error("voiceover_reference_no_speech", "речь в референсе",
                f"speech_ms={facts.speech_ms}, duration_ms={facts.duration_ms}",
            )
        if facts.speech_ms < 1000:
            raise _vad_error("reference_invalid", "речь 1–15 с",
                f"speech_ms={facts.speech_ms}",
            )
        np = _numpy()
        pcm = decode_pcm(
            data,
            filename,
            sample_rate=REFERENCE_SAMPLE_RATE,
            codec="s16le",
        )
        total = int(pcm.size)
        if total <= 0:
            raise _vad_error("reference_invalid", "непустой PCM", "0 сэмплов")
        first = facts.islands[0].start_ms
        last = facts.islands[-1].end_ms
        start_sample = max(0, int((first - TRIM_MARGIN_MS) * REFERENCE_SAMPLE_RATE / 1000))
        end_sample = min(total, int((last + TRIM_MARGIN_MS) * REFERENCE_SAMPLE_RATE / 1000))
        if end_sample <= start_sample:
            raise _vad_error("reference_invalid", "непустой очищенный фрагмент",
                f"{start_sample}..{end_sample}",
            )
        trimmed = pcm[start_sample:end_sample].astype(np.float32) / 32768.0
        trimmed_ms = round(trimmed.size * 1000 / REFERENCE_SAMPLE_RATE)
        max_ms = round(float(max_seconds) * 1000)
        effective_pad = max(0, min(int(pad_ms), max_ms - trimmed_ms))
        pad_samples = round(effective_pad * REFERENCE_SAMPLE_RATE / 1000)
        if pad_samples > 0:
            trimmed = np.concatenate(
                [trimmed, np.zeros((pad_samples,), dtype=np.float32)]
            )
        wav = encode_wav(trimmed, sample_rate=REFERENCE_SAMPLE_RATE)
        source_sha = _sha256(data)
        params = cleanup_params(
            pad_ms=pad_ms, max_seconds=max_seconds, accept_cut=accept_cut
        )
        params_hash = cleanup_params_hash(
            source_sha, pad_ms=pad_ms, max_seconds=max_seconds, accept_cut=accept_cut
        )
        return CleanedReference(
            data=wav,
            duration_seconds=(trimmed.size / REFERENCE_SAMPLE_RATE),
            sample_rate=REFERENCE_SAMPLE_RATE,
            channels=1,
            facts=facts,
            trimmed_ms=trimmed_ms,
            pad_ms=effective_pad,
            source_sha256=source_sha,
            cleaned_sha256=_sha256(wav),
            params_hash=params_hash,
            params=params,
            cut_policy="ok",
            accepted_cut=bool(accept_cut),
            cache_status="miss",
        )


class ReferenceCache:
    """Кэш cleaned-референсов на network volume.

    Путь: ``<root>/<sha[:2]>/<sha>/<params_hash>.wav`` + ``.json``. Кэш — не
    замена сервисному хранению: он ускоряет первый батч/повторы, пока API не
    сохранил cleaned. Битый WAV/JSON удаляется и считается промахом; VAD
    перезапускается, факт остаётся видимым по отсутствию hit в тестах/логах.
    """

    def __init__(self, root: str | Path, *, max_bytes: int = 1024 * 1024 * 1024) -> None:
        self._root = Path(root)
        self._max_bytes = max(0, int(max_bytes))

    def paths(self, source_sha256: str, params_hash: str) -> tuple[Path, Path]:
        directory = self._root / source_sha256[:2] / source_sha256
        return directory / f"{params_hash}.wav", directory / f"{params_hash}.json"

    def get(self, source_sha256: str, params_hash: str) -> CleanedReference | None:
        wav_path, json_path = self.paths(source_sha256, params_hash)
        if not wav_path.is_file() or not json_path.is_file():
            return None
        try:
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            data = wav_path.read_bytes()
            if hashlib.sha256(data).hexdigest() != str(meta["cleaned_sha256"]):
                raise ValueError("cleaned sha mismatch")
            with wave.open(io.BytesIO(data), "rb") as handle:
                sample_rate = int(handle.getframerate())
                channels = int(handle.getnchannels())
                frames = int(handle.getnframes())
            duration = frames / float(sample_rate)
            if (
                int(meta["sample_rate"]) != sample_rate
                or int(meta["channels"]) != channels
                or abs(float(meta["duration_seconds"]) - duration) > 0.01
            ):
                raise ValueError("cached WAV facts mismatch")
            facts_data = dict(meta["facts"])
            islands = tuple(
                SpeechIsland(start_ms=int(item["start_ms"]), end_ms=int(item["end_ms"]))
                for item in facts_data.pop("islands", [])
            )
            facts = VadFacts(
                duration_ms=int(facts_data["duration_ms"]),
                speech_ms=int(facts_data["speech_ms"]),
                speech_ratio=float(facts_data["speech_ratio"]),
                tail_silence_ms=int(facts_data["tail_silence_ms"]),
                ends_at_speech=bool(facts_data["ends_at_speech"]),
                islands=islands,
            )
            return CleanedReference(
                data=data,
                duration_seconds=duration,
                sample_rate=sample_rate,
                channels=channels,
                facts=facts,
                trimmed_ms=int(meta["trimmed_ms"]),
                pad_ms=int(meta["pad_ms"]),
                source_sha256=source_sha256,
                cleaned_sha256=str(meta["cleaned_sha256"]),
                params_hash=str(meta["params_hash"]),
                params=dict(meta.get("params") or {}),
                cut_policy=str(meta.get("cut_policy") or "ok"),
                accepted_cut=bool(meta.get("accepted_cut", False)),
                cache_status="hit",
            )
        except Exception:
            for path in (wav_path, json_path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            return None

    def put(self, cleaned: CleanedReference) -> None:
        wav_path, json_path = self.paths(cleaned.source_sha256, cleaned.params_hash)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(wav_path, cleaned.data)
        meta = {
            "version": 1,
            "source_sha256": cleaned.source_sha256,
            "cleaned_sha256": cleaned.cleaned_sha256,
            "duration_seconds": cleaned.duration_seconds,
            "sample_rate": cleaned.sample_rate,
            "channels": cleaned.channels,
            "params_hash": cleaned.params_hash,
            "params": cleaned.params,
            "trimmed_ms": cleaned.trimmed_ms,
            "pad_ms": cleaned.pad_ms,
            "cut_policy": cleaned.cut_policy,
            "accepted_cut": cleaned.accepted_cut,
            "facts": cleaned.facts.as_dict(),
        }
        _atomic_write(
            json_path,
            json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"),
        )
        self.prune()

    def prune(self) -> None:
        """Удалить самые старые записи, если кэш больше лимита."""

        if self._max_bytes <= 0 or not self._root.is_dir():
            return
        entries = sorted(
            (path for path in self._root.rglob("*.wav") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
        )
        total = sum(path.stat().st_size for path in entries)
        for path in entries:
            if total <= self._max_bytes:
                break
            total -= path.stat().st_size
            for target in (path, path.with_suffix(".json")):
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass


def _atomic_write(path: Path, data: bytes) -> None:
    """Записать файл атомарно: временный файл рядом + ``os.replace``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    except Exception:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise


__all__ = [
    "CUT_REJECT_MS",
    "CUT_WARN_MS",
    "MAX_REFERENCE_SECONDS",
    "MIN_SILENCE_MS",
    "MIN_SPEECH_MS",
    "PAD_MS",
    "REFERENCE_SAMPLE_RATE",
    "SPEECH_PAD_MS",
    "THRESHOLD",
    "TRIM_MARGIN_MS",
    "VAD_SAMPLE_RATE",
    "VAD_VERSION",
    "CleanedReference",
    "ReferenceCache",
    "SileroOnnxVad",
    "SpeechIsland",
    "VadFacts",
        "cleanup_params",
    "cleanup_params_hash",
    "decode_pcm",
    "encode_wav",
    "speech_segments",
]
