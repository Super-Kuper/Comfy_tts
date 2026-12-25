"""GigaAM-v3 CTC aligner: forced alignment, words/WER and trim facts.

The live aligner is pinned **GigaAM-v3 CTC** (`gigaam-v3-ctc`, MIT). CTC
posteriors give frame-level alignment of the normalized phrase, so the worker
knows the exact end of the last prompt word; the greedy hypothesis supplies the
words after it (`extra_words`) and before it (`head_extra`). This is a QC/trim
hook, not a TTS-model timing source: Qwen3-TTS has no native word timings.

Heavy imports (``torch``/``transformers``/``numpy``/``soundfile``/``librosa``)
are lazy: importing ``tts_worker.aligner`` and the GPU-free test suite must not
require them. Tests inject ``FakeAligner``; a missing runtime is a visible
``aligner_unavailable``, never silently empty words.
"""

from __future__ import annotations

import io
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from .errors import WorkerError

#: GigaAM-v3 encoder frame = 16 kHz / hop 160 * subsampling 4 = 40 ms.
FRAME_MS = 40.0
CTC_SAMPLE_RATE = 16000
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class WordTiming:
    """Слово с абсолютными миллисекундами от начала дубля."""

    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class Alignment:
    """Результат выравнивания: слова, WER и факты для ``trim_safe``.

    ``words`` — слова **промпта** с таймингами из forced alignment (для
    субтитров). ``extra_words``/``head_extra`` — лишние слова greedy-гипотезы
    после/до последнего сопоставленного слова промпта. ``prompt_end_ms`` —
    конец последнего слова промпта; ``None`` у старых/фейковых aligner'ов, и
    тогда ``tail_trim`` ничего не режет.
    """

    words: tuple[WordTiming, ...]
    wer: float | None
    prompt_end_ms: int | None = None
    extra_words: tuple[WordTiming, ...] = ()
    head_extra: tuple[WordTiming, ...] = ()
    coverage: float | None = None
    confidence: float | None = None
    token_count: int = 0
    last_word_exact: bool = False
    #: WER по участку до последнего слова промпта (без extra_tail). Именно он
    #: идёт в trim_safe: лишний хвост не должен сам блокировать свою обрезку.
    wer_prompt: float | None = None
    #: OOV-токены промпта (числа/латиница/символы вне CTC-словаря): GigaAM их
    #: не слышит; они не должны быть причиной ложного low_coverage/block.
    oov_tokens: tuple[str, ...] = ()


class WordAligner(Protocol):
    """Контракт aligner'а: байты WAV + фраза → слова и WER."""

    aligner_version: str

    def word_timestamps(self, audio: bytes, text: str, *, language: str) -> Alignment:
        ...


#: Stress marks, которые допустимы в TTS-тексте; их снимаем перед CTC.
#: Остальные combining-знаки не трогаем: NFKD-разложение `й` = `и` + breve
#: раньше превращало `бывший` в `бывшии` и ломало точечный матчинг слов.
_STRESS_MARKS = frozenset({"\u0301", "\u0300", "\u0304"})


def _normalize_text(text: str) -> str:
    """Нормализовать текст для CTC: NFKC, lower, ё→е, только stress-марки, без пунктуации."""

    value = unicodedata.normalize("NFKC", str(text or "")).lower().replace("ё", "е")
    value = "".join(char for char in value if char not in _STRESS_MARKS)
    value = unicodedata.normalize("NFC", value)
    value = "".join(char if char.isalpha() else " " for char in value)
    return _SPACE_RE.sub(" ", value).strip()


def _min_frames(target: Sequence[int]) -> int:
    """Минимум CTC-кадров для target: символы + blank между одинаковыми."""

    return len(target) + sum(1 for left, right in zip(target, target[1:]) if left == right)


def _alignment_max_frame(frames: int, prompt_end_hyp: int | None, target_len: int) -> int:
    """Окно Viterbi: greedy-префикс + 200 мс, но не меньше минимума для target.

    Если последнее слово промпта не matched (или greedy-гипотеза короче),
    обрезка по префиксу делает Viterbi неразрешимым. В этом случае выравниваем
    по полному аудио: лучше не обрезать хвост, чем упасть в aligner_mismatch.
    """

    usable = max(0, int(frames))
    min_frames = _min_frames([0] * target_len) if target_len else 0
    prefix = usable
    if prompt_end_hyp is not None:
        prefix = min(usable, int(math.ceil((int(prompt_end_hyp) + 200) / FRAME_MS)))
    if prefix < min_frames:
        return usable
    return prefix


def _prompt_text(text: str, vocab: Sequence[str]) -> str:
    """Оставить в нормализованном тексте только символы CTC-словаря."""

    allowed = set(vocab)
    filtered = "".join(char if char in allowed or char == " " else " " for char in _normalize_text(text))
    return _SPACE_RE.sub(" ", filtered).strip()


def _oov_tokens(text: str, vocab: Sequence[str]) -> tuple[str, ...]:
    """Токены промпта, которые GigaAM CTC не может выровнять (OOV).

    Числа, латиница/англицизмы, символы вне CTC-словаря. Именно они дают
    ложные low_coverage/high_wer; вердикт auto-accept принимает Whisper.
    """
    allowed = set(vocab)
    raw = re.findall(r"[A-Za-zА-Яа-яЁё0-9]+(?:-[A-Za-zА-Яа-яЁё0-9]+)*", str(text or ""))
    result: list[str] = []
    for token in raw:
        normalized = _normalize_text(token)
        latin_or_digit = any((char.isascii() and char.isalpha()) or char.isdigit() for char in token)
        if not normalized:
            if latin_or_digit:
                result.append(token)
            continue
        outside = any(char not in allowed and char != " " for char in normalized)
        if latin_or_digit or outside:
            result.append(token)
    return tuple(dict.fromkeys(result))


def _edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Левенштейн по словам; чистая функция для WER/coverage."""

    previous = list(range(len(right) + 1))
    for row, left_word in enumerate(left, start=1):
        current = [row]
        for column, right_word in enumerate(right, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (0 if left_word == right_word else 1),
                )
            )
        previous = current
    return previous[-1]


def _align_words(
    prompt_words: Sequence[str], hypothesis_words: Sequence[str]
) -> tuple[list[tuple[int, int]], float, bool]:
    """DP-выравнивание слов промпта и гипотезы.

    Возвращает ``(matches, coverage, last_word_exact)``. ``matches`` — пары
    ``(prompt_index, hypothesis_index)`` только для **точных** совпадений;
    замены/пропуски снижают coverage и не дают права резать. Последнее слово
    промпта считается точным только при точном совпадении с каким-либо словом
    гипотезы (не заменой).
    """

    rows, columns = len(prompt_words), len(hypothesis_words)
    if not rows or not columns:
        return [], 0.0, False
    # cost[i][j] — минимальная стоимость выравнивания первых i/j слов.
    cost = [[0] * (columns + 1) for _ in range(rows + 1)]
    for index in range(1, rows + 1):
        cost[index][0] = index
    for index in range(1, columns + 1):
        cost[0][index] = index
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            replace = 0 if prompt_words[i - 1] == hypothesis_words[j - 1] else 1
            cost[i][j] = min(
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
                cost[i - 1][j - 1] + replace,
            )
    matches: list[tuple[int, int]] = []
    i, j = rows, columns
    while i > 0 and j > 0:
        if prompt_words[i - 1] == hypothesis_words[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            matches.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    matches.reverse()
    matched_prompt = {index for index, _ in matches}
    coverage = len(matched_prompt) / max(1, rows)
    last_exact = (rows - 1) in matched_prompt
    return matches, coverage, last_exact


def _prompt_words(prompt: str, vocab: Sequence[str]) -> list[str]:
    """Слова нормализованного промпта (тот же фильтр, что target)."""

    allowed = set(vocab)
    words: list[str] = []
    current: list[str] = []
    for char in prompt:
        if char in allowed and not char.isspace():
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _ctc_greedy(
    log_probs: Any, vocab: Sequence[str], blank_id: int
) -> tuple[list[tuple[int, int]], str]:
    """CTC greedy: токены ``(id, frame)`` без повторов и blank."""

    import numpy as np

    labels = np.argmax(log_probs, axis=1)
    tokens: list[tuple[int, int]] = []
    previous = blank_id
    for frame, label in enumerate(labels.tolist()):
        label = int(label)
        if label != blank_id and label != previous:
            tokens.append((label, frame))
        previous = label
    text = "".join(vocab[token] for token, _frame in tokens if 0 <= token < len(vocab))
    return tokens, text


def _tokens_to_words(tokens: Sequence[tuple[int, int]], vocab: Sequence[str]) -> list[WordTiming]:
    """Сгруппировать CTC-символы в слова по пробелам с таймингами кадров."""

    words: list[WordTiming] = []
    current: list[str] = []
    start_frame: int | None = None
    last_frame: int | None = None
    for token, frame in tokens:
        char = vocab[token] if 0 <= token < len(vocab) else ""
        if not char:
            continue
        if char.isspace():
            if current and start_frame is not None and last_frame is not None:
                words.append(
                    WordTiming(
                        text="".join(current),
                        start_ms=int(round(start_frame * FRAME_MS)),
                        end_ms=int(round((last_frame + 1) * FRAME_MS)),
                    )
                )
            current = []
            start_frame = None
            last_frame = None
            continue
        if start_frame is None:
            start_frame = frame
        current.append(char)
        last_frame = frame
    if current and start_frame is not None and last_frame is not None:
        words.append(
            WordTiming(
                text="".join(current),
                start_ms=int(round(start_frame * FRAME_MS)),
                end_ms=int(round((last_frame + 1) * FRAME_MS)),
            )
        )
    return words


def _ctc_forced_align(
    log_probs: Any, target: Sequence[int], blank_id: int
) -> tuple[list[tuple[int, int]], float]:
    """Viterbi forced alignment CTC для последовательности символов.

    Возвращает ``(spans, confidence)``: ``spans[i] = (target_index,
    start_frame, end_frame)`` и среднюю вероятность CTC на aligned-кадрах.
    Пустой/неразрешимый путь — ``aligner_mismatch``.
    """

    frames, classes = int(log_probs.shape[0]), int(log_probs.shape[1])
    length = len(target)
    if frames <= 0 or length <= 0:
        raise WorkerError("aligner_mismatch", "forced alignment: пустой target или кадры")
    if any(token < 0 or token >= classes or token == blank_id for token in target):
        raise WorkerError("aligner_mismatch", "forced alignment: символ вне CTC-словаря")
    states = 2 * length + 1
    negative = -1e30
    alpha = [[negative] * states for _ in range(frames)]
    back = [[-1] * states for _ in range(frames)]

    def state_id(state: int) -> int:
        return blank_id if state % 2 == 0 else target[state // 2]

    alpha[0][0] = float(log_probs[0, blank_id])
    if states > 1:
        alpha[0][1] = float(log_probs[0, target[0]])
    for frame in range(1, frames):
        for state in range(states):
            best = negative
            best_previous = -1
            if alpha[frame - 1][state] > best:
                best = alpha[frame - 1][state]
                best_previous = state
            if state >= 1 and alpha[frame - 1][state - 1] > best:
                best = alpha[frame - 1][state - 1]
                best_previous = state - 1
            if (
                state >= 2
                and state % 2 == 1
                and target[state // 2] != target[state // 2 - 1]
                and alpha[frame - 1][state - 2] > best
            ):
                best = alpha[frame - 1][state - 2]
                best_previous = state - 2
            if best_previous >= 0:
                alpha[frame][state] = best + float(log_probs[frame, state_id(state)])
                back[frame][state] = best_previous

    end = states - 1
    if states >= 2 and alpha[frames - 1][states - 2] > alpha[frames - 1][end]:
        end = states - 2
    if alpha[frames - 1][end] <= negative / 2:
        raise WorkerError("aligner_mismatch", "forced alignment: нет допустимого пути")

    states_path = [0] * frames
    state = end
    for frame in range(frames - 1, -1, -1):
        states_path[frame] = state
        if frame > 0:
            state = back[frame][state]
            if state < 0:
                raise WorkerError("aligner_mismatch", "forced alignment: разорванный путь")

    spans: list[tuple[int, int, int]] = []
    probabilities: list[float] = []
    for index in range(length):
        target_state = 2 * index + 1
        aligned = [frame for frame, state in enumerate(states_path) if state == target_state]
        if not aligned:
            raise WorkerError("aligner_mismatch", "forced alignment: символ без кадров")
        spans.append((index, aligned[0], aligned[-1]))
        token_id = target[index]
        probabilities.extend(
            math.exp(float(log_probs[frame, token_id])) for frame in aligned
        )
    confidence = sum(probabilities) / len(probabilities) if probabilities else 0.0
    return spans, max(0.0, min(1.0, confidence))


def _spans_to_words(
    text: str, spans: Sequence[tuple[int, int, int]]
) -> tuple[WordTiming, ...]:
    """Сгруппировать aligned-символы в слова по пробелам."""

    words: list[WordTiming] = []
    current: list[str] = []
    start_frame: int | None = None
    last_frame: int | None = None
    for index, start, end in spans:
        if index >= len(text):
            continue
        char = text[index]
        if char == " ":
            if current and start_frame is not None and last_frame is not None:
                words.append(
                    WordTiming(
                        text="".join(current),
                        start_ms=int(round(start_frame * FRAME_MS)),
                        end_ms=int(round((last_frame + 1) * FRAME_MS)),
                    )
                )
            current = []
            start_frame = None
            last_frame = None
            continue
        if start_frame is None:
            start_frame = start
        current.append(char)
        last_frame = end
    if current and start_frame is not None and last_frame is not None:
        words.append(
            WordTiming(
                text="".join(current),
                start_ms=int(round(start_frame * FRAME_MS)),
                end_ms=int(round((last_frame + 1) * FRAME_MS)),
            )
        )
    return tuple(words)


class GigaamAligner:
    """GigaAM-v3 CTC (MIT): lazy load from the pinned volume directory.

    ``aligner_version`` comes from the pinned manifest row
    (``gigaam-v3-ctc@2026-12-01``). The model is loaded once per process; the
    CTC config is charwise, so no ``tokenizer.model`` is required. Missing
    runtime/model is a visible ``aligner_unavailable`` — never empty words.
    """

    def __init__(self, model_dir: Path, aligner_version: str, *, device: str = "cuda") -> None:
        self._model_dir = Path(model_dir)
        self.aligner_version = aligner_version
        self._device = device
        self._model: Any | None = None
        self._torch: Any | None = None
        self._np: Any | None = None
        self._vocab: tuple[str, ...] | None = None
        self._blank_id: int | None = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import numpy as np
            import torch
            from transformers import AutoModel
        except ImportError as exc:  # pragma: no cover - runtime image dependency
            raise WorkerError(
                "aligner_unavailable",
                f"GigaAM CTC runtime (torch/transformers/numpy) не установлен: {exc}",
            ) from exc
        if not self._model_dir.is_dir():
            raise WorkerError(
                "aligner_unavailable",
                f"каталог GigaAM CTC не найден на томе: {self._model_dir}",
            )
        # Pinned modeling_gigaam.py импортирует pyannote внутри
        # ``segment_audio_file``; ``AutoModel`` проверяет этот импорт и требует
        # pyannote даже для короткого CTC-выравнивания. Грузим pinned-класс
        # напрямую из файла тома — без pyannote и без проверки dynamic module.
        try:
            import importlib.util
            import sys

            module_path = self._model_dir / "modeling_gigaam.py"
            spec = importlib.util.spec_from_file_location(
                "gigaam_pinned_modeling", module_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"не читается {module_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules.setdefault("gigaam_pinned_modeling", module)
            spec.loader.exec_module(module)
            model = module.GigaAMModel.from_pretrained(
                str(self._model_dir),
                local_files_only=True,
            )
        except Exception as direct_exc:  # noqa: BLE001
            try:
                model = AutoModel.from_pretrained(
                    str(self._model_dir),
                    trust_remote_code=True,
                    local_files_only=True,
                )
            except Exception as exc:  # noqa: BLE001 - visible model-load failure
                raise WorkerError(
                    "aligner_unavailable",
                    f"GigaAM CTC не загрузился из {self._model_dir}: "
                    f"{type(exc).__name__}: {exc} (direct: {type(direct_exc).__name__}: {direct_exc})",
                ) from exc
        try:
            torch_device = torch.device(str(self._device or "cuda"))
            if torch_device.type == "cuda" and not torch.cuda.is_available():
                torch_device = torch.device("cpu")
            model.to(torch_device)
            model.eval()
        except Exception as exc:  # noqa: BLE001
            raise WorkerError(
                "aligner_unavailable",
                f"GigaAM CTC не перенесён на устройство {self._device}: {type(exc).__name__}: {exc}",
            ) from exc
        self._model = model
        self._torch = torch
        self._np = np
        self._device = str(torch_device)
        return model

    def _vocabulary(self, model: Any) -> tuple[tuple[str, ...], int]:
        if self._vocab is not None and self._blank_id is not None:
            return self._vocab, self._blank_id
        decoding = getattr(getattr(model, "model", None), "decoding", None)
        tokenizer = getattr(decoding, "tokenizer", None)
        vocab = getattr(tokenizer, "vocab", None)
        if not vocab:
            raise WorkerError(
                "aligner_unavailable",
                "GigaAM CTC: charwise vocabulary не найдена в decoding.tokenizer",
            )
        self._vocab = tuple(str(char) for char in vocab)
        self._blank_id = len(self._vocab)
        return self._vocab, self._blank_id

    def _decode_audio(self, audio: bytes) -> Any:
        try:
            import librosa
            import numpy as np
            import soundfile as sf
        except ImportError as exc:  # pragma: no cover - runtime image dependency
            raise WorkerError(
                "aligner_unavailable",
                f"soundfile/librosa/numpy не установлены: {exc}",
            ) from exc
        try:
            pcm, sample_rate = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        except Exception as exc:  # noqa: BLE001
            raise WorkerError("aligner_mismatch", f"aligner: WAV не декодируется: {exc}") from exc
        if not pcm.size:
            raise WorkerError("aligner_mismatch", "aligner: пустой WAV")
        mono = pcm.mean(axis=1) if pcm.shape[1] > 1 else pcm[:, 0]
        if int(sample_rate) != CTC_SAMPLE_RATE:
            mono = librosa.resample(
                mono, orig_sr=int(sample_rate), target_sr=CTC_SAMPLE_RATE
            )
        return np.ascontiguousarray(mono, dtype=np.float32)

    def _infer(self, mono: Any) -> tuple[Any, int]:
        model = self._load()
        torch = self._torch
        assert torch is not None
        device = torch.device(str(self._device))
        tensor = torch.from_numpy(mono).unsqueeze(0)
        parameters = next(model.parameters(), None)
        dtype = parameters.dtype if parameters is not None else torch.float32
        if device.type == "cpu":
            tensor = tensor.float()
        else:
            tensor = tensor.to(dtype)
        tensor = tensor.to(device)
        length = torch.tensor([tensor.shape[-1]], device=device)
        try:
            with torch.inference_mode():
                # Мел-фронтенд всегда в float32: SpecScaler делает
                # ``log(mel.clamp(1e-9, 1e9))``, а под CUDA-autocast mel
                # приходит в fp16 — clamp 1e9 переполняет fp16 в inf, и CTC
                # выдаёт пустую гипотезу (живой aligner_mismatch на GPU).
                # Энкодер/голову держим под autocast вместе, чтобы Conv1d
                # головы получил ту же fp16-точность, что и выход энкодера.
                features, feature_lengths = model.model.preprocessor(tensor, length)
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        encoded, encoded_len = model.model.encoder(
                            features, feature_lengths
                        )
                        log_probs = model.model.head(encoder_output=encoded)
                else:
                    encoded, encoded_len = model.model.encoder(
                        features, feature_lengths
                    )
                    log_probs = model.model.head(encoder_output=encoded)
        except WorkerError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise WorkerError(
                "aligner_unavailable",
                f"GigaAM CTC inference: {type(exc).__name__}: {exc}",
            ) from exc
        return log_probs[0].float().cpu().numpy(), int(encoded_len[0])

    def word_timestamps(self, audio: bytes, text: str, *, language: str) -> Alignment:
        if not isinstance(audio, (bytes, bytearray)) or not audio:
            raise WorkerError("aligner_mismatch", "aligner: пустой WAV")
        mono = self._decode_audio(bytes(audio))
        log_probs, encoded_len = self._infer(mono)
        frames = min(int(log_probs.shape[0]), int(encoded_len))
        if frames <= 0:
            raise WorkerError("aligner_mismatch", "aligner: нет акустических кадров")
        log_probs = log_probs[:frames]
        model = self._load()
        vocab, blank_id = self._vocabulary(model)
        oov_tokens = _oov_tokens(text, vocab)
        prompt = _prompt_text(text, vocab)
        if not prompt:
            # Все слова — OOV (числа/латиница): не превращаем это в постоянный
            # aligner_mismatch; возвращаем пустое выравнивание, tail_check
            # независимо проверит хвост, а verifier решит по Whisper.
            return Alignment(
                words=(),
                wer=None,
                prompt_end_ms=None,
                coverage=None,
                confidence=None,
                token_count=0,
                last_word_exact=False,
                wer_prompt=None,
                oov_tokens=oov_tokens,
            )

        tokens, _hypothesis = _ctc_greedy(log_probs, vocab, blank_id)
        hypothesis_words = _tokens_to_words(tokens, vocab)
        target = [vocab.index(char) for char in prompt if char in vocab]
        # Сначала greedy-слова: они дают, где заканчивается **реально
        # произнесённый** промпт. Forced alignment по всему дублю растянул бы
        # prompt на лишний хвост (CTC обязан покрыть все кадры), поэтому
        # выравниваем только префикс до конца последнего matched-слова + 200 мс.
        hypothesis_for_match = [word.text for word in hypothesis_words]
        prompt_words_raw = _prompt_words(prompt, vocab)
        prompt_texts = [text for text in prompt_words_raw]
        if not prompt_texts:
            raise WorkerError("aligner_mismatch", "aligner: пустой текст промпта для CTC")
        matches, coverage, last_word_exact = _align_words(prompt_texts, hypothesis_for_match)
        matched_prompt = {index for index, _ in matches}
        matched_hypothesis = {index for _, index in matches}
        first_hypothesis = min(matched_hypothesis) if matched_hypothesis else None
        last_hypothesis = max(matched_hypothesis) if matched_hypothesis else None
        if last_hypothesis is None:
            raise WorkerError("aligner_mismatch", "aligner: промпт не сопоставлен с гипотезой")
        prompt_end_hyp = int(hypothesis_words[last_hypothesis].end_ms)
        min_frames = _min_frames(target)
        if frames < min_frames:
            raise WorkerError(
                "aligner_mismatch",
                f"forced alignment: аудио короче target ({frames} < {min_frames} кадров; "
                f"target_len={len(target)}, prompt_end_hyp={prompt_end_hyp} мс)",
            )
        max_frame = _alignment_max_frame(frames, prompt_end_hyp, len(target))
        spans, confidence = _ctc_forced_align(log_probs[:max_frame], target, blank_id)
        prompt_words = _spans_to_words(prompt, spans)
        if not prompt_words:
            raise WorkerError("aligner_mismatch", "aligner: forced alignment без слов")
        head_extra = tuple(hypothesis_words[:first_hypothesis])
        extra_words = tuple(hypothesis_words[last_hypothesis + 1 :])
        wer = _edit_distance([word.lower() for word in prompt_texts], [word.lower() for word in hypothesis_for_match])
        wer_value = min(1.0, wer / max(1, len(prompt_texts)))
        prompt_hypothesis = [word.lower() for word in hypothesis_for_match[: last_hypothesis + 1]]
        wer_prompt = _edit_distance(
            [word.lower() for word in prompt_texts], prompt_hypothesis
        )
        wer_prompt_value = min(1.0, wer_prompt / max(1, len(prompt_texts)))
        return Alignment(
            words=prompt_words,
            wer=round(wer_value, 4),
            prompt_end_ms=int(prompt_words[-1].end_ms),
            extra_words=extra_words,
            head_extra=head_extra,
            coverage=round(coverage, 4),
            confidence=round(confidence, 4),
            token_count=len(tokens),
            last_word_exact=bool(last_word_exact and (len(prompt_texts) - 1) in matched_prompt),
            wer_prompt=round(wer_prompt_value, 4),
            oov_tokens=oov_tokens,
        )


__all__ = [
    "Alignment",
    "CTC_SAMPLE_RATE",
    "FRAME_MS",
    "GigaamAligner",
    "WordAligner",
    "WordTiming",
]
