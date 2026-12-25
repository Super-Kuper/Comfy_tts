"""P0: независимый PCM tail_check и OOV-токены GigaAM."""

from __future__ import annotations

import io
import math
import struct
import wave

from tts_worker.aligner import _oov_tokens
from tts_worker.tail_check import assess_tail


def _wav(seconds: float = 1.0, tail_silence: float = 0.05, rate: int = 16000) -> bytes:
    speech_seconds = max(0.05, seconds - tail_silence)
    frames = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * 220 * i / rate)))
        for i in range(int(rate * speech_seconds))
    )
    tail = b"\x00\x00" * int(rate * tail_silence)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames + tail)
    return out.getvalue()


def test_tail_check_ok_cut_and_speech():
    ok = assess_tail(_wav(1.0, tail_silence=0.06), last_word_end_ms=940)
    assert ok["status"] == "ok"
    assert ok["tail_silence_ms"] >= 50
    assert ok["source"] == "pcm_energy"

    cut = assess_tail(_wav(1.0, tail_silence=0.0), last_word_end_ms=1000)
    assert cut["status"] == "tail_cut"

    speech = assess_tail(_wav(1.2, tail_silence=0.05), last_word_end_ms=500)
    assert speech["status"] == "tail_speech"


def test_tail_check_without_aligner():
    result = assess_tail(_wav(1.0, tail_silence=0.1), last_word_end_ms=None)
    assert result["status"] == "ok"
    assert result["last_word_end_ms"] is None


def test_oov_tokens_numbers_latin_and_in_vocab():
    vocab = list("абвгдежзийклмнопрстуфхцчшщъыьэюя ")
    assert _oov_tokens("Представь, что создали EDGE VPN в 2026 году.", vocab) == ("EDGE", "VPN", "2026")
    assert _oov_tokens("Представь, что создали вэпээн в ответ.", vocab) == ()
