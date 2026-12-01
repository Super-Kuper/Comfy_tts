"""Схемы контракта: примеры валидны, нарушения видны, схемы — draft 2020-12."""

from __future__ import annotations

import copy

import pytest
from helpers import contract_dir, load_json
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError


@pytest.fixture(scope="module")
def input_schema() -> dict:
    return load_json(contract_dir() / "input.schema.json")


@pytest.fixture(scope="module")
def output_schema() -> dict:
    return load_json(contract_dir() / "output.schema.json")


@pytest.fixture(scope="module")
def input_validator(input_schema: dict) -> Draft202012Validator:
    Draft202012Validator.check_schema(input_schema)
    return Draft202012Validator(input_schema)


@pytest.fixture(scope="module")
def output_validator(output_schema: dict) -> Draft202012Validator:
    Draft202012Validator.check_schema(output_schema)
    return Draft202012Validator(output_schema)


def _assert_invalid(validator: Draft202012Validator, payload: object) -> None:
    with pytest.raises(ValidationError):
        validator.validate(payload)


def _request_input() -> dict:
    return copy.deepcopy(load_json(contract_dir() / "examples" / "request.json")["input"])


# --- Примеры -----------------------------------------------------------------


def test_request_example_is_valid(input_validator: Draft202012Validator) -> None:
    input_validator.validate(load_json(contract_dir() / "examples" / "request.json"))


def test_request_clone_example_is_valid(input_validator: Draft202012Validator) -> None:
    input_validator.validate(load_json(contract_dir() / "examples" / "request-clone.json"))


@pytest.mark.parametrize(
    "name",
    ["response.json", "response-url.json", "response-clone.json", "response-prosody.json"],
)
def test_output_examples_are_valid(output_validator: Draft202012Validator, name: str) -> None:
    output_validator.validate(load_json(contract_dir() / "examples" / name))


def test_request_prosody_example_is_valid(input_validator: Draft202012Validator) -> None:
    input_validator.validate(load_json(contract_dir() / "examples" / "request-prosody.json"))


# --- Вход --------------------------------------------------------------------


@pytest.mark.parametrize("field", ["request_id", "text", "language", "voice", "render"])
def test_required_input_fields(input_validator: Draft202012Validator, field: str) -> None:
    payload = _request_input()
    payload.pop(field)
    _assert_invalid(input_validator, {"input": payload})


@pytest.mark.parametrize(
    "field,value",
    [
        ("request_id", "not-a-uuid"),
        ("text", ""),
        ("text", "x" * 1001),
        ("language", "en"),
        ("speed", 0.4),
        ("speed", 2.1),
        ("takes", 0),
        ("takes", 3),
        ("seed", -1),
        ("aligner", {"enabled": True, "word_timestamps": True, "extra": 1}),
    ],
)
def test_bad_input_values(
    input_validator: Draft202012Validator, field: str, value: object
) -> None:
    payload = _request_input()
    payload[field] = value
    _assert_invalid(input_validator, {"input": payload})


def test_the_worker_cannot_be_given_a_model_choice(input_validator: Draft202012Validator) -> None:
    """Модель — свойство образа/тома: поля выбора модели во входе невалидны."""

    for field, value in (
        ("model", "qwen3-tts-0.6b"),
        ("model_slug", "chatterbox-multilingual-v3"),
        ("engine", "chatterbox"),
    ):
        payload = _request_input()
        payload[field] = value
        _assert_invalid(input_validator, {"input": payload})


@pytest.mark.parametrize(
    "voice",
    [
        {"mode": "design", "instruct": "низкий голос"},
        {"mode": "clone", "speaker_id": 0},
        {"mode": "clone"},
        {"mode": "preset"},
        {"mode": "preset", "speaker_id": -1},
        {"mode": "preset", "speaker_id": 0, "reference": {"url": "https://files.example/ref.wav"}},
    ],
)
def test_invalid_voice_shape(input_validator: Draft202012Validator, voice: dict) -> None:
    payload = _request_input()
    payload["voice"] = voice
    _assert_invalid(input_validator, {"input": payload})


def _clone_voice(**reference_overrides: object) -> dict:
    reference = {
        "url": "https://files.example/voice/reference-001.wav?X-Amz-Signature=test",
        "sha256": "a" * 64,
        "text": "Проверка голоса для клонирования.",
        "language": "ru",
    }
    reference.update(reference_overrides)
    return {"mode": "clone", "reference": reference}


def test_clone_voice_is_valid(input_validator: Draft202012Validator) -> None:
    payload = _request_input()
    payload["voice"] = _clone_voice()
    input_validator.validate({"input": payload})


@pytest.mark.parametrize(
    "reference_overrides",
    [
        {"url": "ftp://files.example/ref.wav"},
        {"url": ""},
        {"sha256": "abc"},
        {"sha256": "A" * 64},
        {"text": ""},
        {"text": "x" * 501},
        {"language": "en"},
        {"url": "https://files.example/ref.wav", "extra": 1},
        {"text": 5},
    ],
)
def test_clone_reference_shape(
    input_validator: Draft202012Validator, reference_overrides: dict
) -> None:
    payload = _request_input()
    payload["voice"] = _clone_voice(**reference_overrides)
    _assert_invalid(input_validator, {"input": payload})


@pytest.mark.parametrize(
    "render",
    [
        {"sample_rate": 16000, "channels": 2, "format": "wav"},
        {"sample_rate": 48000, "channels": 3, "format": "wav"},
        {"sample_rate": 48000, "channels": 2, "format": "mp3"},
        {"sample_rate": 48000, "channels": 2},
    ],
)
def test_render_shape(input_validator: Draft202012Validator, render: dict) -> None:
    payload = _request_input()
    payload["render"] = render
    _assert_invalid(input_validator, {"input": payload})


@pytest.mark.parametrize(
    "window",
    [
        {"start": -1, "end": 2.0},
        {"start": 1.0, "end": 0},
        {"start": 1.0},
        {"start": 1.0, "end": 2.0, "fit": True},
    ],
)
def test_window_shape_is_tracing_only(input_validator: Draft202012Validator, window: dict) -> None:
    payload = _request_input()
    payload["window"] = window
    _assert_invalid(input_validator, {"input": payload})


def test_window_is_optional(input_validator: Draft202012Validator) -> None:
    payload = _request_input()
    payload.pop("window")
    input_validator.validate({"input": payload})


def _prosody_block(**overrides: object) -> dict:
    payload = {
        "style_id": "confident",
        "style_catalog_version": "voice-styles@2026-11-18",
        "rate": 1.0,
        "gain_db": 1.0,
        "pitch_semitones": 0.0,
        "sentence_pause_ms": 80,
        "whisper": False,
    }
    payload.update(overrides)
    return payload


def test_prosody_is_optional(input_validator: Draft202012Validator) -> None:
    """v1.2 аддитивно: input без prosody — старый путь v1 (валиден)."""
    payload = _request_input()
    payload.pop("prosody", None)
    input_validator.validate({"input": payload})


def test_prosody_block_is_valid(input_validator: Draft202012Validator) -> None:
    payload = _request_input()
    payload["prosody"] = _prosody_block()
    input_validator.validate({"input": payload})


@pytest.mark.parametrize(
    "patch",
    [
        {"extra": 1},
        {"rate": 0.4},
        {"rate": 2.1},
        {"gain_db": -6.1},
        {"gain_db": 6.1},
        {"pitch_semitones": -2.1},
        {"pitch_semitones": 2.1},
        {"sentence_pause_ms": -1},
        {"sentence_pause_ms": 501},
        {"sentence_pause_ms": 80.5},
        {"style_id": ""},
        {"style_catalog_version": ""},
        {"whisper": "yes"},
        {"whisper": 0},
    ],
)
def test_prosody_bad_values(input_validator: Draft202012Validator, patch: dict) -> None:
    payload = _request_input()
    payload["prosody"] = _prosody_block(**patch)
    _assert_invalid(input_validator, {"input": payload})


@pytest.mark.parametrize("missing", sorted(_prosody_block()))
def test_prosody_requires_all_fields(
    input_validator: Draft202012Validator, missing: str
) -> None:
    block = _prosody_block()
    block.pop(missing)
    payload = _request_input()
    payload["prosody"] = block
    _assert_invalid(input_validator, {"input": payload})


def test_text_with_prosody_markup_is_valid(input_validator: Draft202012Validator) -> None:
    """Разметка `+`/`[[pause]]` — часть текста, не отдельная схема."""
    payload = _request_input()
    payload["text"] = "Звон+ит [[pause:0.4]] телеф+он? Следов нет."
    input_validator.validate({"input": payload})


def test_policy_is_accepted(input_validator: Draft202012Validator) -> None:
    payload = _request_input()
    input_validator.validate(
        {"input": payload, "policy": {"executionTimeout": 120000, "ttl": 3600000}}
    )


def test_aligner_is_optional_with_defaults(input_validator: Draft202012Validator) -> None:
    payload = _request_input()
    payload.pop("aligner")
    input_validator.validate({"input": payload})


# --- Выход -------------------------------------------------------------------


VALID_WORDS = [
    {"text": "Швы", "start_ms": 40, "end_ms": 230},
    {"text": "Следов", "start_ms": 700, "end_ms": 1020},
]
VALID_TAKE = {
    "take": 1,
    "audio_b64": "aGVsbG8=",
    "duration_seconds": 2.1,
    "sample_rate": 48000,
    "channels": 2,
    "seed": None,
    "words": copy.deepcopy(VALID_WORDS),
    "wer": 0.0,
}
VALID_TELEMETRY = {
    "engine": "qwen3_tts",
    "engine_version": "qwen3-tts-12hz-1.7b@2026-01",
    "aligner_version": "gigaam-v3-ctc@2026-12-01",
    "model_hash": "sha256:" + "f" * 64,
    "gpu_seconds": 1.7,
    "license": "Apache-2.0",
    "voice_mode": "preset",
}


def _output(**overrides: object) -> dict:
    payload = {
        "request_id": "3f6c2b7a-1d0e-4c55-9a77-2b1cd4a9e001",
        "takes": [copy.deepcopy(VALID_TAKE)],
        "telemetry": copy.deepcopy(VALID_TELEMETRY),
    }
    payload.update(overrides)
    return payload


def test_valid_outputs(output_validator: Draft202012Validator) -> None:
    output_validator.validate(_output())
    url_take = copy.deepcopy(VALID_TAKE)
    url_take.pop("audio_b64")
    url_take["audio_url"] = "https://storage.example/voiceover/take-1.wav"
    output_validator.validate(_output(takes=[url_take]))


@pytest.mark.parametrize("field", ["request_id", "takes", "telemetry"])
def test_required_output_fields(output_validator: Draft202012Validator, field: str) -> None:
    payload = _output()
    payload.pop(field)
    _assert_invalid(output_validator, payload)


def test_take_audio_delivery_is_exclusive(output_validator: Draft202012Validator) -> None:
    take = copy.deepcopy(VALID_TAKE)
    take["audio_url"] = "https://storage.example/x.wav"
    _assert_invalid(output_validator, _output(takes=[take]))
    take = copy.deepcopy(VALID_TAKE)
    take.pop("audio_b64")
    _assert_invalid(output_validator, _output(takes=[take]))


@pytest.mark.parametrize("count", [0, 3])
def test_takes_count_matches_plan(output_validator: Draft202012Validator, count: int) -> None:
    _assert_invalid(output_validator, _output(takes=[copy.deepcopy(VALID_TAKE)] * count))


@pytest.mark.parametrize(
    "patch",
    [
        {"words": [{"text": "Швы", "start_ms": 40}]},
        {"words": [{"text": "", "start_ms": 40, "end_ms": 230}]},
        {"words": [{"text": "Швы", "start_ms": -1, "end_ms": 230}]},
        {"words": [{"text": "Швы", "start_ms": 40, "end_ms": 0}]},
        {"wer": 1.5},
        {"duration_seconds": 0},
        {"sample_rate": 0},
        {"channels": 9},
        {"take": 3},
    ],
)
def test_take_facts_validation(output_validator: Draft202012Validator, patch: dict) -> None:
    take = copy.deepcopy(VALID_TAKE)
    take.update(patch)
    _assert_invalid(output_validator, _output(takes=[take]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("engine", "unknown_tts"),
        ("engine_version", ""),
        ("model_hash", "abc"),
        ("gpu_seconds", 0),
        ("license", ""),
        ("aligner_version", 5),
        ("voice_mode", "design"),
        ("voice_mode", None),
    ],
)
def test_telemetry_bad_values(
    output_validator: Draft202012Validator, field: str, value: object
) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry[field] = value
    _assert_invalid(output_validator, _output(telemetry=telemetry))


def test_telemetry_reference_hash_is_optional(output_validator: Draft202012Validator) -> None:
    # preset: reference_hash отсутствует или null — оба варианта валидны.
    output_validator.validate(_output())

    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["reference_hash"] = None
    output_validator.validate(_output(telemetry=telemetry))

    telemetry["reference_hash"] = "b" * 64
    telemetry["voice_mode"] = "clone"
    output_validator.validate(_output(telemetry=telemetry))


@pytest.mark.parametrize(
    "reference_hash",
    ["abc", "B" * 64, "sha256:" + "b" * 64, 5],
)
def test_telemetry_reference_hash_shape(
    output_validator: Draft202012Validator, reference_hash: object
) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["voice_mode"] = "clone"
    telemetry["reference_hash"] = reference_hash
    _assert_invalid(output_validator, _output(telemetry=telemetry))

@pytest.mark.parametrize("variant", ["absent", "null"])
def test_clone_telemetry_requires_reference_hash(
    output_validator: Draft202012Validator, variant: str
) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["voice_mode"] = "clone"
    if variant == "null":
        telemetry["reference_hash"] = None
    _assert_invalid(output_validator, _output(telemetry=telemetry))


@pytest.mark.parametrize("missing", sorted(VALID_TELEMETRY))
def test_telemetry_required_fields(
    output_validator: Draft202012Validator, missing: str
) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry.pop(missing)
    _assert_invalid(output_validator, _output(telemetry=telemetry))


def test_aligner_version_may_be_null_when_disabled(output_validator: Draft202012Validator) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["aligner_version"] = None
    take = copy.deepcopy(VALID_TAKE)
    take["words"] = []
    take["wer"] = None
    output_validator.validate(_output(takes=[take], telemetry=telemetry))


VALID_NORMALIZATION = {
    "version": "ru-normalization@2026-11-18",
    "applied": ["pause:0.4", "stress:звонит"],
}
VALID_PROSODY_TELEMETRY = {
    "style_id": "confident",
    "effective_rate": 1.0,
    "gain_db": 1.0,
    "pitch_semitones": 0.0,
    "sentence_pause_ms": 80,
    "whisper": False,
}


def test_prosody_telemetry_is_additive(output_validator: Draft202012Validator) -> None:
    """v1.2-телеметрия: normalization/stress_marks/pauses/prosody — аддитивно."""
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["normalization"] = copy.deepcopy(VALID_NORMALIZATION)
    telemetry["stress_marks"] = 1
    telemetry["pauses"] = [0.4, 0.25]
    telemetry["prosody"] = copy.deepcopy(VALID_PROSODY_TELEMETRY)
    output_validator.validate(_output(telemetry=telemetry))


def test_prosody_telemetry_is_optional(output_validator: Draft202012Validator) -> None:
    """Старый (v1) ответ без v1.2-полей остаётся валидным."""
    output_validator.validate(_output())


@pytest.mark.parametrize(
    "patch",
    [
        {"effective_rate": 0.4},
        {"effective_rate": 2.1},
        {"gain_db": 7},
        {"pitch_semitones": -2.1},
        {"sentence_pause_ms": 501},
        {"style_id": ""},
        {"whisper": "yes"},
        {"extra": 1},
    ],
)
def test_prosody_telemetry_bad_values(
    output_validator: Draft202012Validator, patch: dict
) -> None:
    prosody = copy.deepcopy(VALID_PROSODY_TELEMETRY)
    prosody.update(patch)
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["prosody"] = prosody
    _assert_invalid(output_validator, _output(telemetry=telemetry))


@pytest.mark.parametrize("missing", sorted(VALID_PROSODY_TELEMETRY))
def test_prosody_telemetry_required_fields(
    output_validator: Draft202012Validator, missing: str
) -> None:
    prosody = copy.deepcopy(VALID_PROSODY_TELEMETRY)
    prosody.pop(missing)
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["prosody"] = prosody
    _assert_invalid(output_validator, _output(telemetry=telemetry))


@pytest.mark.parametrize(
    "normalization",
    [
        {"version": "x"},
        {"applied": []},
        {"version": "", "applied": []},
        {"version": "x", "applied": [""]},
        {"version": "x", "applied": [], "extra": 1},
    ],
)
def test_normalization_telemetry_shape(
    output_validator: Draft202012Validator, normalization: dict
) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["normalization"] = normalization
    _assert_invalid(output_validator, _output(telemetry=telemetry))


@pytest.mark.parametrize("pauses", [[0.01], [2.5], [0.1] * 7, "0.4"])
def test_pauses_telemetry_shape(
    output_validator: Draft202012Validator, pauses: object
) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["pauses"] = pauses
    _assert_invalid(output_validator, _output(telemetry=telemetry))


def test_stress_marks_telemetry_is_non_negative_int(output_validator: Draft202012Validator) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["stress_marks"] = 0
    output_validator.validate(_output(telemetry=telemetry))
    for bad in (-1, 1.5, "2"):
        telemetry = copy.deepcopy(VALID_TELEMETRY)
        telemetry["stress_marks"] = bad
        _assert_invalid(output_validator, _output(telemetry=telemetry))


def test_unknown_output_field_is_rejected(output_validator: Draft202012Validator) -> None:
    _assert_invalid(output_validator, _output(image="aGVsbG8="))
    take = copy.deepcopy(VALID_TAKE)
    take["model"] = "qwen3-tts"
    _assert_invalid(output_validator, _output(takes=[take]))


def test_health_request_example_is_valid(input_validator: Draft202012Validator) -> None:
    input_validator.validate(load_json(contract_dir() / "examples" / "health.request.json"))


def test_health_allows_no_phrase_fields(input_validator: Draft202012Validator) -> None:
    input_validator.validate({"input": {"action": "health"}})


def test_health_response_shape() -> None:
    payload = load_json(contract_dir() / "examples" / "health.response.json")
    assert payload["status"] in {"ok", "starting", "degraded"}
    assert isinstance(payload["volume_mounted"], bool)
    assert payload["engine"] in {"ready", "missing"}
    assert payload["aligner"] in {"ready", "missing"}


# --- v1.3 aligner.trim -------------------------------------------------------


@pytest.mark.parametrize("mode", ["off", "warn", "safe", "trim"])
def test_aligner_trim_modes_are_valid(input_validator: Draft202012Validator, mode: str) -> None:
    payload = _request_input()
    payload["aligner"] = {"enabled": True, "word_timestamps": True, "trim": mode}
    input_validator.validate({"input": payload})


def test_aligner_trim_unknown_is_invalid(input_validator: Draft202012Validator) -> None:
    payload = _request_input()
    payload["aligner"] = {"enabled": True, "word_timestamps": True, "trim": "aggressive"}
    _assert_invalid(input_validator, {"input": payload})


def _trim_take() -> dict:
    take = copy.deepcopy(VALID_TAKE)
    take["trim"] = {
        "mode": "safe",
        "applied": True,
        "reason": "extra_tail",
        "cut_ms": 520,
        "prompt_end_ms": 400,
        "extra_words": [
            {"text": "лишнее", "start_ms": 600, "end_ms": 760, "segment_index": 0}
        ],
        "head_extra": [],
        "extra_duration_ms": 160,
        "coverage": 0.95,
        "confidence": 0.9,
        "wer": 0.05,
        "segments": [
            {
                "segment_index": 0,
                "applied": True,
                "reason": "extra_tail",
                "cut_ms": 520,
                "prompt_end_ms": 400,
                "extra_words_count": 1,
                "head_extra_count": 0,
                "extra_duration_ms": 160,
                "coverage": 0.95,
                "confidence": 0.9,
                "last_word_exact": True,
            }
        ],
    }
    return take


def test_trim_take_is_valid(output_validator: Draft202012Validator) -> None:
    output_validator.validate(_output(takes=[_trim_take()]))


@pytest.mark.parametrize(
    "patch",
    [
        {"mode": "aggressive"},
        {"applied": "yes"},
        {"cut_ms": -1},
        {"prompt_end_ms": -1},
        {"coverage": 1.5},
        {"confidence": -0.1},
        {"extra_words": [{"text": "x", "start_ms": 0, "end_ms": 1}]},
        {"segments": [{"segment_index": 0}]},
    ],
)
def test_trim_take_bad_values(output_validator: Draft202012Validator, patch: dict) -> None:
    take = _trim_take()
    take["trim"].update(patch)
    _assert_invalid(output_validator, _output(takes=[take]))


def test_telemetry_aligner_is_valid_and_optional(output_validator: Draft202012Validator) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["aligner"] = {
        "version": "gigaam-v3-ctc@2026-12-01",
        "model_hash": "sha256:" + "a" * 64,
        "coverage": 0.95,
        "confidence": 0.9,
    }
    output_validator.validate(_output(telemetry=telemetry))


# --- v1.4 prepared/accept_cut + reference_cleanup ---------------------------


@pytest.mark.parametrize("prepared", [True, False])
def test_reference_prepared_is_valid(input_validator: Draft202012Validator, prepared: bool) -> None:
    payload = _request_input()
    payload["voice"] = _clone_voice()
    payload["voice"]["reference"]["prepared"] = prepared
    payload["voice"]["reference"]["accept_cut"] = True
    input_validator.validate({"input": payload})


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_reference_prepared_must_be_boolean(
    input_validator: Draft202012Validator, value: object
) -> None:
    payload = _request_input()
    reference = _clone_voice()
    reference["reference"]["prepared"] = value
    payload["voice"] = reference
    _assert_invalid(input_validator, {"input": payload})


def _cleanup_fact() -> dict:
    return {
        "sha256": "5b" * 32,
        "duration_seconds": 3.48,
        "sample_rate": 24000,
        "channels": 1,
        "params_hash": "4a" * 32,
        "vad_version": "silero-vad-6.3@onnx",
        "pad_ms": 500,
        "trimmed_ms": 2400,
        "tail_silence_ms": 700,
        "ends_at_speech": False,
        "cut_policy": "ok",
        "accepted_cut": False,
        "speech_ratio": 0.86,
    }


def test_reference_cleanup_is_valid_and_optional(output_validator: Draft202012Validator) -> None:
    output_validator.validate(_output())
    cleanup = {"audio_url": "https://storage.example/reference-cleanup/a/b.wav", **_cleanup_fact()}
    output_validator.validate(_output(reference_cleanup=cleanup))


@pytest.mark.parametrize("missing", ["audio_url", "sha256", "params_hash", "cut_policy"])
def test_reference_cleanup_required_fields(
    output_validator: Draft202012Validator, missing: str
) -> None:
    cleanup = {"audio_url": "https://storage.example/reference-cleanup/a/b.wav", **_cleanup_fact()}
    cleanup.pop(missing)
    _assert_invalid(output_validator, _output(reference_cleanup=cleanup))


def test_telemetry_reference_cleanup_facts(output_validator: Draft202012Validator) -> None:
    telemetry = copy.deepcopy(VALID_TELEMETRY)
    telemetry["reference_cleanup"] = _cleanup_fact()
    output_validator.validate(_output(telemetry=telemetry))
