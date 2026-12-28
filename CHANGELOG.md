## 0.7.4 — 2026-12-28 (contract `tts-serverless/v1.6`)

- **FIX-04/D6: «интернет» с твёрдым [н].** В словарь
  `data/normalization.ru.json` добавлена секция `pronunciation`
  (`интернет→интэрнэт` и падежи; `+` переносится на тот же ударный гласный);
  `normalization.version = ru-normalization@2026-12-28`, в
  `normalization.applied` появился `pronunciation:<слово>`.
- **FIX-04/D6: legacy `+ё` не роняет job.** Метка `+` перед `ё` снимается
  (`stress_yo:<слово>`), `stress_invalid` для неё больше не возникает; канон
  по-прежнему без служебной разметки.
- **FIX-03: `tail_trim`.** `CUT_PAD_MS 120→240`, `MIN_TAIL_REMAINDER_MS=100`:
  малый хвостовой остаток не режется (`no_tail` вместо обрыва последней
  гласной); это устраняет ложный `tail_cut` у точных дублей.
- Контракт `tts-serverless/v1.6` остаётся аддитивным (новые значения/факты
  телеметрии, схема не ломается); worker **0.7.4**.
- Для live требуется обновить RunPod endpoint на образ
  `crappytackle/tts-serverless:0.7.4` (существующий endpoint, `workers.max=1`
  не меняется).

## 0.7.3 — 2026-12-25 (contract `tts-serverless/v1.6`)

- **P0 OOV-политика:** `Alignment.oov_tokens`/`trim.oov_tokens` (числа,
  латиница, символы вне CTC-словаря); OOV-токены исключаются из CTC-target и
  больше не дают ложного `low_coverage`; если все слова OOV — пустое
  выравнивание вместо постоянного `aligner_mismatch`; GigaAM — auxiliary,
  вердикт auto-accept принимает Whisper-verifier.
- **P0 независимый `tail_check`:** `takes[].tail_check` по PCM-энергии
  (`ok|tail_speech|tail_cut|unknown`, `tail_silence_ms`, `speech_end_ms`,
  `last_word_end_ms`, `source=pcm_energy`); отделяет «aligner не уверен» от
  обрыва/лишнего хвоста; trim_safe не меняется.
- Контракт `tts-serverless/v1.6` (аддитивно, v1.5-совместим); output schema
  дополнена `tail_check`/`oov_tokens`.
- Для live требуется передеплой RunPod endpoint на образ `0.7.3`.

## 0.7.2 — 2026-12-23 (contract tts-serverless/v1.5)

- Aligner: `_normalize_text` сохраняет `й` (снимаются только stress-марки);
  fallback Viterbi на полное аудио, если greedy-префикс короче target; при
  реально коротком аудио — `aligner_mismatch` с `frames/min_frames/target_len`.
- Диагностика aligner-сбоев: `WorkerError.details` и `diagnostics=<json>` в
  сообщении; при `aligner_mismatch`/`aligner_unavailable` сохраняется
  диагностический WAV (storage) и поля technical/normalized/segment-текста,
  `diagnostic_audio_url`, версия aligner.
- Контракт `tts-serverless/v1.5`: аддитивно, v1.4-совместим.

# Changelog

Изменения воркера `tts-serverless` (стенд `tts`). Формат —
[Keep a Changelog](https://keepachangelog.com/ru/1.1.0/), версии —
[SemVer](https://semver.org/lang/ru/).

## [0.7.1] — 2026-12-03

Исправлен `aligner_mismatch` на GPU: мел-фронтенд GigaAM вне autocast.

### Исправлено

- `GigaamAligner._infer` больше не прогоняет `preprocessor` под CUDA-autocast.
  `SpecScaler` делает `log(mel.clamp(1e-9, 1e9))`; в fp16 clamp 1e9
  переполняется в `inf`, CTC-логиты становятся NaN, гипотеза пустой —
  живой `aligner_mismatch`. Теперь мели считаются в float32, а энкодер и
  CTC-голова идут вместе под autocast.
- На CPU ветка не менялась: локальная проверка на реальном дубле RU-stress и
  Base по-прежнему даёт точную гипотезу (`coverage=1.0`).
- Версия воркера `0.7.1`; контракт `tts-serverless/v1.4` не менялся.

## [0.7.0] — 2026-12-03

Замена TTS-движка на RU-stress дообучение (GigaAM-v3 не меняется).

### Изменено

- Engine: `siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf` @ `c16b3af3`
  вместо `Qwen/Qwen3-TTS-12Hz-1.7B-Base` @ `fd4b2543`. Архитектура и speech
  tokenizer совпадают с Base, отличается `model.safetensors`
  (sha256 `3bd0eb6f…`); версия телеметрии —
  `qwen3-tts-12hz-1.7b-ru-stress@2026-12`, лицензия Apache-2.0.
- Манифест тома: Base-строки убраны, engine/support переведены на
  `qwen3-tts-1.7b-ru-stress/`; GigaAM-v3 CTC и Silero VAD без изменений.
  Причина: populate-volume сверяет sha256 всех строк на каждом boot, две
  модели удвоили бы проверку; старые файлы остаются на томе для отката образа.
- Контракт `tts-serverless/v1.4` не менялся (модель — по-прежнему свойство
  образа/тома, поля `model` в job нет).
- Образ `crappytackle/tts-serverless:0.7.0`, digest
  `sha256:9ae98f1142dc5f09de70c1ae1ebd205ebf830474e95e145872cd21a5c152f74e`.

### Проверка

- Модель следует авторским U+0301: карточка — 96% против словаря (Base ~17%).
- `tts-serverless` pytest и живой smoke на стенде `tts`: см. задачу выпуска.

## [0.6.2] — 2026-12-01

Cleaned-референс inline без обязательного S3.

### Исправлено

- `deliver_reference_cleanup` отдаёт `reference_cleanup.audio_b64`, если
  cleaned WAV влезает в inline-лимиты (типичный референс), как takes v1.2.
  S3 нужен только для файлов больше лимитов; ошибка
  `reference_cleanup_storage_missing` больше не блокирует первый job без S3.
- Контракт v1.4: `reference_cleanup` — ровно один из `audio_b64`/`audio_url`.
- Версия воркера `0.6.2`.

## [0.6.1] — 2026-12-01

Исправление образа: FFmpeg для Silero VAD.

### Исправлено

- В `Dockerfile` воркера добавлен `ffmpeg`: VAD декодирует референс
  (webm/opus/mp3/wav) и пишет cleaned WAV. В base-образе `0.3.5` его не было,
  первый source-job падал `reference_cleanup_unavailable: ffmpeg не найден`.
- Версия воркера `0.6.1`; контракт `tts-serverless/v1.4` не менялся.

## [0.6.0] — 2026-12-01

Вариант C: Silero VAD в воркере + кэш cleaned-референса; контракт
`tts-serverless/v1.4` (аддитивно; старые v1.2/v1.3 payload без новых полей
валидны).

### Добавлено

- **`src/tts_worker/vad.py`**: Silero VAD 6.3 ONNX (порт из shared/voice_vad.py),
  `decode_pcm`/`encode_wav`/`speech_segments`/`VadFacts`/`CleanedReference`.
  Модель — на томе, роль `vad` в `models-manifest.txt`
  (`silero-vad/silero_vad.onnx`, commit `63d4a2a…`, sha `f6f4407b…`, MIT,
  version `silero-vad-6.3@onnx`). Новых pip-зависимостей нет.
- **Кэш** `ReferenceCache`: `/runpod-volume/reference-cache/<sha[:2]>/<sha>/
  <params_hash>.wav` + `.json`, атомарная запись, проверка sha/длительности,
  удаление битой записи, size-cap (`REFERENCE_CACHE_MAX_MB`, по умолчанию
  1024). `params_hash` включает `accept_cut`.
- **`prepare_reference`**: `prepared=true` → decode без VAD/cleanup;
  source → VAD + кэш, cleaned PCM 24 кГц. Cut policy: `<50 мс` без
  `accept_cut` — `voiceover_reference_cut`, с `accept_cut` — `override`;
  `50–150` — `warn`; `>=150` — `ok`. `ReferenceAudio` расширен
  `cleanup`/`prepared`/`cache_status`.
- **`handler`/`storage`**: top-level `reference_cleanup` с cleaned WAV в S3
  (`reference-cleanup/<sha>/<params_hash>.wav`, идемпотентно),
  `telemetry.reference_cleanup` без URL; `reference_hash` — хеш входного
  файла. Нет S3 — видимый `reference_cleanup_storage_missing`.
- **Контракт v1.4**: `voice.reference.prepared`/`accept_cut`,
  `output.reference_cleanup`; health добавляет `vad`; схемы/примеры/
  `worker-contract.md` обновлены.
- **Тесты**: `test_vad.py` (сегментация, params_hash, cache hit/miss/corrupt,
  accept_cut scoping, cut policy), `test_reference_cleanup.py` (source/prepared,
  S3 delivery, cut/accept, no storage), v1.4 contract tests, manifest/health/
  fixtures обновлены под роль `vad`.
- Версия воркера **0.6.0** (`pyproject.toml`, `__init__.__version__`,
  `Dockerfile`, Hub metadata).

### Не менялось

- Qwen3-TTS Base + клонирование, GigaAM CTC/trim_safe, DSP-просодия,
  точная склейка сегментов, base-образ `0.3.5` (VAD использует уже
  установленные onnxruntime/numpy/ffmpeg).

### Проверка

`PYTHONPATH=src:tests python -m pytest -q` без GPU/сети/torch/numpy; живой
Silero VAD на RunPod, кэш и S3 остаются внешними этапами.

## [0.5.0] — 2026-12-01

GigaAM-v3 **CTC** forced alignment + `trim_safe`; контракт
`tts-serverless/v1.3` (аддитивно; старый v1.2 payload без `aligner.trim`
работает как раньше).

### Добавлено

- **Контракт v1.3** (`contract/`): необязательный `input.aligner.trim`
  `off|warn|safe|trim` (отсутствует = `off`, старый путь v1.2); опциональный
  `takes[].trim` (`mode/applied/reason/cut_ms/prompt_end_ms/extra_words/
  head_extra/extra_duration_ms/coverage/confidence/wer/segments`);
  `telemetry.aligner {version, model_hash, coverage, confidence}`. Схемы,
  примеры и `worker-contract.md` §1/§2.3/§2.4/§4/§6 обновлены.
- **GigaAM-v3 CTC** (`gigaam-v3-ctc@2026-12-01`): новый aligner-вес
  (441 719 299 B, MIT, commit `15ef3b5a…`), charwise config, без
  `tokenizer.model`; `e2e_rnnt` больше не role=aligner и не загружается.
  `AutoModel.from_pretrained(..., trust_remote_code=True,
  local_files_only=True)` — ленивый импорт torch/transformers/numpy.
- **`src/tts_worker/aligner.py`**: greedy CTC с токенами/кадровыми индексами,
  Viterbi forced alignment нормализованного текста **на префиксе до конца
  последнего matched-слова** (иначе CTC растягивает промпт на лишний хвост),
  `prompt_end_ms`, `extra_words`, `head_extra`, `coverage`, `confidence`,
  `token_count`, `last_word_exact`, `wer_prompt`; `words` — слова промпта,
  `wer` — greedy против промпта. Pinned `modeling_gigaam.py` грузится напрямую
  (pyannote внутри `segment_audio_file` не требуется для короткого CTC);
  `AutoModel` — fallback. Тяжёлых импортов на уровне модуля нет; отсутствие
  runtime — видимый `aligner_unavailable`, неразрешимый путь — `aligner_mismatch`.
- **`src/tts_worker/tail_trim.py`**: `trim_safe` с гейтами §5.3
  (`coverage>=0.9`, `wer_prompt<=0.15` — WER участка промпта без хвоста, точное
  последнее слово, `extra>=150 мс`, `cut>=200 мс` и `< длительности`,
  терминальный знак, `confidence>=0.8`), режимы
  `off/warn/safe/trim`, обрезка stdlib `wave` без ресемпла; `head_extra`
  только факт, `trim_head=false`. Провал гейта — `applied=false` + `reason`,
  WAV не меняется.
- **`handler.py`**: alignment и trim **до** `combine_wav_segments`; слова
  смещаются на фактические длительности обрезанных сегментов и паузы;
  `takes[].trim` и `telemetry.aligner` — только для `trim != off`; старый
  путь `aligner.enabled=false` и старый payload без `trim` не меняются.
- **Тесты**: `tests/test_tail_trim.py` (safe/warn/off/trim, низкая
  уверенность, coverage/WER/терминальный знак, head_extra, отказ при большом
  срезе, формат WAV, multi-segment offsets/combine), `tests/test_aligner.py`
  (ленивый runtime, backward-compatible `Alignment`), v1.3 contract tests,
  обновлены manifest/handler/prosody tests под `gigaam-v3-ctc`.
- Версия воркера **0.5.0** (`pyproject.toml`, `__init__.__version__`,
  `Dockerfile`, Hub-метаданные). Base-образ `0.3.5` добавляет
  `hydra-core`/`omegaconf`/`sentencepiece` для GigaAM CTC.

### Не менялось

- Qwen3-TTS Base + клонирование, preset-on-Base `voice_mode_unsupported`,
  `voice_mode`/`reference_hash`, лимиты референса, доставка base64/URL,
  DSP-просодия/разметка, точная склейка сегментов. Окно фразы по-прежнему
  только трассировка.

### Проверка

`PYTHONPATH=src:tests python -m pytest -q` без GPU/сети/torch/numpy; живой
GPU-прогон GigaAM CTC и пилот `trim_safe` остаются внешними этапами.

## [0.4.0] — 2026-11-18

Просодия варианта A: авторская разметка `+`/`[[pause]]` и DSP-only стили.
Контракт `tts-serverless/v1` → аддитивно `v1.2`; старый input без `prosody` и
без разметки работает как раньше.

### Добавлено

- **Контракт v1.2** (`contract/`): необязательный `input.prosody`
  `{style_id, style_catalog_version, rate 0.5–2.0, gain_db −6…+6,
  pitch_semitones −2…+2, sentence_pause_ms 0–500, whisper}` — строгий объект,
  который сервис собирает из DSP-only каталога (`voice-styles@2026-11-18`);
  воркер стиль не выбирает и эмоциональные/instruct-стили не поддерживает
  (вне варианта A). Схемы входа/выхода, примеры
  `request-prosody.json`/`response-prosody.json`, `worker-contract.md` §1.5/
  §1.6/§2.2/§4/§6 обновлены; версия контракта `tts-serverless/v1.2`.
- **Авторское ударение:** `+` непосредственно перед ударной кириллической
  гласной → U+0301 после гласной (`звон+ит` → `звони́т`); одна метка на слово,
  `+ё`/`+` не перед гласной/вторая метка — видимый `stress_invalid`; `+` вне
  кириллического слова (`C++`, `5+5`, `a+b`) остаётся литералом; явная метка
  приоритетнее словаря и защищена от его замены. Факты:
  `telemetry.stress_marks`, `normalization.applied` (`stress:<word>`).
- **Авторские паузы:** `[[pause:<секунды>]]` (0.05–2.0, шаг 0.05, ≤6 на фразу,
  суммарно ≤6 с, не в начале/конце и не подряд) режут фразу на сегменты; каждый
  синтезируется тем же голосом/референсом/дублями/seed, дубль #i склеивается с
  **точной** тишиной (round(pause × sample_rate) кадров). Слова GigaAM —
  по сегментам со смещением на фактические длительности+паузы; WER склейки —
  взвешенное по числу слов среднее. Ошибки — видимый `pause_invalid`; метки не
  срезаются молча. `sentence_pause_ms` вставляет ту же точную тишину после
  `. ! ? …` на этапе сегментации.
- **DSP** (`src/tts_worker/dsp.py`, новые примитивы с ленивыми
  numpy/librosa/soundfile): effective rate = `speed × prosody.rate` в 0.5–2.0
  (иначе видимый `prosody_rate`) — **один** `time_stretch`, без авто-atempo;
  gain −6…+6 dB с пик-лимитером (пик ≤ 0.999 FS, клиппинга нет); bounded
  pitch shift только при ненулевом значении (в каталоге A — 0); экспериментальный
  whisper — FIR lowpass ~3.5 кГц + gain. Склейка сегментов — stdlib `wave`,
  поэтому тесты идут без numpy/librosa.
- **Телеметрия** (аддитивно): `normalization {version, applied[]}`,
  `stress_marks`, `pauses[]`, `prosody {style_id, effective_rate, gain_db,
  pitch_semitones, sentence_pause_ms, whisper}` (последнее — только когда input
  `prosody` был). `normalization.version = ru-normalization@2026-11-18`.
- **Новые коды ошибок:** `prosody_invalid`, `prosody_rate`, `stress_invalid`,
  `pause_invalid`.
- **Нормализатор:** `NormalizationResult.stress_marks`; метки пауз защищены от
  правил чисел/словаря; версия данных `ru-normalization@2026-11-18` (содержимое
  словарей не менялось — уточнена заметка, что разметка это код воркера).
- **Тесты:** `tests/test_prosody.py` (нормализатор/ударения, паузы и лимиты,
  паузы предложений, точная склейка, смещение слов/взвешенный WER, DSP
  effective rate/gain/whisper/порядок `_postprocess`, engine+handler
  интеграция, телеметрия, ошибки до синтеза), обновлены
  `tests/test_contract.py` и `tests/test_handler.py`; v1.2-примеры валидны.
  GPU-free: движок/аллайнер — инъекции, DSP-функции подменяются.
- Версия воркера **0.4.0** (`pyproject.toml`, `__init__.__version__`,
  `Dockerfile`, Hub-метаданные); README — раздел Prosody, таблица полей и
  телеметрии.

### Не менялось

- Qwen3-TTS Base + клонирование, GigaAM-v3, preset-on-Base
  `voice_mode_unsupported`, `voice_mode`/`reference_hash`, лимиты референса,
  доставка base64/URL, pinned-манифест и база образа `0.3.4`. Окно фразы
  по-прежнему только трассировка, авто-подгонки/atempo нет.

### Проверка

`pytest` — 365 passed без GPU/сети/torch/numpy/librosa; `ruff check src tests`
— чисто. Живой пилот просодии (точность пауз/rate/gain, следование U+0301,
листен стилей) остаётся внешним GPU-этапом.

## [0.3.5] — 2026-11-17

Hub-тест: GPU с фактическим стоком (A100 SXM 80GB).

### Исправлено

- Hub-тест `.runpod/tests.json` просил `NVIDIA H100 80GB HBM3` и fallback
  H100 NVL/PCIe — все вернули `supply constraints` (нет инстансов).
- Тест переведён на `NVIDIA A100-SXM4-80GB`; доступность проверена реальным
  `POST /v2/pods` (SECURE, CUDA 13.2) с последующим terminate.
- `allowedCudaVersions` — `13.2`/`13.0`; в `hub.json` добавлен пул `AMPERE_80`,
  чтобы тестовая карта входила в опубликованные пулы.
- Версия образа воркера `0.3.5`; код/контракт/база `0.3.4` не менялись.

## [0.3.4] — 2026-11-17

Предсобранный base-образ + тонкий Dockerfile.

### Добавлено

- `docker/Dockerfile.base` — тяжёлый слой (CUDA/PyTorch 2.7.1, `runpod`,
  `transformers==4.57.3`, `qwen-tts==0.1.1`, `librosa`/`soundfile`) собирается
  один раз и публикуется как `crappytackle/tts-serverless-base:0.3.4`.
- `scripts/build-base.sh` — сборка и push базового образа.
- Корневой `Dockerfile` теперь только `FROM crappytackle/tts-serverless-base:0.3.4`
  + `COPY` кода; Hub-билд не устанавливает зависимости и не упирается в
  30-минутный лимит.
- Полный готовый образ воркера также публикуется как
  `crappytackle/tts-serverless:0.3.4` — endpoint можно перевести на него
  напрямую, без Hub-сборки.
- Версия `0.3.4`; контракт, handler, движок и тесты не менялись.

## [0.3.3] — 2026-11-17

Уменьшен образ: возвращена база `pytorch/pytorch`.

### Исправлено

- `runpod/pytorch` база v0.3.1 весит ~7.9 ГБ сжатой и тянет лишние слои;
  Hub-билд тратит на её pull больше 30-минутного лимита. Возвращена
  `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime` (~4.2 ГБ сжатой).
- `torchaudio` fallback — `2.7.1` под torch базы (а не 2.9.1).
- Сохранён фикс v0.3.2: `cryptography`/`runpod` ставятся с `--ignore-installed`,
  чтобы не удалять Debian-пакет без RECORD.
- Версия `0.3.3`; контракт, handler, движок и тесты не менялись.

## [0.3.2] — 2026-11-17

Исправлен Hub-билд: Debian `cryptography` без RECORD.

### Исправлено

- RunPod PyTorch база ставит `cryptography 41.0.7` из Debian (без RECORD);
  `pip install runpod==2.2.1` требует `cryptography>=50` и падал с
  `error: uninstall-no-record-file` при попытке удалить системный пакет.
- Теперь `cryptography` и `runpod` ставятся с `--ignore-installed`: новые копии
  в `/usr/local/lib/python3.12/dist-packages`, системный Debian-пакет не
  удаляется. Остальные пины и базовый образ не менялись.
- Версия `0.3.2`; контракт, handler, движок и тесты не менялись.

## [0.3.1] — 2026-11-17

Исправлен Hub-билд: RunPod PyTorch база вместо `pytorch/pytorch`.

### Исправлено

- v0.3.0 не собрался в RunPod Hub (успешный clone, затем падение на этапе
  сборки; точный лог в консоли Hub). Базовый образ заменён на официальный
  RunPod `runpod/pytorch:2.2.0-rc.229-cu1281-torch291-ubuntu2404`
  (CUDA 12.8, torch 2.9.1): RunPod-сборщик тянет RunPod-образы из своего
  registry/кэша, а не общий Docker Hub `pytorch/pytorch` (риск rate limit /
  долгого pull).
- `torchaudio` ставится только если его нет в базе (теперь `2.9.1 --no-deps`);
  остальные пины (`qwen-tts==0.1.1`, `transformers==4.57.3`, `soundfile`,
  `librosa`) не менялись.
- Версия `0.3.1`; контракт, handler, скачивание/проверка референса, движок и
  тесты не менялись.

## [0.3.0] — 2026-11-17

Base-клонирование голоса (Qwen3-TTS 1.7B Base): контракт `tts-serverless/v1`
аддитивно, живой движок, референс по presigned URL, CUDA-образ.

### Добавлено

- **Контракт §1.4:** `input.voice` — `oneOf`: `{mode:"clone",reference:{url,
  sha256, text, language}}` или совместимый `{mode:"preset",speaker_id}`.
  Референс — presigned HTTP(S) URL, sha256 (64 hex, равен `media_items.
  content_hash`), точный текст 1–500 символов. Схемы, примеры
  (`request-clone.json`/`response-clone.json`) и контракт обновлены без смены
  строки версии контракта.
- **Референс** (`src/tts_worker/reference.py`): скачивание httpx (таймаут 30 с,
  redirects) с лимитом ≤25 МБ, проверка sha256, декодирование WAV/FLAC/MP3/OGG
  (soundfile/librosa), mono 24 кГц, длительность 1–15 с. Видимые коды
  `reference_missing`, `reference_invalid`, `reference_hash`,
  `reference_too_large`; URL и аудио не логируются.
- **Движок** (`src/tts_worker/engine.py`): `Qwen3TtsEngine` лениво грузит
  pinned Base с тома и вызывает `generate_voice_clone(text, language,
  ref_audio=(pcm, sr), ref_text)`; `ru` → `russian`; takes 1–2, seed через
  `torch.manual_seed`; явная скорость (`librosa.effects.time_stretch`),
  ресемплинг в `render.sample_rate`, WAV PCM s16le. Preset на Base —
  видимый `voice_mode_unsupported` (без подмены); сбой генерации —
  `engine_failed`.
- **Телеметрия §2.1:** аддитивные `voice_mode` (обязательное) и
  `reference_hash` (проверенный sha256, raw hex; `null` для preset).
- **Образ:** default base — pinned `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`
  + `qwen-tts==0.1.1` (--no-deps), `transformers==4.57.3`,
  `accelerate==1.12.0`, `soundfile==0.13.1`, `librosa==0.11.0`; torch из базы не
  переустанавливается. Stub-путь `--build-arg BASE_IMAGE=python:3.12-slim`
  сохранён (runtime авто-пропускается без torch), добавлен структурный smoke
  импортов.
- **Hub:** `v0.3.0`, container disk 40 ГБ, host CUDA `13.2`/`13.0` (образ CUDA
  12.8); changelog/description обновлены.
- **Тесты:** fake downloader/decoder и fake engine; clone input, hash/size/
  duration/url, preset-on-Base, takes, телеметрия, схемы/примеры контракта,
  `_postprocess` control flow (без numpy/librosa). Сьют без GPU/сети/torch.

### Не проверено живьём

- `generate_voice_clone` на реальном GPU-стенде (качество RU, латентность,
  совместимость пинов qwen-tts/transformers с CUDA-образом) — не запускалось.
- GigaAM-v3 aligner остаётся `TODO(live)` (`aligner_unavailable`).

## [0.2.3] — 2026-11-17

Исправлен Hub-билд: test pod на H100 80GB вместо недоступной RTX 4090.

### Исправлено

- **Причина:** `.runpod/tests.json` просил `NVIDIA GeForce RTX 4090`; в момент
  сборки не было ни её инстансов, ни fallback-карт (`B300 SXM6 AC MIG 1g.34gb`,
  `RTX PRO 4500 Blackwell`). Ошибка RunPod Hub:
  `There were no instances available for your specified GPU ...`.
- **`tts`:** test pod — `NVIDIA H100 80GB HBM3` (CUDA 13.2; сток подтверждён
  сборкой audio-воркера). Тестовый pod не подключает том, поэтому
  `VOLUME_AUTOPOPULATE=false` — health не ждёт скачивания.
- Пулы листинга Hub расширены `ADA_48_PRO`/`ADA_80_PRO`, чтобы тестовая карта
  входила в опубликованные пулы; практические 24–48-ГБ пулы сохранены.
- Версия `0.2.3`; контракт, обработчик, тесты и манифест не менялись.

## [0.2.2] — 2026-11-17

Живой entrypoint: авто-популяция тома перед handler.

### Добавлено

- **`docker/entrypoint.sh`:** при `VOLUME_AUTOPOPULATE=true` (по умолчанию)
  запускает `populate-volume.sh` (pinned sha256 из `models-manifest.txt`), затем
  `exec handler`; `VOLUME_AUTOPOPULATE=false` — только ручной populate. Ошибка
  скачивания не валит контейнер: health остаётся доступным, job падает видимым
  `model_file_missing`.
- Hub env: `VOLUME_AUTOPOPULATE` (default `true`).

### Изменено

- Dockerfile: ENV `TTS_WORKER_DIR`/`VOLUME_AUTOPOPULATE`, `ENTRYPOINT` —
  `docker/entrypoint.sh` (прежний `python handler.py` убран).

### Проверка

`pytest` — 130 passed; `shellcheck` — только прежние SC2034 в
`populate-volume.sh`; stub-сборка и smoke-entrypoint зелёные. Живой синтез не
проверялся: движок/aligner всё ещё `TODO(live)`.

## [0.2.1] — 2026-11-17

Исправлен Hub-билд: test pod просил CUDA-версии и GPU, которых нет в наличии.

### Исправлено

- **Причина:** `.runpod/tests.json` просил `12.8/12.9/13.0` и
  `gpuTypeId=NVIDIA L4`; у пула `AMPERE_24` нет стока L4, а реальные host-CUDA
  в каталоге RunPod — `13.2`, `13.0`, `12.6`, `12.4`. Ни одна машина не
  совпала, и Hub вернул `All returned supply constraints` (попытки
  L4 → 3090 → A5000).
- **`tts`:** test pod — NVIDIA GeForce RTX 4090 (сток есть, CUDA 13.2);
  CUDA-список — только реальные версии `13.2/13.0/12.6/12.4`; пулы листинга
  расширены до `ADA_24,AMPERE_24,AMPERE_48`.
- Версия `0.2.1`; контракт `tts-serverless/v1`, обработчик, тесты и манифест не
  менялись; тестовый образ по-прежнему без CUDA. Живые шаги — прежние
  `TODO(live)`.

## [0.2.0] — 2026-11-17

Релиз для публикации на RunPod Hub: метаданные листинга и build-тест, плюс
health-проверка без синтеза.

### Добавлено

- **RunPod Hub** (`.runpod/hub.json`, `.runpod/tests.json`): листинг (GPU-пул
  `ADA_24,AMPERE_48`, CUDA 12.8–13.0, 25 GB container disk, env-переменные) и
  build-тест `action=health`.
- **Health** (`src/tts_worker/health.py`, contract §3): вход
  `{"action": "health"}` → `{status, volume_mounted, engine, aligner}`.
  Проверяются только смонтированный том и наличие pinned-файлов engine/aligner
  на нём (без хеширования, синтеза и выравнивания); статусы
  `ok`/`starting`/`degraded`.
- **Схема входа** допускает `action: health` без текста/голоса/рендера
  (аддитивно в `tts-serverless/v1`); примеры `health.request.json`/
  `health.response.json`, health-тесты и contract-тесты на health.
- Версия `0.2.0` (pyproject, Dockerfile, `__version__`, Hub-метаданные);
  README — раздел Health и шаг публикации через Hub.

### Не менялось

- Контракт генерации `tts-serverless/v1`, телеметрия, pinned-манифест и данные
  нормализации. Живой движок/выравнивание и CUDA-база образа — прежние
  live-шаги (`TODO(live)`).

## [0.1.0] — 2026-11-17

Первый релиз: контракт `tts-serverless/v1` (одна фраза → 1–2 дубля), сборка
под Qwen3-TTS 1.7B Base и GigaAM-v3 (words + WER), pinned-манифест тома.
Живой синтез и выравнивание ещё не подключены — `TODO(live)` в
`src/tts_worker/engine.py` и `src/tts_worker/aligner.py`; реальная задача
падает видимыми `engine_unavailable`/`aligner_unavailable`, а не тишиной.

### Добавлено

- **Контракт `tts-serverless/v1`** (`contract/`): вход `{request_id, text,
  language, voice, speed, takes, seed, window, render, aligner}`, выход
  `{request_id, takes[...], telemetry}`; дубль — `{audio_b64 | audio_url,
  duration_seconds, seed, words, wer}`, телеметрия — `{engine,
  engine_version, aligner_version, model_hash, gpu_seconds, license}`.
  JSON-схемы входа/выхода, примеры запроса и ответа (base64 и presigned URL),
  документ контракта с лимитами и кодами ошибок.
- **Handler** (`src/tts_worker/handler.py`): ровно `takes` дублей (1–2), факты
  WAV из заголовка, `window` — только трассировка (воркер не подгоняет и не
  растягивает фразу), выключенный `aligner` → `words=[]`, `wer=null`; пустой
  или битый звук, неверное число дублей, отсутствующий факт — ошибка, не
  успех. Модель не выбирается: её нет в контракте (строгая схема входа), она —
  свойство образа и тома.
- **Движок и aligner**: Qwen3-TTS 1.7B Base (Apache-2.0, RU в 10 языках) и
  GigaAM-v3 (MIT) за `TODO(live)`-хуками; подключение не меняет контракт.
  Нормализация текста — данные `data/normalization.ru.json` (числа,
  аббревиатуры, бренды, ударения; непокрытые формы остаются как написаны и
  видны в QC). Версия словаря в телеметрию не входит — её фиксирует снимок
  на стороне сервиса (контракт §1.2).
- **Телеметрия из фактов исполнения**: `engine`, `engine_version`,
  `aligner_version`, `model_hash` (sha256 исполненных весов, расхождение с
  манифестом — `provision_hash_mismatch`), `gpu_seconds`, `license`.
- **Выдача результата**: base64 с порогом `OUTPUT_INLINE_MAX_MB`, presigned
  `audio_url` в S3 для крупных дублей (`OUTPUT_URL_TTL_SECONDS`).
- **Том и веса**: `models-manifest.txt` с pinned URL, HF-ревизией и sha256 для
  Qwen3-TTS 1.7B (~3.86 GB + speech tokenizer ~0.68 GB) и GigaAM-v3
  (~0.45 GB); ~5.1 GB, том ≥ 15 GB. `populate-volume.sh` отказывает URL без
  `/resolve/<40-hex-commit>/`, проверяет sha256, идемпотентен и докачивает
  `.tmp` после обрыва.
- **Образ**: слой на `python:3.12-slim` для структурной сборки без GPU
  (CUDA-база, pinned torch и пакеты моделей — `TODO(live)`), без весов и
  секретов; ComfyUI не используется, наружу только RunPod handler.
- **Тесты**: 123 теста без GPU, сети, torch и runpod (схемы и примеры
  контракта, happy path дублей, пустой/битый звук, «воркер не выбирает
  модель», нормализация по данным файла, `window` без подгонки, выключенный
  aligner, манифест, storage); `ruff check` — чисто.

### Ограничения релиза

- Живой синтез и выравнивание не подключены (`TODO(live)`): нужны pinned
  CUDA-образ с torch/Qwen3-TTS/GigaAM и warm-load обеих моделей на старте
  (cold start 3–10 мин на стенде, амортизируется фразовым батчем).
- `data/normalization.ru.json` — baseline воркера; экспорт единого источника
  словарей (`shared/seeds`) и его хеш в снимке сервиса — отдельный шаг.
- Endpoint и том не созданы; замеры WER/latency/GPU-секунд и пилот 20–30 фраз
  (WER/MOS, план §11) не выполнены — внешний блокер приёмки.
