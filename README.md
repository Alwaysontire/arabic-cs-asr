# arabic-cs-asr

Дообучение ASR (Whisper) для арабской речи с вставками на английском и французском.
Логика оркестрируется kedro, параметры лежат в `conf/base/*.yml`.

Сейчас в проекте есть подготовка данных и генерация синтетики. Обучение (SFT, LoRA blending, RL) будет следующим этапом.

| Пайплайн | Что делает | Выход |
|---|---|---|
| `data_processing` | реальная речь (манифесты / HF) → нормализация, разметка языков | `data/processed/asr_dataset.parquet` |
| `synthesis` | корпус → CS-текст (LLM) → FireRedTTS3 → round-trip отбраковка → отчёт | `data/synthesis/<synth_name>/` |

## Запуск на GPU-сервере (A100 / RTX 5090)

Всё запускается на одной машине: TTS пишет аудио, а судья Whisper читает его там же.
FireRedTTS3 работает в отдельном venv за HTTP на `localhost:9000`, потому что у него свои пины transformers и flash-attn.

```bash
git clone <repo> arabic-cs-asr && cd arabic-cs-asr
bash scripts/setup.sh            # GPU по nvidia-smi; явно: setup.sh a100 | setup.sh 5090
bash scripts/setup_tts.sh        # FireRedTTS3 + веса -> third_party/

# tmux 1: TTS-сервер
third_party/FireRedTTS3/.venv/bin/python scripts/tts_server.py

# tmux 2: пайплайны
uv run kedro run --pipeline data_processing      # один раз; источники в conf/base/source.yml
uv run kedro run --pipeline synthesis
SYNTH_NAME=v2 uv run kedro run --pipeline synthesis   # другая версия синтетики, v1 не перетирается
```

Группы зависимостей отличаются только сборкой torch 2.8.0: `a100` берёт cu126, `5090` берёт cu128 (Blackwell, нужен драйвер ≥ 570).
На Mac `uv sync` ставит torch с PyPI без группы.

**На 5090:** готового wheel flash-attn под `sm_120` может не быть. Тогда `setup_tts.sh` пытается собрать его из исходников (нужен `nvcc`, это 30+ минут), а если не выходит, предупреждает и продолжает установку.

## Что настроить перед первым прогоном

- **`conf/base/source.yml`.** Включить источники реальной CS-речи (`enabled: true`, `path`, `column_map`).
- **`conf/base/synthesis.yml`:**
  - `corpus.*`: откуда брать текст (UltraChat, свой txt, транскрипции готовых CS-датасетов);
  - `codeswitch`: OpenAI-совместимый endpoint LLM, которая переписывает текст в диалект со вставками (vLLM с Qwen и т.п.). Ключ берётся из переменной `LLM_API_KEY`;
  - `tts.prompts`: голоса для zero-shot клонирования, 4–15 с живой речи с точной транскрипцией. По умолчанию они подбираются из `asr_dataset`, так что сначала нужно прогнать `data_processing`.
- **`conf/local/`.** Локальные переопределения и секреты, в git не попадают.

## Round-trip отбраковка

Whisper-large-v3 распознаёт синтез без форсирования языка, и результат сравнивается с исходным текстом.
При `judge_scope: matrix` (по умолчанию) отбраковка смотрит только на арабскую часть. Сам Whisper плохо распознаёт code-switching, и при оценке всего текста он выкидывал бы как раз сложные примеры.

| Проверка | Порог | Что ловит |
|---|---|---|
| `cer_matrix` | `≤ 0.15` | CER по арабским словам; вставки и их транслитерации (`راوتر`) не штрафуются |
| `len_ratio` | `[0.7, 1.3]` | пропуски, обрывы, повторы TTS |
| `chars_per_sec` | `[4, 30]` | тишину и «зажёванную» речь |
| `duration` | `≤ 30 с` | записи длиннее окна Whisper |

`cs_recall` (доля вставок, распознанных дословно) выводится только в отчёт.
Прежнее поведение, CER и WER по всему тексту, включается через `judge_scope: full`.
В `report.html` есть кривые доли прошедших записей в зависимости от порога и примеры отбракованных.

## Проверка без GPU (smoke)

Env `smoke` пишет в `data/smoke/`. Вместо речи `dummy`-бэкенд отдаёт тон, судьёй работает whisper-tiny на CPU.
Почти всё уходит в отбраковку, и это нормально: проверяется только то, что пайплайны проходят от начала до конца.

```bash
uv sync
uv run pytest
uv run kedro run --env smoke --pipeline data_processing
uv run --extra tts-server python scripts/tts_server.py --backend dummy &
uv run kedro run --env smoke --pipeline synthesis
```
