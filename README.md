# Arabic Code-Switching ASR

Полное дообучение, LoRA и Blended LoRA для Whisper и Wav2Vec2 (CTC) на арабской речи с английскими и французскими вставками.

## Установка

### Windows x64 (PowerShell 5.1 или 7)

Установите драйвер NVIDIA для обучения на GPU. Если команды `uv` ещё нет, выполните `winget install --id astral-sh.uv -e` и откройте новое окно PowerShell.

Из корня проекта запустите установку и проверку окружения.

```powershell
.\scripts\setup.ps1
uv run --no-sync pytest -q
```

Скрипт использует Python 3.11 из `.python-version`, устанавливает зависимости из `uv.lock` и проверяет пайплайны Kedro. При наличии `nvidia-smi` он выбирает сборку PyTorch по GPU и проверяет вычисления на CUDA. Для явного выбора используйте `.\scripts\setup.ps1 -Gpu 5090` (cu128), `-Gpu a100` (cu126) или `-Gpu cpu` (локальные тесты). На RTX 5090 ожидается `torch 2.8.0+cu128` и `sm_120`.

Для Kedro используйте `.\scripts\kedro.ps1`. Скрипт запускает Python с UTF-8 для кириллицы и арабского текста в логах и сохраняет выбранную сборку PyTorch. Для остальных команд используйте `uv run --no-sync`. Обычный `uv run` без группы может вернуть CPU-сборку. В этом случае повторите установку с нужной группой.

```powershell
.\scripts\kedro.ps1 run --env smoke
```

### Linux и macOS

```bash
bash scripts/setup.sh
uv run --no-sync kedro registry list
```

## Серии экспериментов

[Планы и журнал результатов](experiments/README.md) охватывают предобучение энкодера, zero-shot, LoRA и Blended LoRA. E01–E07 используют v1. Для готового кэша v4 предусмотрен [отдельный план E08–E10](experiments/whisper-v4.yml) с исходным Whisper. В журнале есть команды проверки данных и разбора CER на иноязычных вставках по сохранённым предсказаниям.

## Запуск

Без `--pipeline` Kedro запускает `data_processing`. Для проверки без корпуса и GPU используйте `uv run --no-sync kedro run --env smoke`.

Для полного дообучения Whisper large-v3 нужны CUDA, манифесты `data/splits/v1/` и исходное аудио.

```bash
RUN_NAME=whisper_01 uv run --no-sync kedro run --pipeline=full
```

Для каждого обучения задавайте новое `RUN_NAME`. Модель и метрики сохраняются в `runs/train/<RUN_NAME>/`.

В PowerShell задавайте имя отдельной командой `$env:RUN_NAME = "whisper_01"` перед `.\scripts\kedro.ps1 run --pipeline=full`. Значение сохраняется до следующего присваивания или закрытия окна.

### LoRA и Blended LoRA

Режим задаётся в [parameters_model.yml](conf/base/parameters_model.yml).

| `lora.enabled` | `lora.mode` | Обучение | LR |
| --- | --- | --- | --- |
| `false` | любой | Полное, по умолчанию | `1e-5` |
| `true` | `standard` | Один адаптер | `1e-4` |
| `true` | `blended` | Три адаптера и роутер | `1e-4` |

Запуск с готовыми выборками

```bash
RUN_NAME=whisper_lora_01 uv run --no-sync kedro run --pipeline=baseline --env lora
RUN_NAME=whisper_blended_01 uv run --no-sync kedro run --pipeline=baseline \
  --params="model.lora.enabled=true,model.lora.mode=blended"
```

Роутер выбирает одну смесь `ar/en/fr` на реплику по аудио. Цель при обучении задают доли слов с автоматическими метками `train.langs`. Вес ошибки задаётся в `training.trainer.router_loss_weight`.

В `best/` сохраняются адаптеры и процессор, а также роутер для Blended LoRA и CTC-голова для Wav2Vec2. Для распознавания нужна базовая модель из `adapter_config.json` или `blended_config.json`.

### Предобучение энкодера Whisper

Отдельный запуск на аудио без транскрипций. В [конфиге](conf/base/parameters_pretrain_encoder.yml) задаются манифест, маскирование и параметры обучения. Базовая модель берётся из `model.model_name_or_path`.

`data/unlabeled/manifest.jsonl` содержит по одной записи WAV или FLAC на строку. Пути считаются от манифеста.

```jsonl
{"utt_id":"a1","audio_filepath":"a.wav","group":"session-a","split":"train"}
{"utt_id":"b1","audio_filepath":"b.flac","group":"session-b","split":"val"}
```

Разделите записи по `group` до нарезки. Длинные файлы делятся на фрагменты автоматически. Для сверки с v1 нужны манифесты val и benchmark. Частичные дубли проверьте отдельно. Если корпус уже проверен вне проекта, можно передать `--params="data.frozen_dir=null"`.

В PowerShell для архива `asr-pretrain-encoder.zip` с манифестами в `data/unlabeled/holdouts/` выполните из корня проекта следующие команды. Распакуйте архив один раз в чистый каталог данных. Для запуска с готовыми сплитами LoRA также распакуйте `asr-baseline-v1.zip`.

```powershell
tar.exe -xkf .\asr-pretrain-encoder.zip
if ($LASTEXITCODE -ne 0) { throw "Pretrain archive extraction failed" }
$env:RUN_NAME = "encoder_01"
.\scripts\kedro.ps1 run --pipeline=pretrain_encoder --params="data.frozen_dir=data/unlabeled/holdouts"
```

После успешного предобучения можно запустить LoRA на сохранённой модели.

```powershell
$env:RUN_NAME = "adapted_01"
.\scripts\kedro.ps1 run --pipeline=baseline --env lora --params="model.model_name_or_path=runs/train/encoder_01/best,training.evaluate_benchmark=false"
```

В Bash со стандартным каталогом манифестов `data/splits/v1/` команды выглядят так.

```bash
RUN_NAME=encoder_01 uv run --no-sync kedro run --pipeline=pretrain_encoder
RUN_NAME=adapted_01 uv run --no-sync kedro run --pipeline=baseline --env lora \
  --params="model.model_name_or_path=runs/train/encoder_01/best,training.evaluate_benchmark=false"
```

Первый запуск выбирает эпоху по L1 на скрытых кадрах собственного val и пишет `pretrain.json`. В `best/` сохраняется Whisper с исходным декодером. Второй запуск использует эту модель для LoRA на подготовленных сплитах ASR.

## Пайплайны

| Пайплайн | Что делает | Результат |
| --- | --- | --- |
| `data_processing` | Сохраняет сплиты v1, нормализует текст и размечает языки слов | `asr_dataset.parquet`, `stats.json` |
| `prepare_baseline` | Упаковывает каждую выборку отдельно | `train.arrow`, `val.arrow`, `benchmark.arrow`, `info.json` |
| `pretrain_encoder` | Выбирает энкодер по masked L1 на собственном val | `best/`, `pretrain.json` |
| `zero_shot` | Оценивает модель на ASR val без обучения | `val.jsonl`, `run.json` |
| `training` | Выбирает лучшую эпоху по WER на val и один раз оценивает её на benchmark | `best/`, `run.json`, `metrics/benchmark.json`, `predictions/benchmark.parquet` |
| `inference` | Распознаёт val лучшей моделью | `predictions/val.parquet` |
| `evaluation` | Считает WER, CER, CER на вставках и CS recall на val и по корпусам | `metrics/val.json` |

### Граф `full`

```mermaid
flowchart LR
    data_processing --> prepare_baseline --> training --> inference --> evaluation
```

В `run.json` раздел `benchmark` содержит общие метрики и результаты по корпусам. В MLflow общие метрики имеют префикс `benchmark_`.

## Свой эксперимент

Если в `data/processed/baseline/` нет `benchmark.arrow`, один раз запустите `uv run --no-sync kedro run --pipeline=prepare_baseline`.

Для подбора параметров используйте только val и отключите итоговую оценку.

```bash
RUN_NAME=whisper_small_01 uv run --no-sync kedro run --pipeline=baseline \
  --params="model.model_name_or_path=openai/whisper-small,training.trainer.batch_size=4,training.evaluate_benchmark=false"
```

| Файл | Параметры |
| --- | --- |
| [source.yml](conf/base/source.yml) | Источники данных и путь к снимку |
| [text.yml](conf/base/text.yml) | Нормализация и разметка языков |
| [parameters_model.yml](conf/base/parameters_model.yml) | Модель, флаг и параметры LoRA |
| [parameters_training.yml](conf/base/parameters_training.yml) | Устройство, оптимизатор, размер батча и число эпох |
| [parameters_paths.yml](conf/base/parameters_paths.yml) | Каталоги подготовленных данных и результатов запуска |
