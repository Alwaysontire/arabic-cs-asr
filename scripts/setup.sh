#!/usr/bin/env bash
# Per-project setup. Запускается ОДИН раз после git clone (Mac / Linux).
#
#   bash scripts/setup.sh            # GPU определяется по nvidia-smi (A100 / 5090), на Mac — без группы
#   bash scripts/setup.sh 5090       # явно: torch cu128 (Blackwell)
#   bash scripts/setup.sh a100       # явно: torch cu126 (Ampere)
#
#   uv (если нет) -> Python 3.11 -> uv sync --group <gpu> из uv.lock -> conf/local -> проверки
#
# TTS-сервер ставится отдельно: bash scripts/setup_tts.sh <gpu>
set -euo pipefail

PROJECT_NAME="arabic-cs-asr"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# shellcheck source=scripts/_gpu.sh
. "$SCRIPT_DIR/_gpu.sh"
GPU="$(resolve_gpu "${1:-auto}")"
echo "[setup] Project: $PROJECT_NAME | Root: $PROJECT_ROOT | Platform: $(uname -s) | GPU group: ${GPU:-none}"

# 1. uv: установить, если нет.
ensure_uv

# 2. Python 3.11 через uv (без sudo); версия зафиксирована в .python-version.
uv python find 3.11 >/dev/null 2>&1 || uv python install 3.11

# 3. Зависимости из uv.lock. --frozen: lock не переписывается, ставится ровно то, что закоммичено.
GROUP_ARGS=""
[ -n "$GPU" ] && GROUP_ARGS="--group $GPU"
echo "[setup] uv sync $GROUP_ARGS"
# shellcheck disable=SC2086  # GROUP_ARGS — намеренно без кавычек (может быть пустым)
if [ -f uv.lock ]; then
    uv sync --frozen $GROUP_ARGS
else
    uv sync $GROUP_ARGS
fi

# 4. Проверка torch / CUDA: сборка должна знать архитектуру карты (sm_120 для 5090).
uv run python - <<'EOF' || echo "[setup] WARN: проверка torch не прошла" >&2
import torch
print(f"[setup] torch {torch.__version__} | CUDA {torch.version.cuda} | GPU: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    print(f"[setup] {torch.cuda.get_device_name(0)} | {arch} | собрано под: {torch.cuda.get_arch_list()}")
    if arch not in torch.cuda.get_arch_list():
        raise SystemExit(f"[setup] ERROR: torch не собран под {arch} — не та группа (a100 / 5090)?")
    torch.ones(1, device="cuda").add_(1)
EOF

# 5. conf/local — локальные overrides/секреты kedro (в git не попадают).
mkdir -p conf/local

# 6. Diagnostic: Kedro видит проект и пайплайны.
echo "[setup] Kedro pipelines:"
uv run kedro registry list 2>/dev/null | grep -E '^- ' || echo "[setup] WARN: kedro registry list не отработал" >&2

echo
echo "[setup] Done. Day-to-day:"
echo "  uv run kedro run --pipeline data_processing     # реальные данные -> data/processed/asr_dataset.parquet"
echo "  uv run kedro run --pipeline synthesis           # синтетика (нужен TTS-сервер: scripts/setup_tts.sh)"
echo "  uv run pytest                                   # тесты"
