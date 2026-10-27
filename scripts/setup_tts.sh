#!/usr/bin/env bash
# Окружение TTS-сервера FireRedTTS3 на GPU-машине (отдельный venv: свои пины transformers / flash-attn).
#
#   bash scripts/setup_tts.sh            # GPU по nvidia-smi
#   bash scripts/setup_tts.sh 5090       # torch 2.8.0 cu128
#   bash scripts/setup_tts.sh a100       # torch 2.8.0 cu126
#
#   клон FireRedTTS3 -> third_party/FireRedTTS3/.venv -> torch под GPU -> requirements
#   -> flash-attn (если есть готовый wheel) -> веса с HF -> fastText lid.176 -> проверка
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="${TTS_REPO:-$PROJECT_ROOT/third_party/FireRedTTS3}"
TORCH_VERSION="2.8.0"   # пин FireRedTTS3 (requirements.txt)

# shellcheck source=scripts/_gpu.sh
. "$SCRIPT_DIR/_gpu.sh"
GPU="$(resolve_gpu "${1:-auto}")"
[ -n "$GPU" ] || { echo "[tts] ERROR: nvidia-smi не найден — TTS-серверу нужна NVIDIA GPU (для отладки: --backend dummy)" >&2; exit 1; }
INDEX="$(torch_index "$GPU")"
echo "[tts] GPU group: $GPU | torch index: $INDEX | repo: $REPO"
ensure_uv

# 1. Клон репозитория (повторный запуск — git pull).
if [ -d "$REPO/.git" ]; then
    git -C "$REPO" pull --ff-only
else
    git clone https://github.com/FireRedTeam/FireRedTTS3.git "$REPO"
fi
cd "$REPO"

# 2. venv + torch нужной CUDA-сборки ПЕРВЫМ: дальше requirements увидят его и не заменят на PyPI-сборку.
[ -d .venv ] || uv venv --python 3.10 .venv
PY=.venv/bin/python
uv pip install --python "$PY" "torch==$TORCH_VERSION" "torchaudio==$TORCH_VERSION" --index-url "$INDEX"

# 3. Остальные зависимости FireRedTTS3; torch / torchaudio / flash-attn — отдельно.
grep -viE '^(torch|torchaudio|flash[-_]attn)([=<>~ ]|$)' requirements.txt > .requirements.filtered.txt
uv pip install --python "$PY" -r .requirements.filtered.txt
uv pip install --python "$PY" fastapi uvicorn soundfile "huggingface_hub[cli]"

# 4. flash-attn: setup.py сначала качает готовый wheel под (torch, CUDA, python); если его нет —
#    собирает из исходников (нужен nvcc, 30+ минут). Под sm_120 (5090) готового может не быть.
FA_VERSION="$(grep -iE '^flash[-_]attn' requirements.txt | sed -E 's/.*==//' || true)"
if [ -n "$FA_VERSION" ]; then
    echo "[tts] flash-attn $FA_VERSION..."
    uv pip install --python "$PY" packaging ninja wheel psutil setuptools
    if ! MAX_JOBS="${MAX_JOBS:-8}" uv pip install --python "$PY" --no-build-isolation "flash-attn==$FA_VERSION"; then
        echo "[tts] WARN: flash-attn не установился (нет готового wheel и nvcc?)." >&2
        echo "[tts]       Сервер всё равно проверим ниже: если FireRedTTS3 работает без него — ок." >&2
    fi
fi

# 5. Веса модели.
[ -d pretrained_models ] && [ -n "$(ls -A pretrained_models 2>/dev/null)" ] \
    || .venv/bin/hf download FireRedTeam/FireRedTTS3 --local-dir pretrained_models/

# 6. fastText lid.176: автоопределение языка (synthesis.tts.language: null) без него не работает.
LID_DIR=fireredtts3/utils/llm_tn/models
if [ ! -f "$LID_DIR/lid.176.ftz" ]; then
    mkdir -p "$LID_DIR"
    curl -fsSL -o "$LID_DIR/lid.176.ftz" https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz \
        || echo "[tts] WARN: lid.176.ftz не скачался — задайте synthesis.tts.language явно" >&2
fi

# 7. torchcodec (пин FireRedTTS3) использует системный ffmpeg.
command -v ffmpeg >/dev/null 2>&1 || echo "[tts] WARN: ffmpeg не найден (apt install ffmpeg) — нужен torchcodec" >&2

# 8. Проверка: torch видит карту, FireRedTTS3 импортируется.
"$PY" - <<'EOF'
import torch
cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
print(f"[tts] torch {torch.__version__} | {torch.cuda.get_device_name(0)} | {cap}")
assert cap in torch.cuda.get_arch_list(), f"torch не собран под {cap}"
from fireredtts3.core import FireRedTTS3  # noqa: F401
print("[tts] fireredtts3 импортируется")
EOF

echo
echo "[tts] Done. Запуск (в tmux / screen):"
echo "  $REPO/.venv/bin/python $SCRIPT_DIR/tts_server.py --port 9000"
echo "  curl localhost:9000/health"
