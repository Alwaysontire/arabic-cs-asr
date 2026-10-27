# Общие функции setup-скриптов (source, не запускать напрямую)

# resolve_gpu <auto|a100|5090> -> печатает имя uv-группы ("" — без GPU-группы, Mac/CPU)
resolve_gpu() {
    local want
    want="$(echo "$1" | tr '[:upper:]' '[:lower:]')"
    case "$want" in
        a100|5090) echo "$want"; return ;;
        auto) ;;
        *) echo "[setup] ERROR: неизвестная GPU '$1' (ожидается a100 | 5090 | auto)" >&2; exit 1 ;;
    esac
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo ""
        return
    fi
    local name
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
    case "$name" in
        *5090*|*Blackwell*|*B200*|*B100*) echo "5090" ;;
        *A100*|*A10*|*A40*|*A6000*|*L40*|*L4*|*4090*|*3090*|*H100*) echo "a100" ;;
        *) echo "[setup] WARN: GPU '$name' не распознана — беру a100 (cu126); укажите явно при ошибке" >&2; echo "a100" ;;
    esac
}

# Индекс PyTorch под группу
torch_index() {
    case "$1" in
        5090) echo "https://download.pytorch.org/whl/cu128" ;;
        a100) echo "https://download.pytorch.org/whl/cu126" ;;
        *) echo "" ;;
    esac
}

ensure_uv() {
    if ! command -v uv >/dev/null 2>&1; then
        echo "[setup] uv not found, installing via astral.sh installer..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
        if [ -d "$HOME/.local/bin" ] && [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
            export PATH="$HOME/.local/bin:$PATH"
        fi
        command -v uv >/dev/null 2>&1 || { echo "[setup] ERROR: uv не в PATH; перезапустите shell." >&2; exit 1; }
    fi
    echo "[setup] uv: $(uv --version)"
}
