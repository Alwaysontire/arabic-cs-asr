"""HTTP-сервер TTS для пайплайна synthesis (на той же GPU-машине, что и kedro)

Самодостаточный скрипт: не импортирует src и живёт в отдельном venv FireRedTTS3
(у него свои пины transformers / flash-attn). Окружение ставит scripts/setup_tts.sh:

    bash scripts/setup_tts.sh 5090          # или a100
    third_party/FireRedTTS3/.venv/bin/python scripts/tts_server.py

Проверка пайплайна без GPU и модели (тон вместо речи):
    uv run --with fastapi --with uvicorn python scripts/tts_server.py --backend dummy

API (без состояния — промпт приходит в каждом запросе и кэшируется по хешу):
    GET  /health      -> {"backend": ..., "ready": true}
    POST /synthesize  {text, prompt_text, prompt_audio_b64, language, do_tn} -> audio/wav
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import logging
import sys
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import BaseModel

logger = logging.getLogger("tts_server")

DEFAULT_REPO = Path(__file__).resolve().parent.parent / "third_party" / "FireRedTTS3"


class SynthRequest(BaseModel):
    text: str
    prompt_text: str
    prompt_audio_b64: str
    language: str | None = None
    do_tn: bool = False


class DummyBackend:
    """Тон с огибающей, длина ~ длине текста: для отладки клиента и пайплайна без модели"""

    name = "dummy"

    def load_prompt(self, audio: np.ndarray, sr: int):
        return audio, sr

    def generate(self, *, text, prompt_text, prompt_audio, prompt_sr, language, do_tn):
        sr = 24000
        t = np.arange(int(sr * max(1.0, len(text) / 14))) / sr
        audio = 0.2 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
        return audio.astype(np.float32), sr


class FireRedBackend:
    """FireRedTTS3 Base: zero-shot клонирование голоса по промпту (wav + его транскрипция)"""

    name = "firered"

    def __init__(self, repo: Path, model_dir: Path, use_llm_tn: bool):
        sys.path.insert(0, str(repo))
        from fireredtts3.core import FireRedTTS3

        self.tts = FireRedTTS3(str(model_dir), use_wetext=True, use_llm_tn=use_llm_tn)

    def load_prompt(self, audio: np.ndarray, sr: int):
        import torch

        # Формат как у torchaudio.load: [channels, samples]
        return torch.from_numpy(np.ascontiguousarray(audio.T)), sr

    def generate(self, *, text, prompt_text, prompt_audio, prompt_sr, language, do_tn):
        audio, sr = self.tts.generate(
            language=language,
            prompt_text=prompt_text,
            prompt_audio=prompt_audio,
            prompt_audio_sr=prompt_sr,
            text=text,
            do_tn=do_tn,
        )
        if hasattr(audio, "detach"):
            audio = audio.detach().float().cpu().numpy()
        return np.asarray(audio, dtype=np.float32).reshape(-1), int(sr)


def create_app(backend, prompt_cache_size: int = 512):
    from fastapi import FastAPI, HTTPException, Response

    app = FastAPI(title="TTS server")
    # Одна модель на GPU: генерация строго по очереди; параллельные запросы клиента
    # лишь держат очередь заполненной (пока один синтезируется, следующий уже декодирован)
    gpu_lock = threading.Lock()
    prompts: dict[str, tuple] = {}

    def get_prompt(b64: str):
        data = base64.b64decode(b64)
        key = hashlib.sha256(data).hexdigest()
        if key not in prompts:
            if len(prompts) >= prompt_cache_size:
                prompts.pop(next(iter(prompts)))
            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            prompts[key] = backend.load_prompt(audio, sr)
        return prompts[key]

    @app.get("/health")
    def health():
        return {"backend": backend.name, "ready": True}

    @app.post("/synthesize")
    def synthesize(req: SynthRequest):
        if not req.text.strip():
            raise HTTPException(400, "Пустой текст")
        prompt_audio, prompt_sr = get_prompt(req.prompt_audio_b64)
        try:
            with gpu_lock:
                audio, sr = backend.generate(
                    text=req.text, prompt_text=req.prompt_text, prompt_audio=prompt_audio,
                    prompt_sr=prompt_sr, language=req.language, do_tn=req.do_tn,
                )
        except Exception as e:  # ошибка одной строки не роняет сервер: клиент пометит tts_ok=False
            logger.exception("Синтез не удался: %r", req.text[:80])
            raise HTTPException(500, f"{type(e).__name__}: {e}") from e
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
        return Response(content=buf.getvalue(), media_type="audio/wav")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["firered", "dummy"], default="firered")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="Клон FireRedTeam/FireRedTTS3")
    parser.add_argument("--model-dir", type=Path, default=None, help="По умолчанию <repo>/pretrained_models")
    parser.add_argument("--use-llm-tn", action="store_true", help="LLM-нормализация FireRedTTS3 (нужен .env в repo)")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 — если клиент на другой машине")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    if args.backend == "dummy":
        backend = DummyBackend()
    else:
        backend = FireRedBackend(args.repo, args.model_dir or args.repo / "pretrained_models", args.use_llm_tn)

    import uvicorn
    uvicorn.run(create_app(backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
