"""Speak with Qwen3-TTS in its own environment.

The training environment cannot import this package: qwen-tts pins
transformers 4.57.3, and the trainer needs a newer huggingface-hub.
The parent process writes one JSON job per line and reads one JSON reply.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    # Qwen prints install warnings on stdout. Replies have to stay one JSON line.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    sys.stdout = real_stdout
    repos = {
        "qwen3-tts-0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "qwen3-tts-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    }
    models: dict[str, Qwen3TTSModel] = {}

    def engine(model: str) -> Qwen3TTSModel:
        if model not in models:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            models[model] = Qwen3TTSModel.from_pretrained(
                repos[model], device_map=device, dtype=dtype
            )
        return models[model]

    def speak(job: dict[str, str]) -> dict[str, object]:
        wavs, sr = engine(job["model"]).generate_custom_voice(
            text=job["text"],
            language="English",
            speaker=job["speaker"],
            instruct=job.get("instruct") or None,
        )
        audio = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
        path = Path(job["wav"])
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, audio, int(sr), format="WAV")
        return {"ok": True, "sr": int(sr)}

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = speak(json.loads(line))
        except Exception as exc:  # reported to the parent as text
            reply = {"ok": False, "error": str(exc)}
        real_stdout.write(json.dumps(reply) + "\n")
        real_stdout.flush()


if __name__ == "__main__":
    main()
