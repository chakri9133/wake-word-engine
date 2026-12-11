"""A JSON card beside each exported model, for the device that runs it.

The cutoff stays 0.5 because calibration is folded into the weights. The sliding window is the
16 encoder frames the score looks at; each step moves that window forward by 80 ms.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import WakeWordConfig
from .export import CHUNK, WARMUP_S
from .nn import FRAME, N_CTX, SR

PROBABILITY_CUTOFF = 0.5
DEBOUNCE_S = 2.0  # same pause used while calibrating and by the microphone listener
HOP_MS = FRAME * 1000 // SR


def write_model_card(
    path: Path, config: WakeWordConfig, accents: list[str] | None = None
) -> Path:
    """Write `<model filename>.json` next to an exported model and return that path."""
    card = build_model_card(path, config, accents)
    dest = path.with_name(path.name + ".json")
    dest.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return dest


def build_model_card(
    path: Path, config: WakeWordConfig, accents: list[str] | None = None
) -> dict[str, Any]:
    """The device-facing facts for one exported file. Counts come from `config`."""
    micro = path.stem.endswith("_micro") or path.suffix.lower() == ".tflite"
    tflite = path.suffix.lower() == ".tflite"
    card: dict[str, Any] = {
        "card_version": 1,
        "wake_word": config.wakeword,
        "language": config.language,
        "file": path.name,
        "model": "micro" if micro else "standard",
        "format": "tflite" if tflite else "onnx",
        "quantization": "int8" if tflite else "float32",
        "probability_cutoff": PROBABILITY_CUTOFF,
        "false_alarms_per_hour": config.target_fpph,
        "debounce_seconds": DEBOUNCE_S,
        "sample_rate_hz": SR,
        "channels": 1,
        "sliding_window": {
            "context_frames": N_CTX,
            "context_seconds": round(N_CTX * FRAME / SR, 2),
            "hop_ms": HOP_MS,
            "hop_samples": FRAME,
        },
        "warmup_seconds": WARMUP_S,
        "audio_chunk_samples": CHUNK,
        "training": {
            "wake_word_clips": config.n_positive,
            "similar_clips": config.n_confusable,
            "sentence_clips": config.n_sentence,
            "steps": config.micro_steps if micro else config.steps,
        },
    }
    if config.pronunciations:
        card["pronunciations"] = dict(config.pronunciations)
    chosen = [item.strip() for item in (accents or []) if item and item.strip()]
    if chosen:
        card["accents"] = chosen
    if tflite:
        card["quantization_scope"] = ["weights", "activations", "inputs", "outputs"]
        card["score"] = {
            "meaning": "probability",
            "stored_as": "int8",
            "compare": "dequantize the score, then trigger when it is at least probability_cutoff",
        }
    else:
        card["score"] = {
            "meaning": "probability",
            "stored_as": "float32",
            "compare": "trigger when the score is at least probability_cutoff",
        }
    if micro:
        card["input"] = _micro_input(path)
    else:
        card["input"] = {
            "kind": "pcm_f32",
            "samples": CHUNK,
            "state": "Feed each state output back in on the next step.",
        }
    return card


def _micro_input(path: Path) -> dict[str, Any]:
    """What an ESP-style device feeds: 8 log-mel frames per 80 ms, plus state."""
    spec: dict[str, Any] = {
        "kind": "log_mel",
        "frames": 8,
        "mels": 40,
        "fft": 512,
        "window": 400,
        "hop": 160,
        "fmin_hz": 40,
        "fmax_hz": 7600,
        "state": "Copy each s<i>_out into s<i> after every step.",
    }
    params = _mel_params(path)
    if params is not None:
        spec["mel_params"] = [_shown(value) for value in params]
    return spec


def _shown(value: float) -> float:
    """The trained constant, without the noise of a float32 round trip."""
    for known in (1e-9, 1e-6, 9.0, 6.0, 4.0):
        if abs(value - known) <= abs(known) * 1e-5:
            return known
    return float(f"{value:.6g}")


def _mel_params(path: Path) -> tuple[float, float, float] | None:
    if not path.is_file():
        return None
    from .micro import read_mel_params

    return read_mel_params(path)
