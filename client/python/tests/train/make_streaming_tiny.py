"""Regenerate `streaming_tiny.onnx` (tiny random-weight streaming model) and
`streaming_tiny_expected.json` (the Python runtime's per-80 ms scores of the 3 s chirp the Swift
test generates).

    uv run python client/python/tests/train/make_streaming_tiny.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from sirena.wakeword import WakeWordModel
from sirena.wakeword_train.export import export_streaming
from sirena.wakeword_train.nn import Detector, Encoder, Head

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "streaming_tiny.onnx"


def chirp() -> np.ndarray:
    t = np.arange(16_000 * 3) / 16_000.0
    return np.trunc(np.sin(2.0 * np.pi * (150.0 + 400.0 * t) * t) * 9000.0).astype(np.int16)


def main() -> None:
    # BLACKWELL:START
    import sys

    bw_root = next(
        (p for p in Path(__file__).resolve().parents if (p / "blackwell_sdk.py").is_file()),
        None,
    )
    if bw_root is not None and str(bw_root) not in sys.path:
        sys.path.insert(0, str(bw_root))
    from blackwell_sdk import Blackwell

    # One export step. This script builds a fixed fixture; it does not train.
    total_steps = 1
    bw = Blackwell(total_steps=total_steps, project_dir=bw_root)
    # BLACKWELL:END

    torch.manual_seed(0)
    enc = Encoder(dim=32, d=64, layers=2, heads=2, ff=2, k=7, left=16, sub_c=16)
    det = Detector(enc, Head(32, 32, 1, n_heads=2)).eval()

    # BLACKWELL:START
    ckpt = bw.latest_checkpoint()
    start = 0
    if ckpt:
        state = torch.load(ckpt.path)
        det.load_state_dict(state["model"])
        start = int(ckpt.step)
    # BLACKWELL:END

    for n in range(start + 1, total_steps + 1):
        export_streaming(det, OUT, metadata={"wake_word": "streaming tiny"})
        pcm = chirp()
        model = WakeWordModel(models=[OUT])
        scores = [
            model.predict(pcm[i : i + 1280])["streaming_tiny"]
            for i in range(0, len(pcm) - 1279, 1280)
        ]
        OUT.with_name("streaming_tiny_expected.json").write_text(
            json.dumps({"sample_rate": 16000, "scores": scores}) + "\n"
        )
        print(f"{OUT} ({OUT.stat().st_size / 1e3:.0f} kB), {len(scores)} expected scores")

        # BLACKWELL:START
        bw.progress(n, metrics={"scores": float(len(scores))})
        bw.milestone("fixture-exported")

        def save_fn(path: str, model: Detector = det, step: int = n) -> None:
            torch.save({"model": model.state_dict(), "step": step}, path)

        if bw.checkpoint_due(n, every=1) or bw.should_stop:
            bw.checkpoint(n, save_fn)
        if bw.should_stop:
            bw.exit_paused()
        # BLACKWELL:END

    # BLACKWELL:START
    bw.complete()
    # BLACKWELL:END


if __name__ == "__main__":
    main()
