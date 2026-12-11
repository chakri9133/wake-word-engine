"""Wake-word clips from the local voices in ``selected-voices.md``.

Qwen3-TTS 0.6B and 1.7B already contain the speakers. CosyVoice 3.0 copies a
reference line spoken by the 1.7B model in that same speaker. The transcript
stored next to the reference is the line that was spoken.

Training reads the parquet this writes. This module does not train.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SR = 16000
LEAD_S = 0.3
TAIL_S = 0.4
MAX_USER_S = 5.0
# Spoken once per speaker and reused as that speaker's CosyVoice reference.
REFERENCE_TEXT = "This is a clear, calm English voice at a normal pace."
NATURAL = "Speak clear, calm English at a normal pace."

QWEN_06 = "qwen3-tts-0.6b"
QWEN_17 = "qwen3-tts-1.7b"
COSY = "cosyvoice-3"
MODELS = (QWEN_06, QWEN_17, COSY)
QWEN_REPO = {
    QWEN_06: "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    QWEN_17: "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
}
COSY_REPO = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"

# Qwen speaker ids. The voice file spells two of them with a space.
SPEAKER_IDS = {
    "ryan": "Ryan",
    "aiden": "Aiden",
    "uncle fu": "Uncle_Fu",
    "vivian": "Vivian",
    "sohee": "Sohee",
    "ono anna": "Ono_Anna",
}

EVERYDAY = (
    "The meeting starts at nine.",
    "Could you open the window?",
    "I left the keys on the table.",
    "The train arrives in five minutes.",
    "Please turn the lights off.",
    "We can talk about it tomorrow.",
    "The coffee is still hot.",
    "She closed the door quietly.",
    "It rained for most of the morning.",
    "He asked for a glass of water.",
    "The book is on the second shelf.",
    "I will call you after lunch.",
    "They walked across the park.",
    "The street was almost empty.",
    "Can you say that one more time?",
    "Breakfast is ready in the kitchen.",
)

_qwen_models: dict[str, Any] = {}
_cosy_model: Any = None
_qwen_worker: subprocess.Popen[str] | None = None
_qwen_worker_lock = threading.Lock()


@dataclass(frozen=True)
class Voice:
    name: str
    gender: str
    character: str
    speaker_id: str


@dataclass(frozen=True)
class VoiceSettings:
    voices: tuple[Voice, ...]
    speed: float
    pitch: float
    tone: str


def voices_file() -> Path | None:
    """``selected-voices.md`` next to the project, or ``SIRENA_WAKEWORD_VOICES``."""
    env = os.environ.get("SIRENA_WAKEWORD_VOICES")
    if env:
        return Path(env)
    starts = [Path.cwd(), Path(__file__).resolve()]
    seen: set[Path] = set()
    for start in starts:
        for directory in (start, *start.parents):
            if directory in seen:
                continue
            seen.add(directory)
            candidate = directory / "selected-voices.md"
            if candidate.is_file():
                return candidate
    return None


def load_voice_settings(path: Path | None = None) -> VoiceSettings:
    """Speakers, speed, pitch and tone from the voice file."""
    path = path or voices_file()
    if path is None:
        raise _setup_error(
            "selected-voices.md was not found. Put it in the project directory or set "
            "SIRENA_WAKEWORD_VOICES to its path."
        )
    text = path.read_text(encoding="utf-8")
    speed, pitch, tone = 1.0, 0.0, "Natural"
    section: str | None = None
    excluded: set[str] = set()
    voices: list[Voice] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.lower().startswith("not used:"):
            name = line.split(":", 1)[1].strip().strip(".").lower()
            if name:
                excluded.add(name)
        if line.startswith("### "):
            section = line[4:].strip().lower()
            continue
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 2 or "---" in cells[0]:
            continue
        key, value = cells[0], cells[1]
        if key == "Speed":
            speed = float(value)
        elif key == "Pitch":
            pitch = float(value)
        elif key == "Tone":
            tone = value
        elif section in ("male", "female") and key not in ("Voice", "Setting"):
            if key.lower() in excluded:
                continue
            speaker = SPEAKER_IDS.get(key.lower())
            if speaker is None:
                raise _setup_error(
                    f"{path.name} lists {key!r}, which has no Qwen speaker id. "
                    f"Known speakers: {', '.join(SPEAKER_IDS)}."
                )
            voices.append(Voice(key, section, value, speaker))
    if not voices:
        raise _setup_error(f"{path.name} has no speakers under Male or Female.")
    return VoiceSettings(tuple(voices), speed, pitch, tone)


def write_splits(
    config: Any,
    out: Path,
    splits: list[str],
    overwrite: bool = False,
    knobs: dict[str, Any] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    accents: list[str] | None = None,
) -> None:
    """Synthesize ``splits`` into ``out / data / <split>-*.parquet``.

    ``accents`` splits the clip budget across the chosen accents. An empty list keeps the
    voice file's own tone and every speaker. ``on_progress(done, total)`` reports clips spoken.
    """
    from .config import is_english

    if not is_english(config.language):
        raise _setup_error(
            f"selected-voices.md is for English clips. {config.language!r} has no voice list yet."
        )
    settings = load_voice_settings()
    if abs(settings.pitch) > 1e-6:
        raise _setup_error(
            f"selected-voices.md sets pitch {settings.pitch}. These models speak at pitch 0."
        )
    knobs = knobs or {}
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"
    if overwrite:
        for split in splits:
            for old in data.glob(f"{split}-*.parquet"):
                old.unlink()
    pending = [split for split in splits if not any(data.glob(f"{split}-*.parquet"))]
    if not pending:
        return
    chosen = [item.strip() for item in (accents or []) if item and item.strip()]
    fallback = NATURAL if settings.tone.lower() == "natural" else settings.tone
    names = ", ".join(voice.name for voice in settings.voices)
    logger.info("local voices (%s): %s", ", ".join(chosen) or settings.tone, names)
    for split in pending:
        n_pos, n_adv, n_speech = _counts(config, split, knobs)
        if chosen:
            jobs = _accent_jobs(config, settings.voices, chosen, n_pos, n_adv, n_speech)
        else:
            jobs = _jobs(config, settings.voices, n_pos, n_adv, n_speech)
        rows = []
        total = len(jobs)
        if on_progress is not None:
            on_progress(0, total)
        for done, job in enumerate(jobs, start=1):
            instruct = job.instruct or fallback
            audio = synthesize(job.text, job.voice, job.model, instruct, settings.speed)
            rows.append(_row(config, split, job, _clip(audio)))
            if on_progress is not None:
                on_progress(done, total)
        if rows:
            _write_parquet(out, split, rows)
        logger.info(
            "%s: %d clips (%d wake word, %d confusable, %d sentence)",
            split,
            len(rows),
            n_pos,
            n_adv,
            n_speech,
        )
    _write_bench_config(config, out, splits, knobs)


@dataclass(frozen=True)
class _Job:
    category: str
    text: str
    voice: Voice
    model: str
    index: int
    instruct: str = ""


def synthesize(text: str, voice: Voice, model: str, instruct: str, speed: float) -> np.ndarray:
    """One clip at 16 kHz, from the on-disk cache when this line was spoken before.

    One silent or failed take does not stop the run. That line is spoken by Qwen 1.7B,
    and a standby line is used only if that is silent too.
    """
    path = _cache_path(model, voice.speaker_id, text, instruct, speed)
    cached = _read_cached(path)
    if cached is not None:
        return cached
    audio = _speak_one(text, voice, model, instruct, speed)
    if not _audible(audio) and model != QWEN_17:
        logger.warning("%s was silent for %r. Speaking that line with Qwen 1.7B.", model, text)
        audio = _speak_one(text, voice, QWEN_17, instruct, speed)
    if not _audible(audio):
        logger.warning(
            "still silent for %r. Speaking a standby line so training can continue.", text
        )
        audio = _speak_one("hello there", voice, QWEN_17, instruct, speed)
    if not _audible(audio):
        raise _setup_error("a voice returned silence")
    _store(path, audio)
    return audio


def _speak_one(
    text: str, voice: Voice, model: str, instruct: str, speed: float
) -> np.ndarray:
    """Speak one line at 16 kHz. A CosyVoice failure speaks the same line with Qwen."""
    if model in QWEN_REPO:
        audio, src_sr = _speak_qwen(
            model, text, voice.speaker_id, instruct if model == QWEN_17 else ""
        )
        return _apply_speed(_resample(audio, src_sr, SR), speed)
    if model != COSY:
        raise _setup_error(f"unknown voice model {model!r}")
    try:
        audio, src_sr = _speak_cosy(text, voice, instruct, speed)
    except Exception as exc:
        logger.warning(
            "CosyVoice could not say %r (%s). Speaking that line with Qwen 1.7B.", text, exc
        )
        return _speak_one(text, voice, QWEN_17, instruct, speed)
    return _resample(audio, src_sr, SR)


def _audible(audio: np.ndarray) -> bool:
    return bool(len(audio)) and float(np.max(np.abs(audio))) >= 1e-4


def _read_cached(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(sr) != SR:
        audio = _resample(audio, int(sr), SR)
    if _audible(audio):
        return audio
    path.unlink(missing_ok=True)
    logger.warning("a saved clip was silent, so that line will be spoken again")
    return None


def _jobs(
    config: Any,
    voices: tuple[Voice, ...],
    n_pos: int,
    n_adv: int,
    n_speech: int,
    models: tuple[str, ...] = MODELS,
) -> list[_Job]:
    phrase = config.wakeword.strip()
    sentences = [line for line in EVERYDAY if phrase.lower() not in line.lower()]
    plan = (
        ("positive", n_pos, [phrase]),
        ("adversarial", n_adv, _confusables(config)),
        ("speech", n_speech, sentences),
    )
    jobs: list[_Job] = []
    for category, count, texts in plan:
        if count <= 0:
            continue
        if not texts:
            raise _setup_error(f"no {category} lines to speak for {phrase!r}")
        for i in range(count):
            jobs.append(
                _Job(
                    category,
                    texts[i % len(texts)],
                    voices[i % len(voices)],
                    models[i % len(models)],
                    i,
                )
            )
    return jobs


# US and UK have a speaker of their own. Indian and any other accent have to be asked for,
# and the 0.6B voice ignores that request, so those accents use 1.7B and CosyVoice only.
_ACCENT_PRESET: dict[str, tuple[str, frozenset[str] | None, tuple[str, ...]]] = {
    "us": (
        "Speak clear, calm American English at a normal pace.",
        frozenset({"aiden"}),
        MODELS,
    ),
    "uk": (
        "Speak clear, calm British English at a normal pace.",
        frozenset({"ryan"}),
        MODELS,
    ),
    "indian": (
        "Speak clear, calm Indian English at a normal pace.",
        None,
        (QWEN_17, COSY),
    ),
}
_ACCENT_ALIAS = {
    "us": "us",
    "u.s.": "us",
    "usa": "us",
    "american": "us",
    "united states": "us",
    "uk": "uk",
    "u.k.": "uk",
    "british": "uk",
    "britain": "uk",
    "united kingdom": "uk",
    "indian": "indian",
    "india": "indian",
    "indian english": "indian",
}


def _share(total: int, parts: int) -> list[int]:
    base, extra = divmod(max(total, 0), parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def _accent_choice(label: str) -> tuple[str, frozenset[str] | None, tuple[str, ...]]:
    key = _ACCENT_ALIAS.get(" ".join(label.lower().split()))
    if key is not None:
        return _ACCENT_PRESET[key]
    text = " ".join(label.split())
    return (f"Speak clear, calm {text} English at a normal pace.", None, (QWEN_17, COSY))


def _accent_jobs(
    config: Any,
    voices: tuple[Voice, ...],
    accents: list[str],
    n_pos: int,
    n_adv: int,
    n_speech: int,
) -> list[_Job]:
    """Split the clip budget across accents. Each accent keeps its own speakers and instruction."""
    jobs: list[_Job] = []
    cursor = 0
    shares = zip(
        accents,
        _share(n_pos, len(accents)),
        _share(n_adv, len(accents)),
        _share(n_speech, len(accents)),
        strict=True,
    )
    for label, n_p, n_a, n_s in shares:
        instruct, names, models = _accent_choice(label)
        picked = tuple(voice for voice in voices if names is None or voice.name.lower() in names)
        if not picked:
            raise _setup_error(f"no speaker in selected-voices.md matches the {label} accent")
        for job in _jobs(config, picked, n_p, n_a, n_s, models):
            jobs.append(replace(job, index=cursor, instruct=instruct))
            cursor += 1
    return jobs


def append_user_clips(out: Path, config: Any, paths: list[Path], split: str = "train") -> int:
    """Add the person's own wake-word recordings as extra positive clips.

    Each file must be the wake word on its own, at most ``MAX_USER_S`` seconds. The rows land
    in a second shard so the generated clips stay put.
    """
    voice = Voice("Your recording", "User", "user", "upload")
    rows = []
    for index, path in enumerate(paths):
        job = _Job("positive", config.wakeword.strip(), voice, "upload", index)
        row = _row(config, split, job, _clip(_read_user_audio(path)))
        row["id"] = f"{split}-upload-{index:05d}"
        rows.append(row)
    if rows:
        _write_parquet(out, split, rows, shard=1)
    return len(rows)


def _read_user_audio(path: Path) -> np.ndarray:
    audio, sr = _decode_audio(path)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise _setup_error(f"{path.name} has no audio")
    if int(sr) != SR:
        audio = _resample(audio, int(sr), SR)
    seconds = len(audio) / SR
    if seconds > MAX_USER_S:
        raise _setup_error(
            f"{path.name} is {seconds:.1f}s. Record only the wake word, under "
            f"{MAX_USER_S:.0f} seconds."
        )
    return audio


def _decode_audio(path: Path) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-f",
                "f32le",
                "-",
            ],
            check=False,
            capture_output=True,
        )
        if proc.returncode == 0 and proc.stdout:
            return np.frombuffer(proc.stdout, dtype=np.float32).copy(), SR
    try:
        import soundfile as sf

        audio, rate = sf.read(path, dtype="float32", always_2d=False)
    except Exception as exc:
        raise _setup_error(
            f"could not read {path.name}. Use wav, flac, or ogg, or install ffmpeg for mp3."
        ) from exc
    return np.asarray(audio, dtype=np.float32), int(rate)


def _confusables(config: Any) -> list[str]:
    phrase = config.wakeword.strip()
    low = phrase.lower()
    words = re.findall(r"[a-z']+", low)
    found: list[str] = []
    for word in config.pronunciations:
        if word.lower() not in words:
            found.append(word)
    try:
        import pronouncing
    except ImportError:
        pronouncing = None  # type: ignore[assignment]
    if pronouncing is not None:
        for word in words:
            found.extend(pronouncing.rhymes(word)[:12])
    for word in words:
        if len(word) > 3:
            found.append(word[:-1])
            found.append(word + "a")
    seen: set[str] = set()
    out: list[str] = []
    for text in found:
        key = text.strip().lower()
        letters = re.sub(r"[^a-z]", "", key)
        # One letter, or the same letter repeated, comes back silent from the voices.
        if not key or key == low or key in seen or len(letters) < 3 or len(set(letters)) < 2:
            continue
        seen.add(key)
        out.append(text.strip())
    return out or ["hello there", "good morning"]


def _clip(speech: np.ndarray) -> tuple[np.ndarray, float, float]:
    peak = float(np.max(np.abs(speech))) if len(speech) else 0.0
    if peak < 1e-4:
        raise _setup_error("a voice returned silence")
    speech = (speech / peak * 0.5).astype(np.float32)
    lead = np.zeros(int(LEAD_S * SR), dtype=np.float32)
    tail = np.zeros(int(TAIL_S * SR), dtype=np.float32)
    audio = np.concatenate([lead, speech, tail])
    onset = LEAD_S
    offset = LEAD_S + len(speech) / SR
    return audio, onset, offset


def _row(
    config: Any, split: str, job: _Job, placed: tuple[np.ndarray, float, float]
) -> dict[str, Any]:
    audio, onset, offset = placed
    return {
        "id": f"{split}-{job.category}-{job.index:05d}",
        "split": split,
        "label": int(job.category == "positive"),
        "category": job.category,
        "wake_word": config.wakeword,
        "text": job.text,
        "voice_name": job.voice.name,
        "model": job.model,
        "speaker": job.voice.speaker_id,
        "gender": job.voice.gender,
        "speed": 1.0,
        "onset_s": onset,
        "offset_s": offset,
        "phrase_onset_s": onset,
        "phrase_offset_s": offset,
        "duration_s": len(audio) / SR,
        "audio": audio,
    }


def _counts(config: Any, split: str, knobs: dict[str, Any]) -> tuple[int, int, int]:
    pos = int(knobs.get(f"splits__{split}__n_positive", config.n_positive))
    adv = int(knobs.get(f"splits__{split}__n_adversarial", config.n_confusable))
    speech = int(knobs.get(f"splits__{split}__n_speech", config.n_sentence))
    return pos, adv, speech


def _write_bench_config(config: Any, out: Path, splits: list[str], knobs: dict[str, Any]) -> None:
    import yaml

    body: dict[str, Any] = {
        "wake_word": config.wakeword,
        "language": config.language,
        "pronunciations": dict(config.pronunciations),
        "splits": {},
    }
    for split in splits:
        n_pos, n_adv, n_speech = _counts(config, split, knobs)
        body["splits"][split] = {
            "n_positive": n_pos,
            "n_adversarial": n_adv,
            "n_speech": n_speech,
        }
    (out / "bench_config.yaml").write_text(
        yaml.safe_dump(body, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def _write_parquet(out: Path, split: str, rows: list[dict[str, Any]], shard: int = 0) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        return
    import soundfile as sf

    table_rows = []
    for row in rows:
        audio = row.pop("audio")
        buf = io.BytesIO()
        sf.write(buf, np.clip(audio, -1, 1), SR, format="FLAC")
        stored = dict(row)
        stored["audio"] = {"bytes": buf.getvalue(), "path": f"{row['id']}.flac"}
        table_rows.append(stored)
    fields = []
    for key, value in table_rows[0].items():
        if key == "audio":
            audio_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
            fields.append(pa.field("audio", audio_type))
        elif isinstance(value, bool):
            fields.append(pa.field(key, pa.bool_()))
        elif isinstance(value, int):
            fields.append(pa.field(key, pa.int32()))
        elif isinstance(value, float):
            fields.append(pa.field(key, pa.float32()))
        else:
            fields.append(pa.field(key, pa.string()))
    # The trainer opens this through the bench loader, which expects an Audio column.
    features: dict[str, dict[str, str]] = {}
    for key, value in table_rows[0].items():
        if key == "audio":
            features[key] = {"_type": "Audio"}
        elif isinstance(value, bool):
            features[key] = {"dtype": "bool", "_type": "Value"}
        elif isinstance(value, int):
            features[key] = {"dtype": "int32", "_type": "Value"}
        elif isinstance(value, float):
            features[key] = {"dtype": "float32", "_type": "Value"}
        else:
            features[key] = {"dtype": "string", "_type": "Value"}
    schema = pa.schema(
        fields, metadata={b"huggingface": json.dumps({"info": {"features": features}}).encode()}
    )
    dest = out / "data" / f"{split}-{shard:05d}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(table_rows, schema=schema), dest)


def _speak_qwen(model: str, text: str, speaker: str, instruct: str) -> tuple[np.ndarray, int]:
    if _qwen_in_process():
        engine = _qwen(model)
        wavs, sr = engine.generate_custom_voice(
            text=text,
            language="English",
            speaker=speaker,
            instruct=instruct or None,
        )
        return np.asarray(wavs[0], dtype=np.float32).reshape(-1), int(sr)
    return _speak_qwen_worker(model, text, speaker, instruct)


def _qwen_in_process() -> bool:
    try:
        import qwen_tts  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _speak_qwen_worker(
    model: str, text: str, speaker: str, instruct: str
) -> tuple[np.ndarray, int]:
    """Speak through the side install. Qwen cannot share the training environment."""
    import soundfile as sf

    with tempfile.TemporaryDirectory() as directory:
        wav = Path(directory) / "line.wav"
        reply = _qwen_request(
            {
                "model": model,
                "text": text,
                "speaker": speaker,
                "instruct": instruct,
                "wav": str(wav),
            }
        )
        if not reply.get("ok"):
            raise _setup_error(str(reply.get("error") or "Qwen3-TTS returned no audio"))
        audio, sr = sf.read(wav, dtype="float32", always_2d=False)
    return np.asarray(audio, dtype=np.float32).reshape(-1), int(reply.get("sr") or sr)


def _qwen_request(job: dict[str, str]) -> dict[str, Any]:
    global _qwen_worker
    with _qwen_worker_lock:
        worker = _qwen_worker
        if worker is None or worker.poll() is not None:
            worker = _start_qwen_worker()
            _qwen_worker = worker
        assert worker.stdin is not None and worker.stdout is not None
        worker.stdin.write(json.dumps(job) + "\n")
        worker.stdin.flush()
        line = ""
        while True:
            chunk = worker.stdout.readline()
            if not chunk:
                break
            stripped = chunk.strip()
            if stripped.startswith("{"):
                line = stripped
                break
            if stripped:
                logger.info("qwen: %s", stripped)
    if not line:
        raise _setup_error("Qwen3-TTS stopped before it returned audio.")
    reply = json.loads(line)
    return reply if isinstance(reply, dict) else {"ok": False, "error": line.strip()}


def _start_qwen_worker() -> subprocess.Popen[str]:
    python = _qwen_python()
    script = Path(__file__).with_name("qwen_worker.py")
    logger.info("starting Qwen3-TTS with %s", python)
    return subprocess.Popen(
        [str(python), "-u", str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


def _qwen_python() -> Path:
    override = os.environ.get("SIRENA_QWEN_PYTHON")
    if override:
        return Path(override)
    from .config import cache_dir

    root = cache_dir() / "qwen-venv"
    python = root / "Scripts" / "python.exe"
    if python.is_file():
        return python
    uv = shutil.which("uv")
    if uv is None:
        raise _setup_error(
            "Qwen3-TTS is not installed, and uv is not on PATH to install it."
        )
    logger.info("installing Qwen3-TTS into %s", root)
    made = subprocess.run([uv, "venv", str(root), "--python", "3.12"], check=False)
    if made.returncode != 0:
        raise _setup_error("Could not create the Qwen3-TTS environment.")
    installed = subprocess.run(
        [uv, "pip", "install", "--python", str(python), "qwen-tts"], check=False
    )
    if installed.returncode != 0 or not python.is_file():
        raise _setup_error(
            "Qwen3-TTS did not install. It needs its own environment because it pins "
            "transformers 4.57.3, which cannot sit beside this project's packages."
        )
    return python


def _speak_cosy(text: str, voice: Voice, instruct: str, speed: float) -> tuple[np.ndarray, int]:
    reference = _reference(voice, instruct)
    engine = _cosy()
    prompt = f"You are a helpful assistant.<|endofprompt|>{REFERENCE_TEXT}"
    parts: list[np.ndarray] = []
    for chunk in engine.inference_zero_shot(
        text, prompt, str(reference), stream=False, speed=float(speed)
    ):
        parts.append(np.asarray(chunk["tts_speech"].detach().cpu()).reshape(-1))
    if not parts:
        raise _setup_error(f"CosyVoice returned no audio for {voice.name}")
    rate = int(getattr(engine, "sample_rate", 24000))
    return np.concatenate(parts).astype(np.float32), rate


def _reference(voice: Voice, instruct: str) -> Path:
    from .config import cache_dir

    slug = hashlib.sha1(instruct.encode("utf-8")).hexdigest()[:10]
    directory = cache_dir() / "voices" / voice.speaker_id / slug
    wav = directory / "reference.wav"
    note = directory / "reference.txt"
    expected = f"{REFERENCE_TEXT}\n{instruct}\n"
    if wav.exists() and note.exists() and note.read_text(encoding="utf-8") == expected:
        return wav
    audio, src_sr = _speak_qwen(QWEN_17, REFERENCE_TEXT, voice.speaker_id, instruct)
    audio = _resample(audio, src_sr, SR)
    directory.mkdir(parents=True, exist_ok=True)
    _store_wav(wav, audio, SR)
    note.write_text(expected, encoding="utf-8")
    return wav


def _qwen(model: str) -> Any:
    if model not in _qwen_models:
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise _setup_error(
                "Qwen3-TTS is not installed in this environment. It is installed "
                "beside the trainer, under the sirena-wakeword cache, on the next run."
            ) from exc
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        logger.info("loading %s on %s", QWEN_REPO[model], device)
        _qwen_models[model] = Qwen3TTSModel.from_pretrained(
            QWEN_REPO[model], device_map=device, dtype=dtype
        )
    return _qwen_models[model]


def _cosy() -> Any:
    global _cosy_model
    if _cosy_model is None:
        _prepare_cosy_import()
        try:
            from cosyvoice.cli.cosyvoice import AutoModel
        except ImportError as exc:
            raise _setup_error(
                "CosyVoice 3 is not installed. Clone FunAudioLLM/CosyVoice, install that "
                "package, and run setup again. Weights download from "
                f"{COSY_REPO} unless SIRENA_COSYVOICE_DIR points at a local copy."
            ) from exc
        _patch_cosy_audio()
        _patch_cosy_llm()
        directory = _cosy_weights()
        logger.info("loading CosyVoice 3 from %s", directory)
        _cosy_model = AutoModel(model_dir=directory)
    return _cosy_model


def _patch_cosy_audio() -> None:
    """Read reference clips with soundfile. This torchaudio routes load() through TorchCodec."""
    import soundfile as sf
    import torch
    import torchaudio
    from cosyvoice.cli import frontend
    from cosyvoice.utils import file_utils

    def load_wav(wav: str, target_sr: int, min_sr: int = 16000) -> torch.Tensor:
        audio, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
        speech = torch.from_numpy(np.asarray(audio, dtype=np.float32).T)
        speech = speech.mean(dim=0, keepdim=True)
        if int(sample_rate) != int(target_sr):
            if int(sample_rate) < int(min_sr):
                raise _setup_error(
                    f"reference audio is {sample_rate} Hz; CosyVoice needs at least {min_sr} Hz"
                )
            speech = torchaudio.transforms.Resample(
                orig_freq=int(sample_rate), new_freq=int(target_sr)
            )(speech)
        return speech

    file_utils.load_wav = load_wav
    frontend.load_wav = load_wav


def _patch_cosy_llm() -> None:
    """Load the blank Qwen in float32. Its file says bfloat16, and the speech features are float."""
    from cosyvoice.llm import llm

    raw = llm.Qwen2ForCausalLM.from_pretrained.__func__

    def from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> Any:
        return raw(cls, *args, **kwargs).float()

    llm.Qwen2ForCausalLM.from_pretrained = classmethod(from_pretrained)


def _prepare_cosy_import() -> None:
    """The CosyVoice checkout is a source tree, including the Matcha-TTS submodule."""
    import sys

    from .config import cache_dir

    root = cache_dir() / "CosyVoice"
    for path in (root, root / "third_party" / "Matcha-TTS"):
        if path.is_dir():
            text = str(path)
            if text not in sys.path:
                sys.path.insert(0, text)


def _cosy_weights() -> str:
    """Local weights when they are already on disk, otherwise the Hugging Face snapshot."""
    chosen = os.environ.get("SIRENA_COSYVOICE_DIR")
    if chosen:
        return chosen
    from .config import cache_dir

    local = cache_dir() / "Fun-CosyVoice3-0.5B"
    if (local / "cosyvoice3.yaml").is_file():
        return str(local)
    from huggingface_hub import snapshot_download

    local.mkdir(parents=True, exist_ok=True)
    return snapshot_download(COSY_REPO, local_dir=str(local))


def _cache_path(model: str, speaker: str, text: str, instruct: str, speed: float) -> Path:
    from .config import cache_dir

    blob = f"{model}\n{speaker}\n{text}\n{instruct}\n{speed:.3f}\n{REFERENCE_TEXT}"
    key = hashlib.sha1(blob.encode()).hexdigest()
    return cache_dir() / "tts" / model / key[:2] / f"{key}.flac"


def _store(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1, 1), SR, format="FLAC")


def _store_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1, 1), sr, format="WAV")


def _apply_speed(audio: np.ndarray, speed: float) -> np.ndarray:
    if abs(speed - 1.0) < 1e-3:
        return audio
    count = max(1, int(round(len(audio) / speed)))
    positions = np.arange(count) * speed
    positions = np.clip(positions, 0, max(len(audio) - 1, 0))
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr:
        return audio
    import soxr

    return np.asarray(soxr.resample(audio, src_sr, dst_sr), dtype=np.float32)


def _setup_error(message: str) -> Exception:
    from .pipeline import SetupError

    return SetupError(message)
