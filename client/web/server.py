"""Page for training one wake word on this machine.

    uv run python client/web/server.py

Speaking and training need the train extra (``uv sync --extra train``) and the
voice models. The page itself starts without them. Open http://127.0.0.1:8765/
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from xml.sax.saxutils import escape

# One BLAS thread. The training loader was aborting when many threads allocated at once.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "client" / "python" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

STATIC = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
PORT = int(os.environ.get("SIRENA_STUDIO_PORT", "8765"))
MAX_BODY = 48 * 1024 * 1024
MAX_CLIPS = 30
MAX_CLIP_BYTES = 8 * 1024 * 1024
MAX_SAMPLES = 2000
STEPS = 5000
FORMATS = {
    "standard": "Standard ONNX",
    "micro-onnx": "Micro ONNX",
    "micro-tflite": "Micro TFLite",
}
FILE_LABELS = {
    **FORMATS,
    "standard-json": "Standard ONNX details",
    "micro-onnx-json": "Micro ONNX details",
    "micro-tflite-json": "Micro TFLite details",
}

logger = logging.getLogger("sirena.studio")
_jobs: dict[str, Job] = {}
_jobs_lock = threading.Lock()
_train_lock = threading.Lock()
_speech_cache: dict[tuple[str, str], bytes] = {}
_speech_lock = threading.Lock()


@dataclass
class Job:
    id: str
    wakeword: str
    accents: list[str]
    n_samples: int
    pronunciations: dict[str, str]
    uploads: list[Path]
    directory: Path
    phase: str = "queued"
    samples_percent: int = 0
    train_percent: int = 0
    message: str = "Waiting to start"
    error: str = ""
    model_path: str = ""
    formats: list[str] = field(default_factory=lambda: ["standard"])
    files: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    resume = os.environ.get("SIRENA_RESUME_JOB", "").strip()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    logger.info("Sirena wake word studio: http://%s:%s/", HOST, PORT)
    _restore_visible()
    if resume:
        threading.Thread(target=_resume, args=(resume,), name="resume", daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("stopped")


def _resume(job_id: str) -> None:
    """Train a studio job whose clips are already on disk."""
    from sirena.wakeword_train.config import cache_dir, load_config

    directory = cache_dir() / "studio" / job_id
    config = load_config(directory / "config.yaml")
    job = Job(
        id=job_id,
        wakeword=config.wakeword,
        accents=[],
        n_samples=config.n_positive,
        pronunciations=dict(config.pronunciations),
        uploads=[],
        directory=directory,
        phase="training",
        samples_percent=100,
        message="Using the clips already generated",
    )
    with _jobs_lock:
        _jobs[job_id] = job
    _remember_job(job_id)
    _run(job)


def _restore_visible() -> None:
    """Put a finished run back on the page after the studio process starts again."""
    pointer = STATIC / "current-job.json"
    try:
        job_id = str(json.loads(pointer.read_text(encoding="utf-8")).get("id", ""))
    except (OSError, json.JSONDecodeError, AttributeError):
        return
    if not job_id or job_id in _jobs:
        return
    job = _job_from_disk(job_id)
    if job is None:
        return
    with _jobs_lock:
        _jobs[job_id] = job


def _job_from_disk(job_id: str) -> Job | None:
    """A studio run whose config and standard model are already on disk."""
    from sirena.wakeword_train.config import cache_dir, load_config, slug

    directory = cache_dir() / "studio" / job_id
    config_path = directory / "config.yaml"
    if not config_path.is_file():
        return None
    config = load_config(config_path)
    export_dir = Path(config.output_dir) if config.output_dir else directory
    names = {
        "standard": f"{slug(config.wakeword)}.onnx",
        "micro-onnx": f"{slug(config.wakeword)}_micro.onnx",
        "micro-tflite": f"{slug(config.wakeword)}_micro.tflite",
    }
    files = {}
    for key, name in names.items():
        model = export_dir / name
        if not model.is_file():
            continue
        files[key] = str(model)
        card = export_dir / f"{name}.json"
        if card.is_file():
            files[f"{key}-json"] = str(card)
    saved = cache_dir() / "runs" / job_id / "standard.pt"
    if not files and not saved.is_file():
        return None
    formats = [key for key in FORMATS if key in files] or ["standard"]
    ready = bool(files)
    return Job(
        id=job_id,
        wakeword=config.wakeword,
        accents=[],
        n_samples=config.n_positive,
        pronunciations=dict(config.pronunciations),
        uploads=[],
        directory=directory,
        phase="done" if ready else "training",
        samples_percent=100,
        train_percent=100 if ready else 0,
        message=(
            f"The model is ready. Saved in {export_dir}."
            if ready
            else "Using the clips already generated"
        ),
        model_path=files.get("standard", ""),
        formats=formats,
        files=files,
    )


def _remember_job(job_id: str) -> None:
    """The page reads this after a refresh so a run started earlier stays on screen."""
    (STATIC / "current-job.json").write_text(json.dumps({"id": job_id}), encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s", fmt % args)

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            self._send_file(STATIC / "index.html")
            return
        if path == "/api/pronounce":
            self._send_pronunciation()
            return
        if path == "/api/speak":
            self._send_speech()
            return
        if path.startswith("/static/"):
            self._send_file(STATIC / path.removeprefix("/static/"))
            return
        if path.startswith("/api/jobs/") and "/model" in path:
            rest = path.removeprefix("/api/jobs/")
            job_id, _, key = rest.partition("/model")
            self._send_model(job_id.strip("/"), key.strip("/"))
            return
        if path.startswith("/api/jobs/"):
            self._send_status(path.removeprefix("/api/jobs/").strip("/"))
            return
        self._send_json(404, {"error": "That page does not exist."})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path.startswith("/api/jobs/") and path.endswith("/micro"):
            job_id = path.removeprefix("/api/jobs/").removesuffix("/micro").strip("/")
            self._begin_micro(job_id)
            return
        if path != "/api/jobs":
            self._send_json(404, {"error": "That page does not exist."})
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > MAX_BODY:
            self._send_json(413, {"error": "That upload is too large."})
            return
        try:
            fields, files = _parse_multipart(
                self.headers.get("Content-Type", ""), self.rfile.read(length)
            )
            job = _create_job(fields, files)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except Exception as exc:
            logger.exception("could not start a job")
            self._send_json(500, {"error": str(exc)})
            return
        threading.Thread(target=_run, args=(job,), daemon=True).start()
        self._send_json(202, _public(job))

    def _begin_micro(self, job_id: str) -> None:
        """Distill the Micro TFLite file from the standard model this run already trained."""
        if not re.fullmatch(r"[A-Za-z0-9-]{4,80}", job_id):
            self._send_json(404, {"error": "That training run does not exist."})
            return
        if _train_lock.locked():
            self._send_json(409, {"error": "Another training run is still going."})
            return
        with _jobs_lock:
            job = _jobs.get(job_id)
        if job is None:
            job = _job_from_disk(job_id)
            if job is None:
                self._send_json(404, {"error": "That training run does not exist."})
                return
            with _jobs_lock:
                _jobs[job_id] = job
        from sirena.wakeword_train.config import cache_dir

        if not (cache_dir() / "runs" / job.id / "standard.pt").is_file():
            self._send_json(
                400,
                {"error": "The standard model has to finish before the small file can be built."},
            )
            return
        tflite = job.files.get("micro-tflite", "")
        if tflite and Path(tflite).is_file():
            self._send_json(200, _public(job))
            return
        with job.lock:
            if "micro-tflite" not in job.formats:
                job.formats.append("micro-tflite")
            job.phase = "training"
            job.samples_percent = 100
            job.train_percent = 0
            job.error = ""
            job.message = "Loading the small model"
        _remember_job(job.id)
        threading.Thread(target=_run, args=(job,), daemon=True).start()
        self._send_json(202, _public(job))

    def _send_pronunciation(self) -> None:
        query = parse_qs(urlparse(self.path).query)
        phrase = (query.get("wakeword") or [""])[0]
        accents = query.get("accent") or []
        from sirena.wakeword_train.pipeline import joined_pronunciation, pronunciations_for_accents

        lines = pronunciations_for_accents(phrase, accents)
        phrase_text, phones = joined_pronunciation(phrase)
        if lines:
            phrase_text, phones = lines[0]["phrase"], lines[0]["phones"]
        self._send_json(200, {"phrase": phrase_text, "phones": phones, "lines": lines})

    def _send_speech(self) -> None:
        query = parse_qs(urlparse(self.path).query)
        word = " ".join((query.get("word") or [""])[0].split()).lower()
        phones = " ".join((query.get("phones") or [""])[0].split()).upper()
        accent = " ".join((query.get("accent") or [""])[0].split())
        if not re.fullmatch(r"[a-z']+(?: [a-z']+)*", word) or len(word) > 80:
            self._send_json(400, {"error": "That phrase cannot be played."})
            return
        if not re.fullmatch(r"[A-Z]+[012]?(?: [A-Z]+[012]?)*", phones) or len(phones) > 240:
            self._send_json(400, {"error": "That pronunciation cannot be played."})
            return
        if len(accent) > 40:
            self._send_json(400, {"error": "That accent cannot be played."})
            return
        try:
            audio = _speak(word, phones, accent)
        except Exception as exc:
            logger.exception("could not speak %s", word)
            self._send_json(500, {"error": str(exc)})
            return
        self._send_bytes(200, audio, "audio/wav")

    def _send_status(self, job_id: str) -> None:
        job = _jobs.get(job_id)
        if job is None:
            self._send_json(404, {"error": "That training run does not exist."})
            return
        self._send_json(200, _public(job))

    def _send_model(self, job_id: str, key: str = "") -> None:
        job = _jobs.get(job_id)
        if job is None:
            self._send_json(404, {"error": "That training run does not exist."})
            return
        path = Path(job.files.get(key) or (job.model_path if not key else ""))
        if not path.is_file():
            self._send_json(404, {"error": "The model is not ready."})
            return
        data = path.read_bytes()
        name = _download_name(job.wakeword, key or "standard")
        kind = "application/json" if path.suffix.lower() == ".json" else "application/octet-stream"
        self._send_bytes(
            200,
            data,
            kind,
            extra={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    def _send_file(self, path: Path) -> None:
        try:
            path = path.resolve()
            path.relative_to(STATIC.resolve())
        except ValueError:
            self._send_json(404, {"error": "That page does not exist."})
            return
        if not path.is_file():
            self._send_json(404, {"error": "That page does not exist."})
            return
        kind = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".png": "image/png",
        }.get(path.suffix.lower(), "application/octet-stream")
        self._send_bytes(200, path.read_bytes(), kind)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _send_bytes(
        self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


def _create_job(fields: dict[str, list[str]], files: list[tuple[str, bytes]]) -> Job:
    phrase = _one(fields, "wakeword").strip()
    if not phrase or len(phrase) > 80 or not re.search(r"[A-Za-z0-9]", phrase):
        raise ValueError("Enter a wake word of up to 80 characters.")
    accents = [item.strip() for item in fields.get("accent", []) if item.strip()]
    if not accents:
        raise ValueError("Pick at least one accent.")
    if len(accents) > 8 or any(len(item) > 40 for item in accents):
        raise ValueError("Use at most eight accents, each under 40 characters.")
    try:
        n_samples = int(_one(fields, "samples") or "0")
    except ValueError as exc:
        raise ValueError("The clip count has to be a whole number.") from exc
    if n_samples < 0 or n_samples > MAX_SAMPLES:
        raise ValueError(f"Choose between 0 and {MAX_SAMPLES} wake-word clips.")
    saved = [(name, data) for name, data in files if name and data]
    if n_samples == 0 and not saved:
        raise ValueError("Choose some generated clips, or add your own recordings.")
    if len(saved) > MAX_CLIPS:
        raise ValueError(f"Add at most {MAX_CLIPS} recordings.")
    for name, data in saved:
        if len(data) > MAX_CLIP_BYTES:
            raise ValueError(f"{name} is larger than 8 MB.")
    formats = [item.strip() for item in fields.get("format", []) if item.strip()]
    if not formats:
        formats = ["standard"]
    if any(item not in FORMATS for item in formats):
        raise ValueError("Choose a model file this trainer can build.")
    from sirena.wakeword_train.config import WakeWordConfig
    from sirena.wakeword_train.pipeline import phrase_problems, phrase_pronunciations

    pronunciations = phrase_pronunciations(phrase)
    preview = WakeWordConfig(wakeword=phrase, pronunciations=pronunciations)
    problems = phrase_problems(preview)
    if problems:
        raise ValueError(" ".join(problems))

    import secrets

    from sirena.wakeword_train.config import cache_dir

    job_id = "studio-" + secrets.token_hex(4)
    directory = cache_dir() / "studio" / job_id
    upload_dir = directory / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    uploads: list[Path] = []
    for index, (name, data) in enumerate(saved):
        target = upload_dir / f"{index:02d}-{_safe_name(name)}"
        target.write_bytes(data)
        uploads.append(target)
    job = Job(
        id=job_id,
        wakeword=phrase,
        accents=accents,
        n_samples=n_samples,
        pronunciations=pronunciations,
        uploads=uploads,
        directory=directory,
        formats=formats,
        message="Waiting until the current training finishes",
    )
    with _jobs_lock:
        _jobs[job_id] = job
    _remember_job(job_id)
    return job


def _run(job: Job) -> None:
    if _train_lock.locked():
        _update(job, message="Waiting until the current training finishes")
    with _train_lock:
        try:
            if os.environ.get("SIRENA_STUDIO_DRY") == "1":
                _dry_run(job)
            else:
                _train(job)
        except Exception as exc:
            logger.exception("job %s failed", job.id)
            _update(job, phase="error", error=str(exc), message=str(exc))


def _dry_run(job: Job) -> None:
    """Walk both progress bars without speaking or training. For the page check only."""
    for done in range(0, 5):
        _update(
            job,
            phase="samples",
            samples_percent=done * 25,
            message=f"Speaking clip {done} of 4",
        )
        time.sleep(0.25)
    for done in range(0, 5):
        _update(
            job,
            phase="training",
            samples_percent=100,
            train_percent=done * 25,
            message=f"Training step {done * 25} of 100",
        )
        time.sleep(0.25)
    model = job.directory / f"{job.id}.onnx"
    model.write_bytes(b"sirena-wakeword-dry-run")
    _update(
        job,
        phase="done",
        samples_percent=100,
        train_percent=100,
        message="The model is ready",
        model_path=str(model),
    )


def _train(job: Job) -> None:
    from sirena.wakeword_train.config import WakeWordConfig
    from sirena.wakeword_train.pipeline import _done, _wanted, run_train
    from sirena.wakeword_train.samples import append_user_clips, write_splits

    n_samples = job.n_samples
    base = n_samples if n_samples > 0 else max(len(job.uploads), 20)
    n_similar = base
    n_sentences = max(1, round(base * 0.3))
    export_dir = _export_dir(job)
    config = WakeWordConfig(
        wakeword=job.wakeword,
        model_name=job.id,
        pronunciations=job.pronunciations,
        output_dir=export_dir,
        data_dir=job.directory / "datasets",
        n_positive=max(n_samples, 1),
        n_confusable=n_similar,
        n_sentence=n_sentences,
        steps=STEPS,
    )
    config.save(job.directory / "config.yaml")
    dest = config.dataset_dir / next(iter(_wanted(config)))
    if _done(dest, "train"):
        _update(
            job,
            phase="training",
            samples_percent=100,
            train_percent=0,
            message="Using the clips already generated",
        )
    else:

        def on_clips(done: int, total: int) -> None:
            percent = 0 if total == 0 else round(100 * done / total)
            message = "Loading the voices" if total == 0 else f"Speaking clip {done} of {total}"
            _update(job, phase="samples", samples_percent=percent, message=message)

        _update(job, phase="samples", samples_percent=0, message="Loading the voices")
        write_splits(
            config,
            dest,
            ["train"],
            knobs={
                "splits__train__n_positive": n_samples,
                "splits__train__n_adversarial": n_similar,
                "splits__train__n_speech": n_sentences,
            },
            on_progress=on_clips,
            accents=job.accents,
        )
        if job.uploads:
            _update(job, phase="samples", samples_percent=100, message="Adding your recordings")
            append_user_clips(dest, config, job.uploads)

    def on_step(step: int, total: int, loss: float) -> None:
        del loss
        if step < seen["step"]:
            seen["which"] = "the small model, "
        seen["step"] = step
        message = f"Training {seen['which']}step {step} of {total}"
        if step == total:
            message += ". Setting the threshold next."
        _update(
            job,
            phase="training",
            samples_percent=100,
            train_percent=round(100 * step / total),
            message=message,
        )

    want_small = any(item in job.formats for item in ("micro-onnx", "micro-tflite"))
    saved_standard = (config.runs_dir / "standard.pt").is_file()
    if want_small and saved_standard:
        which = "the small model, "
    elif want_small:
        which = "the standard model, "
    else:
        which = ""
    seen = {"step": 0, "which": which}
    _update(
        job,
        phase="training",
        samples_percent=100,
        train_percent=0,
        message="Loading the pretrained encoder",
    )
    tflite = True if "micro-tflite" in job.formats else False if want_small else None
    run_train(
        config,
        type="micro" if want_small else "standard",
        on_step=on_step,
        tflite=tflite,
    )
    files = _published_files(job, export_dir)
    _update(
        job,
        phase="done",
        samples_percent=100,
        train_percent=100,
        message=f"The model is ready. Saved in {export_dir}.",
        model_path=next(iter(files.values()), ""),
        files=files,
    )


def _update(job: Job, **changes: Any) -> None:
    with job.lock:
        for key, value in changes.items():
            setattr(job, key, value)


def _public(job: Job) -> dict[str, Any]:
    with job.lock:
        return {
            "id": job.id,
            "wakeword": job.wakeword,
            "phase": job.phase,
            "samples_percent": job.samples_percent,
            "train_percent": job.train_percent,
            "message": job.message,
            "error": job.error,
            "ready": job.phase == "done" and bool(job.files or job.model_path),
            "files": [
                {
                    "id": key,
                    "label": FILE_LABELS.get(key, key),
                    "href": f"/api/jobs/{job.id}/model/{key}",
                }
                for key in job.files
            ],
        }


def _one(fields: dict[str, list[str]], name: str) -> str:
    values = fields.get(name) or [""]
    return values[0]


def _safe_name(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip(".-")
    return (cleaned or "clip")[:80]


def _export_dir(job: Job) -> Path:
    """One folder per wake word, and one folder per training run inside it."""
    from sirena.wakeword_train.config import cache_dir, slug

    return cache_dir() / "models" / slug(job.wakeword) / job.id


def _published_files(job: Job, folder: Path) -> dict[str, str]:
    """Rename the trainer's files to the phrase, and keep only the ones this run asked for."""
    from sirena.wakeword_train.config import slug

    stem = slug(job.wakeword)
    written = {
        "standard": f"{job.id}.onnx",
        "micro-onnx": f"{job.id}_micro.onnx",
        "micro-tflite": f"{job.id}_micro.tflite",
    }
    friendly = {
        "standard": f"{stem}.onnx",
        "micro-onnx": f"{stem}_micro.onnx",
        "micro-tflite": f"{stem}_micro.tflite",
    }
    ready: dict[str, Path] = {}
    for key, src_name in written.items():
        src = folder / src_name
        dest = folder / friendly[key]
        if src.is_file() and src != dest:
            dest.unlink(missing_ok=True)
            src.replace(dest)
        if dest.is_file():
            ready[key] = dest
    missing = [FORMATS[key] for key in job.formats if key not in ready]
    if missing:
        raise RuntimeError(f"The requested file was not produced: {', '.join(missing)}.")
    for key, path in ready.items():
        if key not in job.formats:
            path.unlink(missing_ok=True)
    kept = {key: ready[key] for key in job.formats}
    cards = _write_cards(job, folder, kept)
    return {key: str(path) for key, path in (*kept.items(), *cards.items())}


def _write_cards(job: Job, folder: Path, models: dict[str, Path]) -> dict[str, Path]:
    """One details file per published model. Any other JSON in the folder is removed."""
    from sirena.wakeword_train.config import WakeWordConfig, load_config
    from sirena.wakeword_train.model_card import write_model_card

    config_path = job.directory / "config.yaml"
    if config_path.is_file():
        config = load_config(config_path)
    else:
        count = job.n_samples if job.n_samples > 0 else 1
        config = WakeWordConfig(
            wakeword=job.wakeword,
            pronunciations=job.pronunciations,
            n_positive=count,
            n_confusable=count,
            n_sentence=max(1, round(count * 0.3)),
            steps=STEPS,
            micro_steps=STEPS,
        )
    cards: dict[str, Path] = {}
    for key, path in models.items():
        cards[f"{key}-json"] = write_model_card(path, config, job.accents)
    keep = {path.resolve() for path in cards.values()}
    for extra in folder.glob("*.json"):
        if extra.resolve() not in keep:
            extra.unlink(missing_ok=True)
    return cards


def _download_name(phrase: str, key: str) -> str:
    details = key.endswith("-json")
    model_key = key.removesuffix("-json")
    stem = re.sub(r"[^\w]+", "_", phrase.lower(), flags=re.UNICODE).strip("_") or "wakeword"
    suffix = {"micro-onnx": "_micro.onnx", "micro-tflite": "_micro.tflite"}.get(model_key, ".onnx")
    name = f"{stem}{suffix}"
    return f"{name}.json" if details else name


_SPEAK_LANG = {"us": "en-US", "uk": "en-GB", "indian": "en-IN"}


def _speak(word: str, phones: str, accent: str = "") -> bytes:
    """Say the wake phrase in the selected accent. The phoneme string is not what gets spoken."""
    from sirena.wakeword_train.pipeline import accent_key

    lang = _SPEAK_LANG.get(accent_key(accent), "en-US")
    key = (word, lang)
    with _speech_lock:
        cached = _speech_cache.get(key)
    if cached is not None:
        return cached
    del phones
    spoken = escape(word)
    ssml = (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{lang}">'
        f"{spoken}</speak>"
    )
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        markup = folder / "line.xml"
        audio = folder / "line.wav"
        markup.write_text(ssml, encoding="utf-8")
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$match = $synth.GetInstalledVoices() | "
            f"Where-Object {{ $_.VoiceInfo.Culture.Name -eq '{lang}' }} | "
            "Select-Object -First 1; "
            "if ($match) { $synth.SelectVoice($match.VoiceInfo.Name) }; "
            "$synth.Rate = -1; "
            f"$synth.SetOutputToWaveFile('{audio}'); "
            f"$synth.SpeakSsml((Get-Content -Raw -Encoding UTF8 '{markup}')); "
            "$synth.Dispose()"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not audio.is_file():
            detail = (result.stderr or result.stdout or "the voice returned nothing").strip()
            raise RuntimeError(detail)
        data = audio.read_bytes()
    with _speech_lock:
        _speech_cache[key] = data
    return data


def _parse_multipart(
    content_type: str, body: bytes
) -> tuple[dict[str, list[str]], list[tuple[str, bytes]]]:
    if "boundary=" not in content_type.lower():
        raise ValueError("Send the form as multipart data.")
    boundary = content_type.split("boundary=", 1)[1].split(";", 1)[0].strip().strip('"')
    marker = b"--" + boundary.encode("utf-8", "replace")
    fields: dict[str, list[str]] = {}
    files: list[tuple[str, bytes]] = []
    for part in body.split(marker):
        if part in (b"", b"--", b"--\r\n") or part.strip(b"\r\n") in (b"", b"--"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if part.endswith(b"--"):
            part = part[:-2].rstrip(b"\r\n")
        head, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        disposition = ""
        for line in head.decode("utf-8", "replace").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disposition = line
        name = _disposition(disposition, "name")
        filename = _disposition(disposition, "filename")
        if not name:
            continue
        if filename:
            files.append((filename, data))
        else:
            fields.setdefault(name, []).append(data.decode("utf-8", "replace"))
    return fields, files


def _disposition(header: str, key: str) -> str:
    match = re.search(rf'{key}="([^"]*)"', header, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    match = re.search(rf"{key}=([^;]+)", header, flags=re.IGNORECASE)
    return match.group(1).strip().strip('"') if match else ""


if __name__ == "__main__":
    main()
