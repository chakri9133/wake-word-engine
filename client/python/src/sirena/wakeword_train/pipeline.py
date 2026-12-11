"""The pipeline behind the CLI: `run_setup` (local clips only, no cloud TTS),
`run_train` (fine-tune the pretrained encoders, calibrate, export) and `run_eval`."""

from __future__ import annotations

import logging
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import ModelType, WakeWordConfig, is_english

logger = logging.getLogger(__name__)
# share of training clips with overlapping talkers (party scenes); calibration keeps the plain mix
STANDARD_P_PARTY = 0.3
MICRO_P_PARTY = 0.6


class SetupError(RuntimeError):
    """The environment cannot run the pipeline; the message says what to fix."""


def check_environment(config: WakeWordConfig, require_gpu: bool = False) -> list[str]:
    """Problems that would stop setup or training; empty when everything is in place."""
    problems = []
    if sys.version_info < (3, 12):
        problems.append("Python 3.12+ is required to prepare a local dataset")
    else:
        try:
            import livekit_wakeword_bench  # noqa: F401
        except ImportError:
            problems.append("dataset tools are missing: `uv sync --extra train`")
    if config.concurrency is None and config.plan not in ("build", "ship", "scale"):
        problems.append(
            f"unknown plan {config.plan!r}: use build / ship / scale, or set concurrency"
        )
    try:
        import torch

        if require_gpu and not (torch.cuda.is_available() or torch.backends.mps.is_available()):
            problems.append("no CUDA GPU or Apple silicon GPU found (training on CPU is very slow)")
    except ImportError:
        problems.append("torch is missing: `uv sync --extra train`")
    free = shutil.disk_usage(Path.home()).free / 2**30
    if free < 10:
        problems.append(f"only {free:.0f} GB free in your home directory (about 10 GB is needed)")
    return problems + phrase_problems(config)


CMUDICT = "http://www.speech.cs.cmu.edu/cgi-bin/cmudict"


def unknown_words(config: WakeWordConfig) -> list[str]:
    """Words of the phrase with no ARPAbet pronunciation: not in the CMU dictionary, not made of
    words in it, and not in `config.pronunciations`."""
    try:
        from livekit_wakeword_bench.scaffold import guess_pronunciations
    except ImportError:
        return []
    given = {w.lower() for w in config.pronunciations}
    return [w for w in guess_pronunciations(config.wakeword)[1] if w not in given]


def phoneme_steered(config: WakeWordConfig) -> bool:
    """Whether TTS is steered with phonemes: English phrases whose words all have an ARPAbet
    pronunciation (`phrase_problems` asks for missing ones). ARPAbet is English, so phrases in
    other languages use plain-text TTS only."""
    return is_english(config.language) and not unknown_words(config)


def phrase_problems(config: WakeWordConfig) -> list[str]:
    """Pronunciations the phrase is missing, or that are not valid ARPAbet."""
    problems = []
    try:
        from livekit_wakeword_bench.phonemes import validate_arpabet
    except ImportError:
        return []
    for word, arpabet in config.pronunciations.items():
        if err := validate_arpabet(arpabet):
            problems.append(f"pronunciation for {word!r} is not ARPAbet ({err}), e.g. Z AO1 R K")
    missing = unknown_words(config)
    if missing and is_english(config.language):
        flags = " ".join(f'--pronounce "{w}=<ARPAbet>"' for w in missing)
        problems.append(
            f"no pronunciation for {', '.join(map(repr, missing))} (not in the CMU dictionary): "
            f'run setup again with {flags} (e.g. "zork=Z AO1 R K"), or add them under '
            f"`pronunciations:` in {config.name}.yaml; {CMUDICT} spells similar words"
        )
    return problems


_SPELL: dict[str, tuple[str, ...]] = {
    "tion": ("SH", "AH"),
    "sion": ("ZH", "AH"),
    "ough": ("AO",),
    "augh": ("AO",),
    "eigh": ("EY",),
    "igh": ("AY",),
    "chr": ("K", "R"),
    "ch": ("CH",),
    "sh": ("SH",),
    "th": ("TH",),
    "ph": ("F",),
    "wh": ("W",),
    "qu": ("K", "W"),
    "ck": ("K",),
    "ng": ("NG",),
    "nk": ("NG", "K"),
    "ea": ("IY",),
    "ee": ("IY",),
    "ey": ("EY",),
    "oo": ("UW",),
    "oa": ("OW",),
    "ai": ("EY",),
    "ay": ("EY",),
    "oi": ("OY",),
    "oy": ("OY",),
    "au": ("AO",),
    "aw": ("AO",),
    "ou": ("AW",),
    "ow": ("AW",),
    "ar": ("AA", "R"),
    "er": ("ER",),
    "ir": ("ER",),
    "ur": ("ER",),
    "or": ("AO", "R"),
    "a": ("AE",),
    "e": ("EH",),
    "i": ("IH",),
    "o": ("AA",),
    "u": ("AH",),
    "b": ("B",),
    "d": ("D",),
    "f": ("F",),
    "h": ("HH",),
    "j": ("JH",),
    "k": ("K",),
    "l": ("L",),
    "m": ("M",),
    "n": ("N",),
    "p": ("P",),
    "r": ("R",),
    "s": ("S",),
    "t": ("T",),
    "v": ("V",),
    "w": ("W",),
    "x": ("K", "S"),
    "z": ("Z",),
}
_VOWEL_PHONE = frozenset(
    {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
)
_TENSE = {"AE": "EY", "EH": "IY", "IH": "AY", "AA": "OW", "AH": "UW"}


def phrase_pronunciations(wakeword: str) -> dict[str, str]:
    """ARPAbet for each word. A known word uses the dictionary; any other word is sounded out."""
    found: dict[str, str] = {}
    for word in re.findall(r"[A-Za-z']+", wakeword):
        key = word.lower()
        if key in found:
            continue
        phones = _dictionary_phones(key) or _spell_phones(key)
        if phones:
            found[key] = phones
    return found


def joined_pronunciation(wakeword: str) -> tuple[str, str]:
    """The phrase as one pronunciation line, in the order the words were typed."""
    phones = phrase_pronunciations(wakeword)
    words: list[str] = []
    parts: list[str] = []
    for word in re.findall(r"[A-Za-z']+", wakeword):
        key = word.lower()
        if key not in phones:
            continue
        words.append(key)
        parts.append(phones[key])
    return " ".join(words), " ".join(parts)


_ACCENT_KEY = {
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
# Southern British BATH: these words use AA where American English uses AE.
_BATH = frozenset(
    {
        "after",
        "answer",
        "ask",
        "aunt",
        "bath",
        "branch",
        "can't",
        "cast",
        "castle",
        "chance",
        "class",
        "command",
        "dance",
        "demand",
        "example",
        "fast",
        "glass",
        "grant",
        "grass",
        "half",
        "last",
        "laugh",
        "pass",
        "past",
        "path",
        "plant",
        "rather",
        "staff",
    }
)


def accent_key(label: str) -> str:
    """The accent family for a label the page can send: US, UK, Indian, or the label itself."""
    text = " ".join(label.lower().split())
    return _ACCENT_KEY.get(text, text)


def accent_pronunciation(wakeword: str, accent: str) -> str:
    """The phrase's phones said in this accent. US keeps the dictionary line."""
    phrase, _base = joined_pronunciation(wakeword)
    per_word = phrase_pronunciations(wakeword)
    key = accent_key(accent)
    parts: list[list[str]] = []
    for word in phrase.split():
        phones = per_word[word].split()
        if key == "uk" and word in _BATH:
            phones = [_map_phone(phone, {"AE": "AA"}) for phone in phones]
        elif key == "indian":
            phones = [_map_phone(phone, {"AE": "EH", "TH": "T", "DH": "D"}) for phone in phones]
        parts.append(phones)
    flat = [phone for phones in parts for phone in phones]
    if key == "uk":
        flat = _non_rhotic(flat)
    return " ".join(flat)


def pronunciations_for_accents(wakeword: str, accents: list[str]) -> list[dict[str, str]]:
    """One pronunciation line per selected accent, in the order they were picked."""
    phrase, base = joined_pronunciation(wakeword)
    if not phrase:
        return []
    chosen = [item.strip() for item in accents if item.strip()] or [""]
    return [
        {
            "accent": item,
            "phrase": phrase,
            "phones": accent_pronunciation(wakeword, item) if item else base,
        }
        for item in chosen
    ]


def _split_stress(phone: str) -> tuple[str, str]:
    if phone and phone[-1] in "012":
        return phone[:-1], phone[-1]
    return phone, ""


def _map_phone(phone: str, table: dict[str, str]) -> str:
    base, stress = _split_stress(phone)
    return table.get(base, base) + stress


def _is_vowel(phone: str) -> bool:
    return _split_stress(phone)[0] in _VOWEL_PHONE


def _non_rhotic(phones: list[str]) -> list[str]:
    """Drop an R that does not start the next syllable, and the r-color on a final ER."""
    spoken: list[str] = []
    for index, phone in enumerate(phones):
        base, stress = _split_stress(phone)
        nxt = phones[index + 1] if index + 1 < len(phones) else ""
        if base == "R" and spoken and _is_vowel(spoken[-1]) and not _is_vowel(nxt):
            continue
        if base == "ER" and not _is_vowel(nxt):
            spoken.append("AH" + stress)
            continue
        spoken.append(phone)
    return spoken


def _dictionary_phones(word: str) -> str:
    try:
        import pronouncing
    except ImportError:
        return ""
    guesses = pronouncing.phones_for_word(word)
    return guesses[0] if guesses else ""


def _spell_phones(word: str) -> str:
    """Sound any spelling out from its letters. The same rules apply to every phrase."""
    text = re.sub(r"[^a-z]", "", word.lower())
    if not text:
        return ""
    body = text[:-1]
    magic = (
        text.endswith("e")
        and body
        and body[-1] not in "aeiou"
        and sum(ch in "aeiouy" for ch in body) == 1
    )
    if magic:
        text = body
    phones: list[str] = []
    index = 0
    while index < len(text):
        if text[index] == "y":
            follower = text[index + 1] if index + 1 < len(text) else ""
            phones.append("Y" if index == 0 and follower in "aeiou" else "IY")
            index += 1
            continue
        if text[index] == "c":
            follower = text[index + 1] if index + 1 < len(text) else ""
            phones.append("S" if follower in "eiy" else "K")
            index += 1
            continue
        if text[index] == "g":
            follower = text[index + 1] if index + 1 < len(text) else ""
            phones.append("JH" if follower in "eiy" else "G")
            index += 1
            continue
        for length in (4, 3, 2, 1):
            chunk = text[index : index + length]
            if chunk in _SPELL:
                phones.extend(_SPELL[chunk])
                index += length
                break
        else:
            index += 1
    if magic:
        for place in range(len(phones) - 1, -1, -1):
            if phones[place] in _TENSE:
                phones[place] = _TENSE[phones[place]]
                break
    collapsed: list[str] = []
    for phone in phones:
        if collapsed and phone == collapsed[-1] and phone not in _VOWEL_PHONE:
            continue
        collapsed.append(phone)
    vowels = [place for place, phone in enumerate(collapsed) if phone in _VOWEL_PHONE]
    if not vowels:
        collapsed.append("AH")
        vowels = [len(collapsed) - 1]
    primary = vowels[1] if len(vowels) >= 3 else vowels[0]
    spoken = [
        phone + ("1" if place == primary else "0") if phone in _VOWEL_PHONE else phone
        for place, phone in enumerate(collapsed)
    ]
    if spoken and spoken[-1] == "AE0":
        spoken[-1] = "AH0"
    return " ".join(spoken)


_IPA = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ɝ",
    "EY": "eɪ",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "i",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "u",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}
_IPA_VOWEL = frozenset("ɑæʌɔaɛeɪiʊuəɝɚ")


def arpabet_to_ipa(phones: str) -> str:
    """The pronunciation line as IPA, so a speaker can say those exact sounds."""
    spoken: list[str] = []
    for token in phones.split():
        match = re.fullmatch(r"([A-Z]+)([012])?", token)
        if match is None or match.group(1) not in _IPA:
            continue
        base, stress = match.group(1), match.group(2) or "0"
        if base == "AH" and stress == "0":
            glyph = "ə"
        elif base == "ER" and stress == "0":
            glyph = "ɚ"
        else:
            glyph = _IPA[base]
        if stress in ("1", "2") and spoken and spoken[-1][:1] not in _IPA_VOWEL | {"ˈ", "ˌ"}:
            onset = spoken.pop()
            spoken.append("ˈ" if stress == "1" else "ˌ")
            spoken.append(onset)
        elif stress == "1":
            spoken.append("ˈ")
        elif stress == "2":
            spoken.append("ˌ")
        spoken.append(glyph)
    return "".join(spoken)


def natural_positives_help(phrase: str, language: str = "en") -> bool:
    """Whether plain-text TTS positives help: only when TTS reads the words as users say them
    (dictionary words; brand names like "sirena" get varied readings)."""
    if not is_english(language):
        return True
    import pronouncing

    words = re.findall(r"[a-z']+", phrase.lower())
    return bool(words) and all(pronouncing.phones_for_word(w) for w in words)


def _generate(
    config: WakeWordConfig, out: Path, splits: list[str], overwrite: bool = False, **knobs: Any
) -> None:
    """Speak ``splits`` with the voices in ``selected-voices.md`` and write the clip shards.

    LiveKit Inference is not called. The clip counts arrive as ``splits__<split>__n_*`` knobs.
    """
    from .samples import write_splits

    write_splits(config, out, splits, overwrite=overwrite, knobs=knobs)


def _done(d: Path, split: str) -> bool:
    if any((d / "data").glob(f"{split}-*.parquet")):
        return True
    # A Windows cache path once replaced the dataset directory with these arrays.
    return all((d / c / "ends.npy").is_file() for c in ("positive", "adversarial", "speech"))


def _bench_config(d: Path) -> dict[str, Any] | None:
    """The bench config a generated dataset was made with."""
    import yaml

    try:
        cfg = yaml.safe_load((d / "bench_config.yaml").read_text())
    except (OSError, yaml.YAMLError):
        return None
    return cfg if isinstance(cfg, dict) else None


def _train_counts(d: Path) -> tuple[int, int, int] | None:
    """(positive, confusable, sentence) clip counts a generated training set was made with."""
    try:
        split = (_bench_config(d) or {})["splits"]["train"]
        return int(split["n_positive"]), int(split["n_adversarial"]), int(split["n_speech"])
    except (KeyError, TypeError):
        return None


def _same_phrase(d: Path, config: WakeWordConfig) -> bool:
    """Whether the dataset in `d` was generated for the config's phrase, language and
    pronunciations (a changed pronunciation means the old clips say the phrase differently).
    Datasets without a readable bench config are kept."""
    bench = _bench_config(d)
    if bench is None:
        return True
    made = {str(k).lower(): str(v) for k, v in (bench.get("pronunciations") or {}).items()}
    return (
        str(bench.get("wake_word", config.wakeword)) == config.wakeword
        and str(bench.get("language", config.language)) == config.language
        and all(made.get(w.lower()) == a for w, a in config.pronunciations.items())
    )


def _wanted(config: WakeWordConfig) -> dict[str, tuple[int, int, int]]:
    """The training sets for the phrase: (positive, confusable, sentence) clips per set."""
    n_pos, n_conf, n_sent = config.n_positive, config.n_confusable, config.n_sentence
    if not phoneme_steered(config):  # plain text only: one set with everything
        return {"natural": (2 * n_pos, n_conf, n_sent)}
    if not natural_positives_help(config.wakeword, config.language):
        # steered clips make up the whole positive share when there are no plain-text ones
        return {"steered": (2 * n_pos, n_conf, n_sent)}
    return {"steered": (n_pos, n_conf, n_sent), "natural": (n_pos, 0, 0)}


def train_datasets(config: WakeWordConfig) -> list[str]:
    """The phrase's training sets (generated by `run_setup`)."""
    d = config.dataset_dir
    return [str(d / k) for k in _wanted(config) if _done(d / k, "train")]


def run_setup(config: WakeWordConfig, eval: bool = False) -> list[str]:
    """Check the environment and generate the training speech (cached). With `eval`, also the
    held-out test set `run_eval` scores on."""
    problems = check_environment(config)
    if problems:
        raise SetupError("cannot set up:\n  - " + "\n  - ".join(problems))
    from .encoders import encoder_dir

    try:  # fetched now (once), so `train` never stops for it
        logger.info("pretrained encoders: %s", encoder_dir("standard").parent)
    except RuntimeError as e:
        raise SetupError(str(e)) from None
    d = config.dataset_dir
    if not phoneme_steered(config):
        logger.info("%r: generating with plain-text TTS only", config.wakeword)
    for kind, (n_pos, n_conf, n_sent) in _wanted(config).items():
        out = d / kind
        done = _done(out, "train")
        if done and _train_counts(out) == (n_pos, n_conf, n_sent) and _same_phrase(out, config):
            continue
        if done:  # the old checkpoint learned from other speech
            logger.info("clip counts, phrase or pronunciations changed: regenerating %s", out)
            (config.runs_dir / "standard.pt").unlink(missing_ok=True)
        logger.info("generating %s training speech for %r", kind, config.wakeword)
        _generate(
            config,
            out,
            ["train"],
            overwrite=done,
            **({"tts__phonemes": False} if kind == "natural" else {}),
            splits__train__n_positive=n_pos,
            splits__train__n_adversarial=n_conf,
            splits__train__n_speech=n_sent,
        )
    if eval:
        test_dataset(config)
    return train_datasets(config)


def test_dataset(config: WakeWordConfig) -> Path:
    """The held-out test set (unseen voices, noise and rooms; cached)."""
    d = config.dataset_dir / "test"
    stale = _done(d, "test") and not _same_phrase(d, config)
    if stale:
        logger.info("phrase, language or pronunciations changed: regenerating %s", d)
    if not _done(d, "test") or stale:
        problems = check_environment(config)
        if problems:
            raise SetupError("cannot generate the test set:\n  - " + "\n  - ".join(problems))
        logger.info("generating the test set for %r", config.wakeword)
        _generate(config, d, ["test"], overwrite=stale)
    return d


def run_train(
    config: WakeWordConfig,
    type: ModelType = "standard",
    device: str | None = None,
    on_step: Any = None,
    tflite: bool | None = None,
) -> Path:
    """Train, calibrate and export; returns the model path. standard: `<name>.onnx`. micro:
    `<name>_micro.tflite` (needs the `tflite` extra, else `<name>_micro.onnx`), distilled from
    the phrase's standard model, which is trained first if needed."""
    import torch

    from .encoders import load_pretrained
    from .export import calibrate, export_streaming
    from .loop import TrainConfig, calibration_logit, default_aug, train

    data = train_datasets(config)
    if not data:
        data = run_setup(config)
    config.runs_dir.mkdir(parents=True, exist_ok=True)
    std_ckpt = config.runs_dir / "standard.pt"
    if type == "standard" or not std_ckpt.exists():
        start = load_pretrained("standard").bake(config.wakeword)
        aug = default_aug(start)
        train_aug = replace(aug, p_party=STANDARD_P_PARTY)
        det = train(
            start,
            data,
            TrainConfig(steps=config.steps, aug=train_aug),
            device=device,
            on_step=on_step,
        )
        torch.save(det.state_dict(), std_ckpt)  # micro's teacher
        c = calibration_logit(det, target_fpph=config.target_fpph, device=device, aug=aug)
        logger.info(
            "calibration: score 0.5 = %.2f false alarms / hour (logit %.2f)", config.target_fpph, c
        )
        out = config.model_path("standard")
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"wake_word": config.wakeword, "language": config.language, "threshold": "0.5"}
        path = export_streaming(
            calibrate(det.cpu(), c), out, metadata={**meta, "format": "sirena-wakeword-v2"}
        )
        from .model_card import write_model_card

        write_model_card(path, config)
        if type == "standard":
            return path
    return _train_micro(config, data, std_ckpt, device, on_step, tflite)


def _train_micro(
    config: WakeWordConfig,
    data: list[str],
    std_ckpt: Path,
    device: str | None,
    on_step: Any = None,
    tflite: bool | None = None,
) -> Path:
    import torch

    from .encoders import load_pretrained
    from .export import calibrate
    from .loop import TrainConfig, calibration_logit, default_aug, train
    from .micro import export_micro

    teacher = load_pretrained("standard").bake(config.wakeword)
    teacher.load_state_dict(torch.load(std_ckpt, map_location="cpu"))
    start = load_pretrained("micro").bake(config.wakeword)
    aug = default_aug(start)
    # party scenes (overlapping talkers) in training only; calibration stays on the plain mix
    train_aug = replace(aug, p_party=MICRO_P_PARTY)
    cfg = TrainConfig(steps=config.micro_steps, ft_top_blocks=None, kd_weight=2.0, aug=train_aug)
    mdet = train(start, data, cfg, device=device, teacher=teacher, on_step=on_step)
    c = calibration_logit(mdet, target_fpph=config.target_fpph, device=device, aug=aug)
    # micro scores are sharper; temperature 4 keeps useful thresholds clear of 1.0
    mdet = calibrate(mdet.cpu(), c, temperature=4.0)
    torch.save(mdet.state_dict(), config.runs_dir / "micro.pt")
    out = config.model_path("micro")
    files = export_micro(mdet, out.parent, config.name, tflite=tflite, dataset=data)
    from .model_card import write_model_card

    for produced in files.values():
        write_model_card(produced, config)
    logger.info("micro model: %s", ", ".join(str(p) for p in files.values()))
    return files.get("tflite", files["onnx"])


def _is_streaming_onnx(path: Path) -> bool:
    """A standard model takes raw audio (`chunk`); a micro `.onnx` takes log-mels (`mel`)."""
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    return any(i.name == "chunk" for i in graph.input)


def run_eval(
    config: WakeWordConfig,
    model_path: str | Path | None = None,
    media: str | Path | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """The held-out test summary: `score` (recall at 0.5 false
    alarms per hour), metrics at threshold 0.5 and, with `media` (`lkwb media`), false alarms per
    hour on long-form TV, music and podcasts."""
    from livekit_wakeword_bench import benchmark

    path = Path(model_path or config.model_path("standard"))
    if not path.exists():
        raise SetupError(f"no model at {path}: train it first (`sirena-wakeword train`)")
    if media is not None and not Path(media).is_dir():
        raise SetupError(f"no media set at {media}: build it once with `lkwb media -o {media}`")
    if path.suffix == ".onnx" and _is_streaming_onnx(path):
        spec = f"livekit:{path}"
    else:  # micro: the host reference runtime, same numerics as the device
        spec = f"sirena.wakeword_train.micro:MicroRuntime?path={path}"
    res = benchmark(spec, test_dataset(config), workers=workers, media=media)
    res.save(config.runs_dir / f"eval_{path.stem}")
    summary: dict[str, Any] = res.summary()
    summary.pop("curve", None)
    return summary
