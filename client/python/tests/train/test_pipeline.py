"""Config, environment checks and the CLI surface (no training, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from sirena.wakeword_train.config import WakeWordConfig, default_config_path, load_config, slug


def test_only_the_wakeword_is_required(tmp_path: Path) -> None:
    cfg = WakeWordConfig(wakeword="Hey Sirena!")
    assert cfg.name == "hey_sirena"
    assert cfg.model_path("standard").name == "hey_sirena.onnx"
    assert cfg.model_path("micro").name == "hey_sirena_micro.tflite"
    assert cfg.steps == 5000 and cfg.plan == "build" and cfg.concurrency is None
    assert (
        slug("你好小智") == "你好小智"
        and default_config_path("hey jarvis").name == "hey_jarvis.yaml"
    )


def test_config_round_trip(sample_config: WakeWordConfig, tmp_path: Path) -> None:
    cfg = sample_config.model_copy(update={"plan": "ship", "concurrency": 12, "steps": 1000})
    again = load_config(cfg.save(tmp_path / "c.yaml"))
    assert again == cfg


def test_environment_problems_are_reported(
    sample_config: WakeWordConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sirena.wakeword_train.pipeline import check_environment

    for k in ("SIRENA_URL", "SIRENA_API_KEY", "SIRENA_API_SECRET"):
        monkeypatch.delenv(k, raising=False)
    problems = check_environment(sample_config.model_copy(update={"plan": "nope"}))
    assert not any("SIRENA_" in p for p in problems)
    assert any("unknown plan" in p for p in problems)


def test_cli_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sirena.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        "sirena.wakeword_train.pipeline.run_setup",
        lambda cfg, eval=False: calls.append(("setup", cfg)) or [],
    )
    monkeypatch.setattr(
        "sirena.wakeword_train.pipeline.run_train",
        lambda cfg, type="standard": calls.append((type, cfg)) or Path("x.onnx"),
    )
    monkeypatch.setattr("sirena.wakeword_train.pipeline.check_environment", lambda cfg: [])
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "--wakeword", "hey robot", "--plan", "ship"])
    assert r.exit_code == 0, r.output
    assert load_config("hey_robot.yaml").plan == "ship"  # setup wrote the default config
    r = runner.invoke(
        cli.app, ["train", "--wakeword", "hey robot", "--type", "micro", "--steps", "7"]
    )
    assert r.exit_code == 0, r.output
    kind, cfg = calls[-1]
    assert kind == "micro" and cfg.plan == "ship" and cfg.micro_steps == 7  # read the saved config
    r = runner.invoke(cli.app, ["train", "--wakeword", "hey robot", "--type", "large"])
    assert r.exit_code != 0


def test_cli_clips_and_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sirena.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    calls: list[WakeWordConfig] = []
    monkeypatch.setattr(
        "sirena.wakeword_train.pipeline.run_setup", lambda cfg, eval=False: calls.append(cfg) or []
    )
    monkeypatch.setattr(
        "sirena.wakeword_train.pipeline.run_train",
        lambda cfg, type="standard": calls.append(cfg) or Path("x.onnx"),
    )
    monkeypatch.setattr("sirena.wakeword_train.pipeline.check_environment", lambda cfg: [])
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "-w", "hey robot", "--clips", "4"])
    assert r.exit_code == 0, r.output
    saved = load_config("hey_robot.yaml")
    assert (saved.n_positive, saved.n_confusable, saved.n_sentence) == (2000, 2000, 600)
    r = runner.invoke(cli.app, ["train", "-w", "hey robot", "--out", "models"])
    assert r.exit_code == 0, r.output
    assert calls[-1].model_path("standard") == Path("models/hey_robot.onnx")
    assert calls[-1].n_positive == 2000  # train reads the counts setup saved
    assert "--config" not in runner.invoke(cli.app, ["setup", "--help"]).output


def test_setup_regenerates_when_clip_counts_change(
    sample_config: WakeWordConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    from sirena.wakeword_train import pipeline

    made: list[tuple[str, bool, int]] = []

    def fake_generate(config, out, splits, overwrite=False, **knobs):  # type: ignore[no-untyped-def]
        made.append((out.name, overwrite, knobs["splits__train__n_positive"]))
        (out / "data").mkdir(parents=True, exist_ok=True)
        (out / "data" / "train-00000.parquet").touch()
        split = {
            "n_positive": knobs["splits__train__n_positive"],
            "n_adversarial": knobs["splits__train__n_adversarial"],
            "n_speech": knobs["splits__train__n_speech"],
        }
        bench = {
            "wake_word": config.wakeword,
            "language": config.language,
            "pronunciations": dict(config.pronunciations),
            "splits": {"train": split},
        }
        (out / "bench_config.yaml").write_text(yaml.safe_dump(bench))

    monkeypatch.setattr("sirena.wakeword_train.config.CACHE", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "check_environment", lambda config: [])
    monkeypatch.setattr(
        "sirena.wakeword_train.encoders.encoder_dir", lambda tier: tmp_path / "enc" / tier
    )
    monkeypatch.setattr(pipeline, "natural_positives_help", lambda phrase, language="en": True)
    monkeypatch.setattr(pipeline, "_generate", fake_generate)
    cfg = sample_config.model_copy(update={"data_dir": tmp_path / "data"})
    pipeline.run_setup(cfg)
    assert made == [("steered", False, 500), ("natural", False, 500)]
    pipeline.run_setup(cfg)  # cached: nothing new
    assert len(made) == 2
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)
    (cfg.runs_dir / "standard.pt").touch()
    pipeline.run_setup(cfg.model_copy(update={"n_positive": 2000}))
    assert made[2:] == [("steered", True, 2000), ("natural", True, 2000)]
    assert not (cfg.runs_dir / "standard.pt").exists()  # the old teacher learned from other speech
    # a changed pronunciation: the old clips say the phrase differently
    bigger = cfg.model_copy(update={"n_positive": 2000})
    pipeline.run_setup(bigger)
    assert len(made) == 4
    pipeline.run_setup(bigger.model_copy(update={"pronunciations": {"test": "T EH1 S T"}}))
    assert [m[:2] for m in made[4:]] == [("steered", True), ("natural", True)]


def test_cli_overrides_are_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sirena.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sirena.wakeword_train.pipeline.check_environment", lambda cfg: [])
    monkeypatch.setattr("sirena.wakeword_train.pipeline.run_setup", lambda cfg, eval=False: [])
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "-w", "hey robot", "--concurrency", "0"])
    assert r.exit_code == 1 and "concurrency" in r.output
    assert not Path("hey_robot.yaml").exists()
    r = runner.invoke(cli.app, ["train", "-w", "hey robot", "--steps", "0"])
    assert r.exit_code == 1 and "steps" in r.output
    Path("hey_robot.yaml").write_text("wakeword: hey robot\nmicro_step: 10\n")  # typo
    r = runner.invoke(cli.app, ["train", "-w", "hey robot"])
    assert r.exit_code == 1 and "micro_step" in r.output and "hey_robot.yaml" in r.output


def test_language_codes() -> None:
    from sirena.wakeword_train.config import is_english
    from sirena.wakeword_train.pipeline import natural_positives_help, phrase_problems

    assert is_english("en") and is_english("en-US") and is_english("EN_gb")
    assert not is_english("es") and not is_english("eng-x")
    assert "zork" in phrase_problems(WakeWordConfig(wakeword="hey zork", language="en-US"))[0]
    assert not natural_positives_help("hey zork", language="en-US")


def test_clip_cache_follows_the_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from sirena.wakeword_train import data

    ds = tmp_path / "ds"
    (ds / "data").mkdir(parents=True)
    parquet = ds / "data" / "train-00000.parquet"
    parquet.touch()
    cdir = tmp_path / "cache"
    assert not data._cache_fresh(cdir, ds)
    for c in data._CATS:
        (cdir / c).mkdir(parents=True)
        (cdir / c / "ends.npy").touch()
    assert data._cache_fresh(cdir, ds)
    later = (cdir / "speech" / "ends.npy").stat().st_mtime + 10
    os.utime(parquet, (later, later))  # regenerated after the cache was built
    assert not data._cache_fresh(cdir, ds)


def test_cli_setup_checks_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sirena.wakeword_train import cli

    monkeypatch.chdir(tmp_path)
    for k in ("SIRENA_URL", "SIRENA_API_KEY", "SIRENA_API_SECRET"):
        monkeypatch.delenv(k, raising=False)
    runner = CliRunner()
    r = runner.invoke(cli.app, ["setup", "-w", "hey zork"])
    assert r.exit_code == 1
    assert "SIRENA_" not in r.output and "--pronounce" in r.output and "zork" in r.output
    assert not Path("hey_zork.yaml").exists()  # nothing written when setup cannot run
    assert runner.invoke(cli.app, ["--version"]).output.startswith("sirena-wakeword ")
    r = runner.invoke(cli.app, ["eval", "-w", "hey zork", "-m", "missing.onnx"])
    assert r.exit_code == 1 and "no model at missing.onnx" in r.output


def test_cli_pronounce_is_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sirena.wakeword_train import cli, pipeline

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "run_setup", lambda cfg, eval=False: [])
    seen: list[list[str]] = []
    monkeypatch.setattr(
        pipeline, "check_environment", lambda cfg: seen.append(pipeline.phrase_problems(cfg)) or []
    )
    r = CliRunner().invoke(cli.app, ["setup", "-w", "hey zork", "--pronounce", "Zork=Z AO1 R K"])
    assert r.exit_code == 0, r.output
    assert seen == [[]]  # the pronunciation covers the unknown word
    assert load_config("hey_zork.yaml").pronunciations == {"zork": "Z AO1 R K"}


def test_phrase_pronunciations() -> None:
    from sirena.wakeword_train.pipeline import _wanted, phoneme_steered, phrase_problems

    assert phrase_problems(WakeWordConfig(wakeword="hey robot")) == []
    zork = WakeWordConfig(wakeword="hey zork")
    assert "zork" in phrase_problems(zork)[0] and not phoneme_steered(zork)
    fixed = zork.model_copy(update={"pronunciations": {"zork": "Z AO1 R K"}})
    assert phrase_problems(fixed) == [] and phoneme_steered(fixed)
    bad = zork.model_copy(update={"pronunciations": {"zork": "zork"}})
    assert "not ARPAbet" in phrase_problems(bad)[0]
    # other languages: no error, plain-text TTS only, one set with every clip
    vi = WakeWordConfig(wakeword="xin chào", language="vi")
    assert phrase_problems(vi) == [] and not phoneme_steered(vi)
    assert _wanted(vi) == {"natural": (1000, 500, 150)}
    es = WakeWordConfig(wakeword="hola amigo", language="es")  # dictionary words, still Spanish
    assert not phoneme_steered(es) and _wanted(es) == {"natural": (1000, 500, 150)}


def test_wake_word_pronunciation_is_generated() -> None:
    from sirena.wakeword_train.pipeline import (
        _spell_phones,
        arpabet_to_ipa,
        joined_pronunciation,
        phrase_problems,
        phrase_pronunciations,
    )

    phones = phrase_pronunciations("hey sirena")
    assert phones["hey"] == "HH EY1"
    assert set(phones) == {"hey", "sirena"}
    assert phrase_problems(WakeWordConfig(wakeword="hey sirena", pronunciations=phones)) == []
    sounded = phrase_pronunciations("namaste")["namaste"]
    assert "1" in sounded and sounded.split()[0] == "N"
    assert "ˈ" in arpabet_to_ipa(phones["sirena"])
    phrase, together = joined_pronunciation("ok nino")
    ok = phrase_pronunciations("ok")["ok"]
    nino = phrase_pronunciations("nino")["nino"]
    assert phrase == "ok nino"
    assert together == f"{ok} {nino}"
    assert together != _spell_phones("oknino")


def test_pronunciation_follows_the_accent() -> None:
    from sirena.wakeword_train.pipeline import accent_pronunciation

    us_park = accent_pronunciation("park", "US").split()
    uk_park = accent_pronunciation("park", "UK").split()
    assert "R" in us_park
    assert "R" not in uk_park
    us_path = accent_pronunciation("path", "US").split()
    uk_path = accent_pronunciation("path", "UK").split()
    indian_path = accent_pronunciation("path", "Indian").split()
    assert us_path != uk_path
    assert "TH" in us_path and "TH" in uk_path
    assert "TH" not in indian_path and "T" in indian_path
    assert accent_pronunciation("ok nino", "UK") == accent_pronunciation("ok nino", "US")
    assert accent_pronunciation("ok nino", "Irish") == accent_pronunciation("ok nino", "US")


def test_voice_file_keeps_the_six_speakers() -> None:
    from sirena.wakeword_train.samples import load_voice_settings, voices_file

    path = voices_file()
    assert path is not None
    settings = load_voice_settings(path)
    assert [voice.name for voice in settings.voices] == [
        "Ryan",
        "Aiden",
        "Uncle Fu",
        "Vivian",
        "Sohee",
        "Ono Anna",
    ]
    assert settings.voices[2].speaker_id == "Uncle_Fu"
    assert settings.voices[5].speaker_id == "Ono_Anna"
    assert (settings.speed, settings.pitch, settings.tone) == (1.0, 0.0, "Natural")


def test_generate_uses_the_voice_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from sirena.wakeword_train import pipeline, samples

    spoken: list[tuple[str, str, str]] = []

    def fake(
        text: str, voice: samples.Voice, model: str, instruct: str, speed: float
    ) -> np.ndarray:
        del instruct, speed
        spoken.append((text, voice.name, model))
        return np.full(1600, 0.2, dtype=np.float32)

    monkeypatch.setattr(samples, "synthesize", fake)
    cfg = WakeWordConfig(wakeword="hey robot")
    pipeline._generate(
        cfg,
        tmp_path,
        ["train"],
        splits__train__n_positive=3,
        splits__train__n_adversarial=1,
        splits__train__n_speech=1,
    )
    names = {name for _, name, _ in spoken}
    models = {model for _, _, model in spoken}
    assert names <= {"Ryan", "Aiden", "Uncle Fu", "Vivian", "Sohee", "Ono Anna"}
    assert "Serena" not in names
    assert models == set(samples.MODELS)
    assert any(text == "hey robot" for text, _, _ in spoken)
    assert (tmp_path / "data" / "train-00000.parquet").is_file()
    saved = __import__("yaml").safe_load((tmp_path / "bench_config.yaml").read_text())
    assert saved["splits"]["train"] == {"n_positive": 3, "n_adversarial": 1, "n_speech": 1}


def test_accents_split_the_clips_and_report_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from sirena.wakeword_train import samples

    spoken: list[tuple[str, str, str, str]] = []

    def fake(
        text: str, voice: samples.Voice, model: str, instruct: str, speed: float
    ) -> np.ndarray:
        del speed
        spoken.append((text, voice.name, model, instruct))
        return np.full(1600, 0.2, dtype=np.float32)

    monkeypatch.setattr(samples, "synthesize", fake)
    seen: list[tuple[int, int]] = []
    cfg = WakeWordConfig(wakeword="namaste")
    samples.write_splits(
        cfg,
        tmp_path,
        ["train"],
        knobs={
            "splits__train__n_positive": 4,
            "splits__train__n_adversarial": 2,
            "splits__train__n_speech": 2,
        },
        accents=["US", "Indian"],
        on_progress=lambda done, total: seen.append((done, total)),
    )
    positives = [row for row in spoken if row[0] == "namaste"]
    american = [row for row in positives if "American" in row[3]]
    indian = [row for row in positives if "Indian" in row[3]]
    assert len(positives) == 4
    assert len(american) == 2 and len(indian) == 2
    assert {row[1] for row in american} == {"Aiden"}
    assert all(row[2] != samples.QWEN_06 for row in indian)
    assert seen[0] == (0, len(spoken)) and seen[-1] == (len(spoken), len(spoken))
    instruct, names, models = samples._accent_choice("Irish")
    assert "Irish English" in instruct
    assert names is None and samples.QWEN_06 not in models


def test_user_recordings_join_the_positive_clips(tmp_path: Path) -> None:
    import wave

    import numpy as np
    import pyarrow.parquet as pq

    from sirena.wakeword_train import samples

    path = tmp_path / "mine.wav"
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.full(16000, 1200, dtype=np.int16).tobytes())
    cfg = WakeWordConfig(wakeword="namaste")
    assert samples.append_user_clips(tmp_path, cfg, [path]) == 1
    table = pq.read_table(tmp_path / "data" / "train-00001.parquet")
    assert table.column("category").to_pylist() == ["positive"]
    assert table.column("model").to_pylist() == ["upload"]


def test_default_aug_follows_the_log_mel_floor() -> None:
    import torch

    from sirena.wakeword_train.augment import AugConfig, robust_aug
    from sirena.wakeword_train.loop import default_aug
    from sirena.wakeword_train.nn import MEL_DEFAULT, MEL_LOW_FLOOR, LogMel

    def det(params: tuple[float, float, float]) -> torch.nn.Module:
        m = torch.nn.Module()
        m.encoder = torch.nn.Module()
        m.encoder.frontend = LogMel(params=params)
        return m

    assert default_aug(det(MEL_DEFAULT)) == AugConfig(p_codec=0.25)  # float32 params
    assert default_aug(det(MEL_LOW_FLOOR)) == robust_aug()


def test_saved_clips_stay_in_their_folder(tmp_path: Path) -> None:
    import numpy as np

    from sirena.wakeword_train.data import _CATS, clipset_dir, load_clipsets

    dataset = tmp_path / "steered"
    for cat in _CATS:
        (dataset / cat).mkdir(parents=True)
        np.save(dataset / cat / "audio.npy", np.zeros(8, np.int16))
        np.save(dataset / cat / "offsets.npy", np.zeros(1, np.int64))
        np.save(dataset / cat / "lengths.npy", np.ones(1, np.int64))
        np.save(dataset / cat / "starts.npy", np.zeros(1, np.int64))
        np.save(dataset / cat / "ends.npy", np.ones(1, np.int64))
    loaded = load_clipsets(dataset)
    assert len(loaded["positive"]) == 1
    assert (dataset / "positive" / "audio.npy").is_file()
    windows = r"C:\Users\Sirena Tech\.cache\sirena-wakeword\studio\job\datasets\steered"
    cached = clipset_dir(windows)
    assert cached != Path(windows)
    assert cached.parent.name == "clipsets"
    assert cached.name.startswith("Users_")


def test_confusables_skip_lines_a_voice_cannot_say() -> None:
    from types import SimpleNamespace

    from sirena.wakeword_train.samples import _confusables

    cfg = SimpleNamespace(
        wakeword="ok nino",
        pronunciations={"ok": "OW1 K EY1", "nino": "N IY1 N OW0"},
    )
    lines = [line.lower() for line in _confusables(cfg)]
    assert lines
    assert "a" not in lines and "aaa" not in lines
    assert all(len(set(line)) > 1 for line in lines)


def test_model_card_records_the_device_contract(tmp_path: Path) -> None:
    from sirena.wakeword_train.model_card import build_model_card, write_model_card

    config = WakeWordConfig(
        wakeword="ok nina",
        pronunciations={"ok": "OW1 K EY1", "nina": "N IY1 N AH0"},
        n_positive=2000,
        n_confusable=2000,
        n_sentence=600,
        target_fpph=0.5,
    )
    standard = build_model_card(tmp_path / "ok_nina.onnx", config, ["Indian", "UK"])
    assert standard["format"] == "onnx"
    assert standard["quantization"] == "float32"
    assert standard["probability_cutoff"] == 0.5
    assert standard["sliding_window"] == {
        "context_frames": 16,
        "context_seconds": 1.28,
        "hop_ms": 80,
        "hop_samples": 1280,
    }
    assert standard["training"]["wake_word_clips"] == 2000
    assert standard["training"]["steps"] == 5000
    assert standard["accents"] == ["Indian", "UK"]
    assert standard["input"]["kind"] == "pcm_f32"

    small = build_model_card(tmp_path / "ok_nina_micro.tflite", config)
    assert small["model"] == "micro"
    assert small["format"] == "tflite"
    assert small["quantization"] == "int8"
    assert small["quantization_scope"] == ["weights", "activations", "inputs", "outputs"]
    assert small["training"]["steps"] == 5000
    assert small["input"]["kind"] == "log_mel"
    assert small["input"]["frames"] == 8
    assert "mel_params" not in small["input"]

    dest = write_model_card(tmp_path / "ok_nina.onnx", config)
    assert dest.name == "ok_nina.onnx.json"
    assert dest.is_file()
