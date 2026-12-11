"""Training config: only `wakeword` is required (`sirena-wakeword setup` writes <name>.yaml)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ModelType = Literal["standard", "micro"]
PLANS = ("build", "ship", "scale")  # clip-generation sizes kept for saved configs


def cache_dir() -> Path:
    """Local cache for encoders, clips, voices, and studio jobs.

    ``SIRENA_CACHE`` overrides the folder. Otherwise clips are stored on E:, which
    has the free space; the system drive does not.
    """
    chosen = os.environ.get("SIRENA_CACHE")
    if chosen:
        return Path(chosen)
    roomy = Path("E:/sirena-wakeword-cache")
    if Path("E:/").exists():
        return roomy
    return Path.home() / ".cache" / "sirena-wakeword"


CACHE = cache_dir()


def slug(phrase: str) -> str:
    """File-safe model name for a phrase: "Hey Sirena!" -> "hey_sirena"."""
    return re.sub(r"[^\w]+", "_", phrase.lower(), flags=re.UNICODE).strip("_") or "wakeword"


def is_english(language: str) -> bool:
    """Whether a language code is English ("en", "en-US", "en_GB", ...)."""
    return re.split(r"[-_]", language.strip().lower())[0] == "en"


class WakeWordConfig(BaseModel):
    # a misspelt key would otherwise fall back to its default without a word
    model_config = ConfigDict(extra="forbid")

    wakeword: str = Field(min_length=1, description='The wake phrase, e.g. "hey sirena"')
    model_name: str | None = Field(None, description="Output file stem (default: from the phrase)")
    language: str = Field("en", description="Language of the phrase (TTS voices)")
    pronunciations: dict[str, str] = Field(
        default_factory=dict,
        description='ARPAbet for words outside the CMU dictionary, e.g. {"zork": "Z AO1 R K"}',
    )
    output_dir: Path = Field(Path("."), description="Where models are written")
    data_dir: Path | None = Field(
        None, description="Where generated speech lives (default: the cache, per wake word)"
    )

    # local dataset size. Cloud TTS is not used.
    plan: str = Field("build", description="Dataset size name kept for older configs: build / ship / scale")
    concurrency: int | None = Field(
        None, ge=1, description="Concurrent TTS requests; overrides `plan` (e.g. enterprise)"
    )
    n_positive: int = Field(
        500, ge=1, description="Wake word clips per dataset (x2 when there are no plain-text ones)"
    )
    n_confusable: int = Field(500, ge=0, description="Close-sounding confusable clips")
    n_sentence: int = Field(150, ge=0, description="Everyday sentences (negatives)")

    # training
    steps: int = Field(5000, ge=1, description="Fine-tuning steps, standard model")
    micro_steps: int = Field(5000, ge=1, description="Fine-tuning steps, micro model")
    target_fpph: float = Field(0.5, gt=0, description="False alarms per hour at score 0.5")

    @property
    def name(self) -> str:
        return self.model_name or slug(self.wakeword)

    @property
    def dataset_dir(self) -> Path:
        return Path(self.data_dir) if self.data_dir else CACHE / "datasets" / self.name

    @property
    def runs_dir(self) -> Path:
        return CACHE / "runs" / self.name

    def model_path(self, type: ModelType = "standard") -> Path:
        stem = self.name if type == "standard" else f"{self.name}_micro"
        return Path(self.output_dir) / f"{stem}.{'onnx' if type == 'standard' else 'tflite'}"

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        data = self.model_dump(mode="json", exclude_none=True)
        if not data["pronunciations"]:
            del data["pronunciations"]
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        return path


def load_config(path: str | Path) -> WakeWordConfig:
    """A config from YAML (`sirena-wakeword setup` writes one per wake word)."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    return WakeWordConfig(**data)


def default_config_path(wakeword: str) -> Path:
    return Path(f"{slug(wakeword)}.yaml")
