from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any


@dataclass(frozen=True)
class ProjectSettings:
    name: str
    output_dir: Path
    artifacts_dir: Path
    seed: int
    low_vram: bool


@dataclass(frozen=True)
class ModelSettings:
    base_id: str
    inpaint_id: str
    depth_id: str


@dataclass(frozen=True)
class DatasetSettings:
    path: Path
    metadata_path: Path
    expected_images: int
    unique_token: str
    class_noun: str

    @property
    def instance_prompt(self) -> str:
        return f"a photo of {self.unique_token} {self.class_noun}"

    @property
    def class_prompt(self) -> str:
        return f"a photo of a {self.class_noun}"

    @property
    def validation_prompt(self) -> str:
        return f"a photo of {self.unique_token} {self.class_noun} in a studio"


@dataclass(frozen=True)
class InferenceSettings:
    width: int
    height: int
    num_inference_steps: int
    guidance_scale: float
    negative_prompt: str
    contexts: tuple[str, ...]


@dataclass(frozen=True)
class TrainingSettings:
    script_version: str
    resolution: int
    train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    max_train_steps: int
    checkpointing_steps: int
    checkpoints_total_limit: int
    validation_epochs: int
    num_validation_images: int
    lora_rank: int
    mixed_precision: str
    gradient_checkpointing: bool
    pre_compute_text_embeddings: bool
    use_8bit_adam: bool
    enable_xformers: bool
    allow_tf32: bool
    with_prior_preservation: bool
    num_class_images: int
    prior_loss_weight: float


@dataclass(frozen=True)
class Lab1Settings:
    text_prompt: str
    text_negative_prompt: str
    guidance_prompt: str
    guidance_values: tuple[float, ...]
    diy_prompt: str
    img2img_prompt: str
    inpaint_prompt: str
    depth_prompt: str


@dataclass(frozen=True)
class AppConfig:
    config_path: Path
    root: Path
    project: ProjectSettings
    models: ModelSettings
    dataset: DatasetSettings
    inference: InferenceSettings
    training: TrainingSettings
    lab1: Lab1Settings

    @property
    def lora_output_dir(self) -> Path:
        return self.project.output_dir / "dreambooth_lora"

    @property
    def class_images_dir(self) -> Path:
        return self.project.output_dir / "class_images"


def _required(data: dict[str, Any], section: str) -> dict[str, Any]:
    value = data.get(section)
    if not isinstance(value, dict):
        raise ValueError(f"Missing [{section}] section in config")
    return value


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_config(path: str | Path = "config.toml") -> AppConfig:
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("rb") as handle:
        data = tomllib.load(handle)

    root = config_path.parent
    project = _required(data, "project")
    models = _required(data, "models")
    dataset = _required(data, "dataset")
    inference = _required(data, "inference")
    training = _required(data, "training")
    lab1 = _required(data, "lab1")

    result = AppConfig(
        config_path=config_path,
        root=root,
        project=ProjectSettings(
            name=str(project["name"]),
            output_dir=_resolve(root, str(project["output_dir"])),
            artifacts_dir=_resolve(root, str(project["artifacts_dir"])),
            seed=int(project["seed"]),
            low_vram=bool(project["low_vram"]),
        ),
        models=ModelSettings(
            base_id=str(models["base_id"]),
            inpaint_id=str(models["inpaint_id"]),
            depth_id=str(models["depth_id"]),
        ),
        dataset=DatasetSettings(
            path=_resolve(root, str(dataset["path"])),
            metadata_path=_resolve(root, str(dataset["metadata_path"])),
            expected_images=int(dataset["expected_images"]),
            unique_token=str(dataset["unique_token"]),
            class_noun=str(dataset["class_noun"]),
        ),
        inference=InferenceSettings(
            width=int(inference["width"]),
            height=int(inference["height"]),
            num_inference_steps=int(inference["num_inference_steps"]),
            guidance_scale=float(inference["guidance_scale"]),
            negative_prompt=str(inference["negative_prompt"]),
            contexts=tuple(str(item) for item in inference["contexts"]),
        ),
        training=TrainingSettings(
            script_version=str(training["script_version"]),
            resolution=int(training["resolution"]),
            train_batch_size=int(training["train_batch_size"]),
            gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
            learning_rate=float(training["learning_rate"]),
            max_train_steps=int(training["max_train_steps"]),
            checkpointing_steps=int(training["checkpointing_steps"]),
            checkpoints_total_limit=int(training["checkpoints_total_limit"]),
            validation_epochs=int(training["validation_epochs"]),
            num_validation_images=int(training["num_validation_images"]),
            lora_rank=int(training["lora_rank"]),
            mixed_precision=str(training["mixed_precision"]),
            gradient_checkpointing=bool(training["gradient_checkpointing"]),
            pre_compute_text_embeddings=bool(training["pre_compute_text_embeddings"]),
            use_8bit_adam=bool(training["use_8bit_adam"]),
            enable_xformers=bool(training["enable_xformers"]),
            allow_tf32=bool(training["allow_tf32"]),
            with_prior_preservation=bool(training["with_prior_preservation"]),
            num_class_images=int(training["num_class_images"]),
            prior_loss_weight=float(training["prior_loss_weight"]),
        ),
        lab1=Lab1Settings(
            text_prompt=str(lab1["text_prompt"]),
            text_negative_prompt=str(lab1["text_negative_prompt"]),
            guidance_prompt=str(lab1["guidance_prompt"]),
            guidance_values=tuple(float(item) for item in lab1["guidance_values"]),
            diy_prompt=str(lab1["diy_prompt"]),
            img2img_prompt=str(lab1["img2img_prompt"]),
            inpaint_prompt=str(lab1["inpaint_prompt"]),
            depth_prompt=str(lab1["depth_prompt"]),
        ),
    )

    if result.inference.width % 8 or result.inference.height % 8:
        raise ValueError("Inference width and height must be divisible by 8")
    if not result.dataset.unique_token.strip() or " " in result.dataset.unique_token.strip():
        raise ValueError("unique_token must be one non-empty token")
    return result
