from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from .config import AppConfig
from .generation import _clear_memory, _generator, load_pipeline
from .images import safe_name, save_labeled_grid
from .runtime import require_ml_stack


def _prompts(config: AppConfig, use_token: bool) -> list[str]:
    subject = (
        f"{config.dataset.unique_token} {config.dataset.class_noun}"
        if use_token
        else f"a {config.dataset.class_noun}"
    )
    return [f"a photo of {subject} {context}" for context in config.inference.contexts]


def _generate(
    pipe: Any,
    prompts: list[str],
    output_dir: Path,
    config: AppConfig,
    resolution_override: int | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    resolution = resolution_override or min(config.inference.width, config.inference.height)
    paths: list[Path] = []
    for index, prompt in enumerate(prompts, start=1):
        print(f"[{index}/{len(prompts)}] {prompt}")
        image = pipe(
            prompt=prompt,
            negative_prompt=config.inference.negative_prompt,
            width=resolution,
            height=resolution,
            num_inference_steps=config.inference.num_inference_steps,
            guidance_scale=config.inference.guidance_scale,
            generator=_generator(config.project.seed + index - 1),
        ).images[0]
        path = output_dir / f"{index:02d}_{safe_name(prompt)}.png"
        image.save(path)
        paths.append(path)
    return paths


def run_baseline(config: AppConfig, resolution_override: int | None = None) -> Path:
    require_ml_stack()
    from diffusers import StableDiffusionPipeline

    output_dir = config.project.output_dir / "baseline"
    pipe = load_pipeline(StableDiffusionPipeline, config.models.base_id, config)
    prompts = _prompts(config, use_token=False)
    paths = _generate(pipe, prompts, output_dir, config, resolution_override)
    images = []
    from PIL import Image

    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    save_labeled_grid(
        images,
        prompts,
        output_dir / "baseline_grid.jpg",
        columns=2,
        tile_size=resolution_override or config.inference.width,
    )
    (output_dir / "prompts.json").write_text(
        json.dumps(prompts, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    del pipe
    _clear_memory()
    print(f"Baseline results: {output_dir}")
    return output_dir


def run_lora_inference(config: AppConfig, resolution_override: int | None = None) -> Path:
    require_ml_stack()
    from diffusers import StableDiffusionPipeline
    from PIL import Image

    if not config.lora_output_dir.is_dir():
        raise FileNotFoundError(
            f"LoRA output not found: {config.lora_output_dir}. Run the train command first."
        )

    output_dir = config.project.output_dir / "lora"
    pipe = load_pipeline(StableDiffusionPipeline, config.models.base_id, config)
    pipe.load_lora_weights(str(config.lora_output_dir))
    prompts = _prompts(config, use_token=True)
    lora_paths = _generate(pipe, prompts, output_dir, config, resolution_override)
    lora_images = []
    for path in lora_paths:
        with Image.open(path) as image:
            lora_images.append(image.convert("RGB").copy())
    save_labeled_grid(
        lora_images,
        prompts,
        output_dir / "lora_grid.jpg",
        columns=2,
        tile_size=resolution_override or config.inference.width,
    )

    baseline_dir = config.project.output_dir / "baseline"
    baseline_paths = sorted(baseline_dir.glob("*.png"))
    if len(baseline_paths) >= len(lora_paths):
        comparison_images = []
        comparison_labels = []
        baseline_prompts = _prompts(config, use_token=False)
        for index, lora_path in enumerate(lora_paths):
            with Image.open(baseline_paths[index]) as image:
                comparison_images.append(image.convert("RGB").copy())
            comparison_labels.append(f"BASE: {baseline_prompts[index]}")
            with Image.open(lora_path) as image:
                comparison_images.append(image.convert("RGB").copy())
            comparison_labels.append(f"LORA: {prompts[index]}")
        save_labeled_grid(
            comparison_images,
            comparison_labels,
            config.project.output_dir / "base_vs_lora_comparison.jpg",
            columns=2,
            tile_size=resolution_override or config.inference.width,
        )
    else:
        print("WARNING: baseline images are missing; comparison grid was not created.")

    del pipe
    gc.collect()
    _clear_memory()
    print(f"LoRA results: {output_dir}")
    return output_dir
