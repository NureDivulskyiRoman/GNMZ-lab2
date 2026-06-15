from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from .config import AppConfig
from .dataset import image_paths
from .images import save_labeled_grid
from .runtime import ensure_hf_token, require_ml_stack


def _device_and_dtype() -> tuple[Any, Any, bool]:
    import torch

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    dtype = torch.float16 if cuda else torch.float32
    return device, dtype, cuda


def _clear_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_pipeline(
    pipeline_class: Any,
    model_id: str,
    config: AppConfig,
    **pretrained_kwargs: Any,
) -> Any:
    require_ml_stack()
    ensure_hf_token()
    device, dtype, cuda = _device_and_dtype()

    load_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
    }
    load_kwargs.update(pretrained_kwargs)
    pipeline = pipeline_class.from_pretrained(model_id, **load_kwargs)
    if hasattr(pipeline, "enable_attention_slicing"):
        pipeline.enable_attention_slicing()

    if cuda and config.project.low_vram:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline = pipeline.to(device)
    return pipeline


def _generator(seed: int) -> Any:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.Generator(device=device).manual_seed(seed)


def _prepare_init_image(config: AppConfig, resolution: int) -> Any:
    from PIL import Image, ImageOps

    paths = image_paths(config.dataset.path)
    if not paths:
        raise RuntimeError(f"No input images in {config.dataset.path}")
    with Image.open(paths[0]) as image:
        return ImageOps.fit(
            ImageOps.exif_transpose(image).convert("RGB"),
            (resolution, resolution),
            method=Image.Resampling.LANCZOS,
        )


def _build_mask(resolution: int) -> Any:
    from PIL import Image, ImageDraw

    mask = Image.new("L", (resolution, resolution), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse(
        (
            int(resolution * 0.55),
            int(resolution * 0.08),
            int(resolution * 0.95),
            int(resolution * 0.48),
        ),
        fill=255,
    )
    return mask


def _encode_prompt(pipe: Any, prompt: str, negative_prompt: str, device: Any) -> Any:
    import torch

    tokenizer = pipe.tokenizer
    max_length = tokenizer.model_max_length
    prompt_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    negative_inputs = tokenizer(
        negative_prompt,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        prompt_embeds = pipe.text_encoder(prompt_inputs.input_ids.to(device))[0]
        negative_embeds = pipe.text_encoder(negative_inputs.input_ids.to(device))[0]
    return torch.cat([negative_embeds, prompt_embeds])


def diy_text_to_image(
    pipe: Any,
    prompt: str,
    negative_prompt: str,
    resolution: int,
    steps: int,
    guidance_scale: float,
    seed: int,
) -> Any:
    import numpy as np
    from PIL import Image
    import torch
    from diffusers import DDIMScheduler

    device = getattr(pipe, "_execution_device", next(pipe.unet.parameters()).device)
    dtype = pipe.unet.dtype
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    scheduler.set_timesteps(steps, device=device)
    prompt_embeds = _encode_prompt(pipe, prompt, negative_prompt, device).to(dtype=dtype)

    channels = pipe.unet.config.in_channels
    latent_height = resolution // pipe.vae_scale_factor
    latent_width = resolution // pipe.vae_scale_factor
    latents = torch.randn(
        (1, channels, latent_height, latent_width),
        generator=_generator(seed),
        device=device,
        dtype=dtype,
    )
    latents *= scheduler.init_noise_sigma

    with torch.no_grad():
        for timestep in scheduler.timesteps:
            latent_input = torch.cat([latents] * 2)
            latent_input = scheduler.scale_model_input(latent_input, timestep)
            noise = pipe.unet(
                latent_input,
                timestep,
                encoder_hidden_states=prompt_embeds,
            ).sample
            noise_uncond, noise_text = noise.chunk(2)
            noise = noise_uncond + guidance_scale * (noise_text - noise_uncond)
            latents = scheduler.step(noise, timestep, latents).prev_sample

        decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample

    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    array = decoded[0].detach().cpu().permute(1, 2, 0).float().numpy()
    return Image.fromarray((array * 255).round().astype(np.uint8))


def run_lab1(
    config: AppConfig,
    with_depth: bool = False,
    resolution_override: int | None = None,
) -> Path:
    require_ml_stack()
    import torch
    from diffusers import (
        StableDiffusionDepth2ImgPipeline,
        StableDiffusionImg2ImgPipeline,
        StableDiffusionInpaintPipeline,
        StableDiffusionPipeline,
    )

    resolution = resolution_override or min(config.inference.width, config.inference.height)
    if resolution % 8:
        raise ValueError("Resolution must be divisible by 8")

    output_dir = config.project.output_dir / "lab1"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "model": config.models.base_id,
        "resolution": resolution,
        "seed": config.project.seed,
        "results": [],
    }

    print("Loading Text-to-Image pipeline...")
    pipe = load_pipeline(StableDiffusionPipeline, config.models.base_id, config)
    basic = pipe(
        prompt=config.lab1.text_prompt,
        negative_prompt=config.lab1.text_negative_prompt,
        width=resolution,
        height=resolution,
        guidance_scale=8.0,
        num_inference_steps=config.inference.num_inference_steps,
        generator=_generator(config.project.seed),
    ).images[0]
    basic_path = output_dir / "text2img_basic.png"
    basic.save(basic_path)
    manifest["results"].append(str(basic_path))

    guidance_images: list[Any] = []
    guidance_labels: list[str] = []
    for value in config.lab1.guidance_values:
        image = pipe(
            prompt=config.lab1.guidance_prompt,
            negative_prompt=config.inference.negative_prompt,
            width=resolution,
            height=resolution,
            guidance_scale=value,
            num_inference_steps=config.inference.num_inference_steps,
            generator=_generator(config.project.seed),
        ).images[0]
        path = output_dir / f"guidance_{value:g}.png"
        image.save(path)
        guidance_images.append(image)
        guidance_labels.append(f"guidance_scale={value:g}")
        manifest["results"].append(str(path))
    grid_path = save_labeled_grid(
        guidance_images,
        guidance_labels,
        output_dir / "guidance_comparison.jpg",
        columns=len(guidance_images),
        tile_size=resolution,
    )
    manifest["results"].append(str(grid_path))

    print("Running DIY sampling loop...")
    diy_image = diy_text_to_image(
        pipe=pipe,
        prompt=config.lab1.diy_prompt,
        negative_prompt=config.inference.negative_prompt,
        resolution=resolution,
        steps=config.inference.num_inference_steps,
        guidance_scale=8.0,
        seed=config.project.seed,
    )
    diy_path = output_dir / "diy_text2img.png"
    diy_image.save(diy_path)
    manifest["results"].append(str(diy_path))
    del pipe
    _clear_memory()

    init_image = _prepare_init_image(config, resolution)
    init_path = output_dir / "input_image.png"
    init_image.save(init_path)

    print("Loading Img2Img pipeline...")
    img_pipe = load_pipeline(StableDiffusionImg2ImgPipeline, config.models.base_id, config)
    strengths = (0.25, 0.55, 0.85)
    img2img_images = [init_image]
    img2img_labels = ["Input"]
    for strength in strengths:
        image = img_pipe(
            prompt=config.lab1.img2img_prompt,
            negative_prompt=config.inference.negative_prompt,
            image=init_image,
            strength=strength,
            guidance_scale=config.inference.guidance_scale,
            num_inference_steps=config.inference.num_inference_steps,
            generator=_generator(config.project.seed),
        ).images[0]
        path = output_dir / f"img2img_strength_{strength:.2f}.png"
        image.save(path)
        img2img_images.append(image)
        img2img_labels.append(f"strength={strength:.2f}")
        manifest["results"].append(str(path))
    grid_path = save_labeled_grid(
        img2img_images,
        img2img_labels,
        output_dir / "img2img_comparison.jpg",
        columns=4,
        tile_size=resolution,
    )
    manifest["results"].append(str(grid_path))
    del img_pipe
    _clear_memory()

    print("Loading Inpainting pipeline...")
    mask = _build_mask(resolution)
    mask_path = output_dir / "inpaint_mask.png"
    mask.save(mask_path)
    inpaint_pipe = load_pipeline(
        StableDiffusionInpaintPipeline,
        config.models.inpaint_id,
        config,
        variant="fp16",
        cache_dir=config.root / ".model_cache",
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    inpainted = inpaint_pipe(
        prompt=config.lab1.inpaint_prompt,
        negative_prompt=config.inference.negative_prompt,
        image=init_image,
        mask_image=mask,
        guidance_scale=8.0,
        num_inference_steps=config.inference.num_inference_steps,
        generator=_generator(config.project.seed),
    ).images[0]
    inpaint_path = output_dir / "inpainting_result.png"
    inpainted.save(inpaint_path)
    save_labeled_grid(
        [init_image, mask.convert("RGB"), inpainted],
        ["Input", "White area is replaced", "Inpainting result"],
        output_dir / "inpainting_comparison.jpg",
        columns=3,
        tile_size=resolution,
    )
    manifest["results"].append(str(inpaint_path))
    del inpaint_pipe
    _clear_memory()

    if with_depth:
        print("Loading Depth2Img pipeline...")
        depth_pipe = load_pipeline(
            StableDiffusionDepth2ImgPipeline,
            config.models.depth_id,
            config,
        )
        depth_image = depth_pipe(
            prompt=config.lab1.depth_prompt,
            negative_prompt=config.inference.negative_prompt,
            image=init_image,
            strength=0.75,
            guidance_scale=config.inference.guidance_scale,
            num_inference_steps=config.inference.num_inference_steps,
            generator=_generator(config.project.seed),
        ).images[0]
        depth_path = output_dir / "depth2img_result.png"
        depth_image.save(depth_path)
        save_labeled_grid(
            [init_image, depth_image],
            ["Input", "Depth2Img result"],
            output_dir / "depth2img_comparison.jpg",
            columns=2,
            tile_size=resolution,
        )
        manifest["results"].append(str(depth_path))
        del depth_pipe
        _clear_memory()

    manifest["torch"] = torch.__version__
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Lab 1 results: {output_dir}")
    return output_dir
