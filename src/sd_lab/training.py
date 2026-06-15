from __future__ import annotations

import importlib.util
from pathlib import Path
import shlex
import subprocess
import sys
import urllib.request

from .config import AppConfig
from .dataset import validate_dataset
from .runtime import ensure_hf_token, gpu_info, require_ml_stack


SCRIPT_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/"
    "{version}/examples/dreambooth/train_dreambooth_lora.py"
)


def training_script_path(config: AppConfig) -> Path:
    return (
        config.root
        / "tools"
        / f"diffusers-{config.training.script_version}"
        / "train_dreambooth_lora.py"
    )


def ensure_training_script(config: AppConfig) -> Path:
    path = training_script_path(config)
    if path.is_file() and path.stat().st_size > 10_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = SCRIPT_URL.format(version=config.training.script_version)
    print(f"Downloading official training script:\n  {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Could not download train_dreambooth_lora.py. "
            "Enable Internet in Kaggle or download the script manually."
        ) from exc
    if len(content) < 10_000:
        raise RuntimeError("Downloaded training script is unexpectedly small")
    path.write_bytes(content)
    return path


def build_training_command(config: AppConfig, script_path: Path | None = None) -> list[str]:
    script = script_path or training_script_path(config)
    train = config.training
    command = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        "1",
        "--mixed_precision",
        train.mixed_precision,
        str(script),
        "--pretrained_model_name_or_path",
        config.models.base_id,
        "--instance_data_dir",
        str(config.dataset.path),
        "--output_dir",
        str(config.lora_output_dir),
        "--instance_prompt",
        config.dataset.instance_prompt,
        "--validation_prompt",
        config.dataset.validation_prompt,
        "--num_validation_images",
        str(train.num_validation_images),
        "--validation_epochs",
        str(train.validation_epochs),
        "--resolution",
        str(train.resolution),
        "--train_batch_size",
        str(train.train_batch_size),
        "--gradient_accumulation_steps",
        str(train.gradient_accumulation_steps),
        "--learning_rate",
        str(train.learning_rate),
        "--lr_scheduler",
        "constant",
        "--lr_warmup_steps",
        "0",
        "--max_train_steps",
        str(train.max_train_steps),
        "--checkpointing_steps",
        str(train.checkpointing_steps),
        "--checkpoints_total_limit",
        str(train.checkpoints_total_limit),
        "--seed",
        str(config.project.seed),
        "--rank",
        str(train.lora_rank),
        "--report_to",
        "tensorboard",
        "--center_crop",
    ]
    if train.gradient_checkpointing:
        command.append("--gradient_checkpointing")
    if train.pre_compute_text_embeddings:
        command.append("--pre_compute_text_embeddings")
    if train.use_8bit_adam:
        command.append("--use_8bit_adam")
    if train.enable_xformers:
        command.append("--enable_xformers_memory_efficient_attention")
    if train.allow_tf32:
        command.append("--allow_tf32")
    if train.with_prior_preservation:
        command.extend(
            [
                "--with_prior_preservation",
                "--class_data_dir",
                str(config.class_images_dir),
                "--class_prompt",
                config.dataset.class_prompt,
                "--num_class_images",
                str(train.num_class_images),
                "--prior_loss_weight",
                str(train.prior_loss_weight),
            ]
        )
    return command


def printable_command(command: list[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def run_training(config: AppConfig, dry_run: bool = False) -> int:
    report = validate_dataset(config)
    if not report.ok:
        raise RuntimeError("Dataset validation failed. Run validate-data for details.")
    if report.image_count < 5:
        raise RuntimeError("At least 5 images are required; 10-20 are recommended.")

    command = build_training_command(config)
    if dry_run:
        print(printable_command(command))
        return 0

    require_ml_stack()
    ensure_hf_token()
    gpu = gpu_info()
    if not gpu["available"]:
        raise RuntimeError("CUDA GPU is required for DreamBooth LoRA training.")
    if float(gpu["memory_gb"]) < 8:
        raise RuntimeError(
            f"Only {gpu['memory_gb']} GB VRAM detected. Use Kaggle T4 (16 GB) for training."
        )
    if config.training.use_8bit_adam and importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError("use_8bit_adam=true, but bitsandbytes is not installed")
    if config.training.enable_xformers and importlib.util.find_spec("xformers") is None:
        raise RuntimeError("enable_xformers=true, but xformers is not installed")

    script = ensure_training_script(config)
    command = build_training_command(config, script)
    config.lora_output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.project.output_dir / "training.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Training command:")
    print(printable_command(command))
    print(f"Live log: {log_path}")

    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=config.root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(f"Training failed with exit code {return_code}. See {log_path}")
    print(f"Training completed: {config.lora_output_dir}")
    return 0
