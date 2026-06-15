from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import AppConfig, load_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sd-lab",
        description="Stable Diffusion pipelines and DreamBooth LoRA project",
    )
    parser.add_argument(
        "--config",
        default="config.toml",
        help="Path to config.toml (default: config.toml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Check Python, packages, token and GPU")
    doctor.add_argument("--json", action="store_true", help="Print machine-readable JSON")

    dataset = sub.add_parser("validate-data", help="Validate images and metadata")
    dataset.add_argument("--preview", action="store_true", help="Create an image preview grid")

    lab1 = sub.add_parser("lab1", help="Run Stable Diffusion pipeline experiments")
    lab1.add_argument("--with-depth", action="store_true", help="Also run Depth2Img")
    lab1.add_argument("--resolution", type=int, help="Override square image resolution")

    baseline = sub.add_parser("baseline", help="Generate base model images before LoRA")
    baseline.add_argument("--resolution", type=int, help="Override square image resolution")

    train = sub.add_parser("train", help="Train DreamBooth LoRA")
    train.add_argument("--dry-run", action="store_true", help="Print command without training")

    infer = sub.add_parser("infer", help="Generate images with trained LoRA")
    infer.add_argument("--resolution", type=int, help="Override square image resolution")

    sub.add_parser("package", help="Zip outputs, reports and notebooks")

    all_command = sub.add_parser("all", help="Run validation, Lab 1, baseline, training and LoRA")
    all_command.add_argument("--with-depth", action="store_true")
    all_command.add_argument("--resolution", type=int)
    return parser


def _load(path: str) -> AppConfig:
    return load_config(Path(path))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = _load(args.config)
        if args.command == "doctor":
            from .runtime import print_doctor

            return print_doctor(config.root, args.json)
        if args.command == "validate-data":
            from .dataset import print_dataset_report

            return print_dataset_report(config, args.preview)
        if args.command == "lab1":
            from .generation import run_lab1

            run_lab1(config, args.with_depth, args.resolution)
            return 0
        if args.command == "baseline":
            from .inference import run_baseline

            run_baseline(config, args.resolution)
            return 0
        if args.command == "train":
            from .training import run_training

            return run_training(config, args.dry_run)
        if args.command == "infer":
            from .inference import run_lora_inference

            run_lora_inference(config, args.resolution)
            return 0
        if args.command == "package":
            from .package import package_results

            package_results(config)
            return 0
        if args.command == "all":
            from .dataset import print_dataset_report
            from .generation import run_lab1
            from .inference import run_baseline, run_lora_inference
            from .package import package_results
            from .training import run_training

            if print_dataset_report(config, create_grid=True) != 0:
                return 1
            run_lab1(config, args.with_depth, args.resolution)
            run_baseline(config, args.resolution)
            run_training(config)
            run_lora_inference(config, args.resolution)
            package_results(config)
            return 0
        raise RuntimeError(f"Unknown command: {args.command}")
    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
