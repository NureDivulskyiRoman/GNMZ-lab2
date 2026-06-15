from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .config import AppConfig


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class DatasetReport:
    image_count: int
    metadata_count: int
    corrupt_files: tuple[str, ...]
    prompt_mismatches: tuple[str, ...]
    dimensions: tuple[tuple[int, int], ...]

    @property
    def ok(self) -> bool:
        return self.image_count > 0 and not self.corrupt_files and not self.prompt_mismatches


def image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_dataset(config: AppConfig) -> DatasetReport:
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Pillow is required for dataset validation") from exc

    paths = image_paths(config.dataset.path)
    corrupt: list[str] = []
    dimensions: set[tuple[int, int]] = set()
    for path in paths:
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                image.verify()
            with Image.open(path) as image:
                dimensions.add(image.size)
        except Exception as exc:
            corrupt.append(f"{path.name}: {exc}")

    metadata_count = 0
    mismatches: list[str] = []
    if config.dataset.metadata_path.is_file():
        for line_number, raw_line in enumerate(
            config.dataset.metadata_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not raw_line.strip():
                continue
            metadata_count += 1
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                mismatches.append(f"metadata line {line_number}: {exc}")
                continue
            if item.get("text") != config.dataset.instance_prompt:
                mismatches.append(
                    f"metadata line {line_number}: expected '{config.dataset.instance_prompt}'"
                )
            file_name = item.get("file_name")
            if not file_name or not (config.root / file_name).is_file():
                mismatches.append(f"metadata line {line_number}: missing file '{file_name}'")

    return DatasetReport(
        image_count=len(paths),
        metadata_count=metadata_count,
        corrupt_files=tuple(corrupt),
        prompt_mismatches=tuple(mismatches),
        dimensions=tuple(sorted(dimensions)),
    )


def create_preview(config: AppConfig, output_path: Path, limit: int = 8) -> Path:
    from PIL import Image, ImageDraw, ImageOps

    paths = image_paths(config.dataset.path)[:limit]
    if not paths:
        raise RuntimeError(f"No images found in {config.dataset.path}")

    thumb = 256
    label = 28
    cols = min(4, len(paths))
    rows = (len(paths) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + label)), "white")
    draw = ImageDraw.Draw(canvas)

    for index, path in enumerate(paths):
        with Image.open(path) as image:
            tile = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (thumb, thumb))
        x = (index % cols) * thumb
        y = (index // cols) * (thumb + label)
        canvas.paste(tile, (x, y))
        draw.text((x + 6, y + thumb + 6), path.name, fill="black")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)
    return output_path


def print_dataset_report(config: AppConfig, create_grid: bool = False) -> int:
    report = validate_dataset(config)
    print(f"Dataset: {config.dataset.path}")
    print(f"Images: {report.image_count} (expected {config.dataset.expected_images})")
    print(f"Metadata rows: {report.metadata_count}")
    print(f"Image dimensions: {', '.join(f'{w}x{h}' for w, h in report.dimensions)}")
    print(f"Instance prompt: {config.dataset.instance_prompt}")
    if report.corrupt_files:
        print("Corrupt files:")
        for item in report.corrupt_files:
            print(f"  - {item}")
    if report.prompt_mismatches:
        print("Metadata problems:")
        for item in report.prompt_mismatches:
            print(f"  - {item}")
    if report.image_count != config.dataset.expected_images:
        print("WARNING: image count differs from config.")
    if create_grid:
        path = create_preview(config, config.project.output_dir / "dataset_preview.jpg")
        print(f"Preview: {path}")
    print(f"Status: {'OK' if report.ok else 'FAILED'}")
    return 0 if report.ok else 1
