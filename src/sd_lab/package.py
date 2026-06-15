from __future__ import annotations

from datetime import datetime
from pathlib import Path
import zipfile

from .config import AppConfig


def package_results(config: AppConfig) -> Path:
    config.project.artifacts_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = config.project.artifacts_dir / f"stable_diffusion_lab_{timestamp}.zip"

    candidates = [
        config.project.output_dir,
        config.root / "notebooks",
        config.root / "docs",
        config.config_path,
        config.root / "README.md",
        config.root / "GUIDE_RU.md",
    ]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for candidate in candidates:
            if not candidate.exists():
                continue
            if candidate.is_file():
                bundle.write(candidate, candidate.relative_to(config.root))
                continue
            for path in candidate.rglob("*"):
                if path.is_file():
                    bundle.write(path, path.relative_to(config.root))

    print(f"Artifact: {archive}")
    return archive
