from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sd_lab.config import load_config


class ConfigTests(unittest.TestCase):
    def test_project_config_loads(self) -> None:
        config = load_config(ROOT / "config.toml")
        self.assertEqual(config.dataset.instance_prompt, "a photo of sks dog")
        self.assertEqual(config.training.lora_rank, 4)
        self.assertTrue(config.dataset.path.is_absolute())

    def test_invalid_resolution_is_rejected(self) -> None:
        text = (ROOT / "config.toml").read_text(encoding="utf-8")
        text = text.replace("width = 512", "width = 511", 1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
