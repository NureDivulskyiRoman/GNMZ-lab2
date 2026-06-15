from __future__ import annotations

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sd_lab.config import load_config
from sd_lab.training import build_training_command


class TrainingCommandTests(unittest.TestCase):
    def test_command_contains_required_arguments(self) -> None:
        config = load_config(ROOT / "config.toml")
        command = build_training_command(config, ROOT / "fake_train_script.py")
        command_text = " ".join(command)
        self.assertIn("--instance_prompt a photo of sks dog", command_text)
        self.assertIn("--rank 4", command_text)
        self.assertIn("--max_train_steps 200", command_text)
        self.assertIn("--pre_compute_text_embeddings", command)


if __name__ == "__main__":
    unittest.main()
