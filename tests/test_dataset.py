from __future__ import annotations

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sd_lab.config import load_config
from sd_lab.dataset import validate_dataset


class DatasetTests(unittest.TestCase):
    def test_dataset_is_consistent(self) -> None:
        config = load_config(ROOT / "config.toml")
        report = validate_dataset(config)
        self.assertTrue(report.ok)
        self.assertEqual(report.image_count, 20)
        self.assertEqual(report.metadata_count, 20)


if __name__ == "__main__":
    unittest.main()
