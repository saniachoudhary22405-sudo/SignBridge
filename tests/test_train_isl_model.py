from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.train_isl_model import find_split_directory


class FindSplitDirectoryTests(unittest.TestCase):
    def test_finds_named_splits_below_extracted_dataset_root(self) -> None:
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir) / "Dataset"
            training = root / "Training (A-Z)"
            testing = root / "Testing (A-Z)"
            training.mkdir(parents=True)
            testing.mkdir()

            self.assertEqual(find_split_directory(root, "training"), training)
            self.assertEqual(find_split_directory(root, "testing"), testing)

    def test_rejects_ambiguous_split_directories(self) -> None:
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            (root / "Training A").mkdir()
            (root / "Training B").mkdir()

            with self.assertRaisesRegex(ValueError, "found 2"):
                find_split_directory(root, "training")


if __name__ == "__main__":
    unittest.main()
