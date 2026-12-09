import tempfile
import unittest
from collections import Counter
from pathlib import Path

from training.split import create_test_split


class TestSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temporary_directory.name) / "dataset"
        self.splits_root = Path(self.temporary_directory.name) / "splits"
        for label in ("cardboard", "glass"):
            class_directory = self.dataset_path / label
            class_directory.mkdir(parents=True)
            for index in range(20):
                (class_directory / f"{index}.jpg").touch()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_test_set_is_stratified_and_source_images_are_untouched(self) -> None:
        train_val_path, test_path = create_test_split(
            self.dataset_path, self.splits_root
        )

        self.assertEqual(len(list(train_val_path.glob("*/*.jpg"))), 34)
        self.assertEqual(len(list(test_path.glob("*/*.jpg"))), 6)
        self.assertEqual(
            Counter(path.parent.name for path in test_path.glob("*/*.jpg")),
            {"cardboard": 3, "glass": 3},
        )
        self.assertTrue(all(path.is_symlink() for path in test_path.glob("*/*.jpg")))
        self.assertEqual(len(list(self.dataset_path.glob("*/*.jpg"))), 40)
        self.assertFalse(
            {path.resolve() for path in train_val_path.glob("*/*.jpg")}
            & {path.resolve() for path in test_path.glob("*/*.jpg")}
        )

    def test_split_is_reproducible_and_can_be_reused(self) -> None:
        first = create_test_split(self.dataset_path, self.splits_root, seed=17)
        second = create_test_split(self.dataset_path, self.splits_root, seed=17)

        self.assertEqual(first, second)
        self.assertEqual(
            {path.resolve() for path in first[1].glob("*/*.jpg")},
            {path.resolve() for path in second[1].glob("*/*.jpg")},
        )


if __name__ == "__main__":
    unittest.main()
