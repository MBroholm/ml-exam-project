import tempfile
import unittest
from pathlib import Path

from training.split import split_dataset


class SplitTests(unittest.TestCase):
    def test_disjoint_complete_stratified_and_repeatable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            for name in ("healthy", "diseased"):
                folder = source / name
                folder.mkdir(parents=True)
                for index in range(20):
                    (folder / f"{index}.jpg").write_bytes(b"image")
            splits = split_dataset(source, root / "splits")
            memberships = []
            for split, expected in zip(splits, (14, 3, 3)):
                for name in ("healthy", "diseased"):
                    self.assertEqual(len(list((split / name).iterdir())), expected)
                memberships.append(
                    {str(p.relative_to(split)) for p in split.glob("*/*")}
                )
                self.assertTrue(all(not p.is_symlink() for p in split.glob("*/*")))
                self.assertTrue(
                    all(p.read_bytes() == b"image" for p in split.glob("*/*"))
                )
            self.assertEqual(len(set.union(*memberships)), 40)
            for i in range(3):
                for j in range(i):
                    self.assertFalse(memberships[i] & memberships[j])
            with self.assertRaises(FileExistsError):
                split_dataset(source, root / "splits")
            repeated = split_dataset(source, root / "another-split")
            for split, membership in zip(repeated, memberships):
                self.assertEqual(
                    {str(p.relative_to(split)) for p in split.glob("*/*")}, membership
                )

    def test_rejects_invalid_fractions(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                split_dataset(
                    Path(temporary),
                    Path(temporary) / "splits",
                    validation_fraction=0.6,
                    test_fraction=0.5,
                )
