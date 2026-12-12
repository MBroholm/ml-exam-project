import tempfile
import unittest
from pathlib import Path

from training.prepare import prepare_dataset


class PrepareTests(unittest.TestCase):
    def test_disjoint_complete_stratified_and_repeatable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            for name in ("healthy", "diseased"):
                folder = source / name
                folder.mkdir(parents=True)
                for index in range(20):
                    (folder / f"{index}.jpg").write_bytes(f"{name}-{index}".encode())
            splits = prepare_dataset(source, root / "splits")
            memberships = []
            for split, expected in zip(splits, (14, 3, 3)):
                for name in ("healthy", "diseased"):
                    self.assertEqual(len(list((split / name).iterdir())), expected)
                memberships.append(
                    {str(p.relative_to(split)) for p in split.glob("*/*")}
                )
                self.assertTrue(all(not p.is_symlink() for p in split.glob("*/*")))
                self.assertTrue(
                    all(p.read_bytes() for p in split.glob("*/*"))
                )
            self.assertEqual(len(set.union(*memberships)), 40)
            for i in range(3):
                for j in range(i):
                    self.assertFalse(memberships[i] & memberships[j])
            with self.assertRaises(FileExistsError):
                prepare_dataset(source, root / "splits")
            repeated = prepare_dataset(source, root / "another-split")
            for split, membership in zip(repeated, memberships):
                self.assertEqual(
                    {str(p.relative_to(split)) for p in split.glob("*/*")}, membership
                )

    def test_duplicates_removed_before_split_and_conflicting_labels_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            folder = source / "a"
            folder.mkdir(parents=True)
            for i in range(20):
                (folder / f"{i:02}.jpg").write_bytes(str(i).encode())
            (folder / "duplicate.png").write_bytes(b"0")
            splits = prepare_dataset(source, root / "splits")
            files = [p for split in splits for p in split.glob("*/*")]
            self.assertEqual(len(files), 20)
            self.assertEqual(len({p.read_bytes() for p in files}), 20)
            other = source / "b"
            other.mkdir()
            (other / "conflict.jpg").write_bytes(b"0")
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                prepare_dataset(source, root / "conflict-splits")
            self.assertFalse((root / "conflict-splits").exists())

    def test_rejects_invalid_fractions(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                prepare_dataset(
                    Path(temporary),
                    Path(temporary) / "splits",
                    validation_fraction=0.6,
                    test_fraction=0.5,
                )
