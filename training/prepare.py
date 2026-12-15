"""Prepare unique images and create train, validation, and test splits."""

import hashlib
import random
import shutil
from pathlib import Path

random_seed = 42
validation_split = 0.15
test_split = 0.15


def find_unique_images(source: Path) -> tuple[dict[Path, list[Path]], int]:
    """Return unique images by class and reject identical files with different labels."""
    classes = {}
    seen = {}
    duplicates = 0
    for class_dir in sorted(source.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        images = []
        for image in sorted(class_dir.iterdir()):
            if not image.is_file() or image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with image.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").digest()
            if digest in seen:
                previous = seen[digest]
                if previous.parent.name != class_dir.name:
                    raise ValueError(f"Identical images have conflicting labels: {previous} and {image}")
                duplicates += 1
                continue
            seen[digest] = image
            images.append(image)
        classes[class_dir] = images
    return classes, duplicates



def split_dataset(
    classes: dict[Path, list[Path]],
    destination: Path,
    seed: int = random_seed,
    validation_fraction: float = validation_split,
    test_fraction: float = test_split,
) -> tuple[Path, Path, Path]:
    """Copy unique images into reproducible, class-stratified splits."""
    rng = random.Random(seed)
    # Refuse to mix a new split with files left over from an older split.
    destination.mkdir(parents=True, exist_ok=False)

    for class_dir, class_images in classes.items():
        images = class_images.copy()
        rng.shuffle(images)

        # Apply the same proportions to each class, rounding down to whole images.
        train_end = int(len(images) * (1 - validation_fraction - test_fraction))
        validation_end = int(len(images) * (1 - test_fraction))
        splits = {
            "train": images[:train_end],
            "validation": images[train_end:validation_end],
            "test": images[validation_end:],
        }

        for split_name, files in splits.items():
            folder = destination / split_name / class_dir.name
            folder.mkdir(parents=True)
            for image in files:
                shutil.copy2(image, folder / image.name)

    return (
        destination / "train",
        destination / "validation",
        destination / "test",
    )


def prepare_dataset(
    source: Path,
    destination: Path,
    seed: int = random_seed,
    validation_fraction: float = validation_split,
    test_fraction: float = test_split,
) -> tuple[Path, Path, Path]:
    """Filter exact duplicates, then create the three splits."""
    # Validate before scanning or creating a destination.
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError("Split fractions must be positive and leave room for training.")
    classes, duplicates = find_unique_images(source)
    print(f"Excluded {duplicates} byte-identical duplicate images before splitting.")
    return split_dataset(classes, destination, seed, validation_fraction, test_fraction)

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent
    source_dir = PROJECT_ROOT / "data" / "downloaded" / "Dataset"
    destination_dir = PROJECT_ROOT / "data" / "split" / "plant-disease-detection"
    prepare_dataset(source_dir, destination_dir)
