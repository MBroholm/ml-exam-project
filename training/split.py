from pathlib import Path

from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def create_test_split(
    dataset_path: Path, splits_root: Path, seed: int = 42
) -> tuple[Path, Path]:
    images = sorted(
        path
        for path in dataset_path.glob("*/*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images found in dataset: {dataset_path}")

    labels = [image.parent.name for image in images]
    train_val_images, test_images, train_val_labels, test_labels = train_test_split(
        images,
        labels,
        test_size=0.15,
        stratify=labels,
        random_state=seed,
    )

    split_root = splits_root / f"seed-{seed}"
    for subset, subset_images, subset_labels in (
        ("train_val", train_val_images, train_val_labels),
        ("test", test_images, test_labels),
    ):
        for image, label in zip(subset_images, subset_labels):
            link = split_root / subset / label / image.name
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                if link.resolve() != image.resolve():
                    raise FileExistsError(
                        f"Split link points to a different image: {link}"
                    )
            elif link.exists():
                raise FileExistsError(
                    f"Split path already exists and is not a symlink: {link}"
                )
            else:
                link.symlink_to(image.resolve())

    return split_root / "train_val", split_root / "test"
