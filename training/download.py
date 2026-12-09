from pathlib import Path

import kagglehub


def download_dataset():

    PROJECT_ROOT = Path(__file__).parent.parent

    download_path = Path(
        kagglehub.dataset_download(
            "sartajbhuvaji/brain-tumor-classification-mri",
            output_dir=str(PROJECT_ROOT / "data" / "downloaded"),
            force_download=False,
        )
    )

    print("Downloaded to:", download_path)

    return download_path
