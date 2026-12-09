from pathlib import Path

import kagglehub


def download_dataset():

    PROJECT_ROOT = Path(__file__).parent.parent

    download_path = Path(
        kagglehub.dataset_download(
            "feyzazkefe/trashnet",
            output_dir=str(PROJECT_ROOT / "data" / "downloaded" / "trashnet"),
            force_download=False,
        )
    )

    print("Downloaded to:", download_path)

    return download_path / "dataset-resized" # adjust to match the downloaded dataset structure
