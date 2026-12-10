from pathlib import Path

import kagglehub


def download_dataset():

    PROJECT_ROOT = Path(__file__).parent.parent

    download_path = Path(
        kagglehub.dataset_download(
            "karagwaanntreasure/plant-disease-detection",
            output_dir=str(PROJECT_ROOT / "data" / "downloaded"),
            # The original images are removed after a successful split. Refresh
            # the download if only Kaggle's completion metadata remains.
            force_download=not (PROJECT_ROOT / "data" / "downloaded" / "Dataset").exists(),
        )
    )

    print("Downloaded to:", download_path)

    return download_path

if __name__ == "__main__":
    download_dataset()
