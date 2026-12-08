from pathlib import Path

import kagglehub


def download_dataset():

    PROJECT_ROOT = Path(__file__).parent.parent
    
    download_path = Path(
        kagglehub.dataset_download(
            "feyzazkefe/trashnet",
            output_dir=str(PROJECT_ROOT / "data" / "trashnet"),
            force_download=False,
        )
    )

    print("Dataset files downloaded to:", download_path, "\n")

    return download_path
