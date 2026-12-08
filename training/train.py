from pathlib import Path

import kagglehub

PROJECT_ROOT = Path(__file__).parent.parent
    
download_path = Path(
    kagglehub.dataset_download(
        "feyzazkefe/trashnet",
        output_dir=str(PROJECT_ROOT / "data" / "trashnet"),
        force_download=False,
    )
)

print("Path to dataset files:", download_path)
