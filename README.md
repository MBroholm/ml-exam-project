# Brain tumor MRI classification

This project trains a CNN to classify MRI images into the dataset's four
folders: `glioma_tumor`, `meningioma_tumor`, `no_tumor`, and `pituitary_tumor`.
It is a learning project, not a medical diagnostic tool.

## Dataset and splits

The Kaggle dataset
[`sartajbhuvaji/brain-tumor-classification-mri`](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)
is downloaded under `data/downloaded/`. It provides `Training/` and `Testing/`
folders, each containing one subfolder per class.

The provided `Testing/` folder is kept as the final test set; the project does
not create another test split. Keras reserves 15% of the provided `Training/`
images for validation. Only training images are augmented.

## Training

From the repository root, run:

```bash
uv run python -m training.train
```

Each run prompts for a note describing what changed. The note and per-epoch
metrics are saved to `artifacts/runs/<run-id>/run-note.txt` and
`artifacts/runs/<run-id>/history.csv`. Models are selected using validation loss.

After tuning is complete, evaluate the saved model on the provided test set once:

```bash
uv run python -m training.train --evaluate-test
```
