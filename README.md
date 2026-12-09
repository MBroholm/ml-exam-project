# Running training

From the repository root, run:

```bash
uv run python -m training.train
```

The downloaded dataset is stored under `data/downloaded/trashnet/`. Training
creates a stratified 15% test holdout using symlinks under `data/splits/seed-42/`.
Keras splits the remaining images into training and validation sets; augmentation
is applied only to training images. Models are selected by validation loss, and
per-epoch metrics are written to a unique `artifacts/runs/<run-id>/history.csv`.
Each training run prompts for a short note describing its changes, saved as
`artifacts/runs/<run-id>/run-note.txt`.

After model tuning is complete, evaluate the saved model on the held-out test set
once:

```bash
uv run python -m training.train --evaluate-test
```
