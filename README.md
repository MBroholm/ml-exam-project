# Plant disease classification

This project trains a CNN on the 23 class folders in the Kaggle dataset
`karagwaanntreasure/plant-disease-detection`.

## Dataset and splits

Images are downloaded under `data/downloaded/Dataset/`. The project creates
reproducible, shuffled splits within each class: approximately 70% training,
15% validation, and 15% test (rounded to whole images per class).

Images are copied into `data/prepared/plant-disease-detection/train/`,
`validation/`, and `test/` on the first run. Later runs reuse these folders.
After all copies finish successfully, the original downloaded `Dataset/` folder
is deleted to reclaim space. Later runs skip downloading while the prepared
split exists. No symbolic links or manifest are required.
Only training images are augmented.

To regenerate the split after changing the dataset, seed, or fractions, delete
`data/prepared/plant-disease-detection/` before running again. Also delete this
folder if copying was interrupted. Originals are kept if copying fails; if they
were already deleted after a successful split, they will be downloaded again.
Splitting is by file; related images or duplicate contents are not grouped.

## Training

From the repository root:

```bash
uv run python -m training.train
```

or detached:

```bash
nohup uv run python -m training.train > training.log 2>&1 < /dev/null &
```

Each run prompts for a note. Notes and per-epoch metrics are saved under
`artifacts/runs/<run-id>/`. Models are selected using validation loss and saved
under `artifacts/models/plant-disease-detection/`, with resolution and color mode
in the filename. The default input is currently 224×224 RGB.

After tuning, evaluate the saved model on the held-out test set:

```bash
uv run python -m training.train --evaluate-test
```

Split fractions and the seed can be changed in `training/train.py`. When changing
the split, use a fresh model path so a previously trained model is not selected
using data it may already have seen.
