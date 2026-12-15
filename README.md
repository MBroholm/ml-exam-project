# Plant disease classification

This project trains a CNN on the 23 class folders in the Kaggle dataset
`karagwaanntreasure/plant-disease-detection`.

## Dataset and splits

Images are downloaded under `data/downloaded/Dataset/`. The project creates
reproducible, shuffled splits within each class: approximately 70% training,
15% validation, and 15% test (rounded to whole images per class).

Images are copied into `data/split/plant-disease-detection/train/`,
`validation/`, and `test/` on the first run. Later runs reuse these folders.
After all copies finish successfully, the original downloaded `Dataset/` folder
is deleted to reclaim space. Later runs skip downloading while the prepared
split exists. No symbolic links or manifest are required.
Only training images are augmented.

To regenerate the split after changing the dataset, seed, or fractions, delete
`data/split/plant-disease-detection/` before running again. Also delete this
folder if copying was interrupted. Originals are kept if copying fails; if they
were already deleted after a successful split, they will be downloaded again.
Before splitting, byte-identical images are identified by SHA-256 and only the
first sorted file is retained. Conflicting labels for identical files stop the
split for investigation. The original files are not changed by deduplication.
Visually similar images and re-encoded copies may still cross splits. Existing
splits are not automatically regenerated; remove the prepared split and move
the old model aside before retraining on a fresh split.

## Training

From the repository root:

```bash
uv run python -m training.train
```

To run detached:

```bash
nohup uv run python -m training.train --run-note "Describe this run" > training.log 2>&1 < /dev/null &
```

Training uses a learning rate of 0.001. Early stopping ends training after eight
epochs without an improvement in validation loss and restores the best weights.

Pass `--run-note "your note"` to provide a note without a prompt. If omitted,
training prompts for one. Notes, per-epoch metrics, and accuracy and loss plots are saved under
`artifacts/runs/<run-id>/`. Models are selected using validation loss and saved
under `artifacts/models/plant-disease-detection/`, with resolution and color mode
in the filename. The default input is currently 160×160 RGB.

After tuning, evaluate the saved model on the held-out test set:

```bash
uv run python -m training.train --evaluate-test
```

The evaluation also prints a confusion matrix and its class order. Rows are
actual classes and columns are predicted classes.

The split fractions and `random_seed` are configured in `training/prepare.py`.
The data seed determines the split when it is first created. `random_seed` is
configured separately in `training/train.py` and controls model initialization
and training data shuffling and augmentation. Changing the training seed does not
regenerate the split. When changing the split, use a fresh model path so a previously trained model is not
selected using data it may already have seen.

## Web interface

Start the local interface from the repository root:

```bash
uv run streamlit run app.py
```

Upload a JPEG or PNG leaf image and select **Classify** to see the top three
predictions. The app expects the 160×160 RGB model at
`artifacts/models/plant-disease-detection/model-160x160-rgb.keras`.

Training saves the class names in model output order beside each newly saved
model. For an existing model without a class file, the app uses the sorted class
folders in `data/split/plant-disease-detection/train/`; these must be the same
folders used to train that model. Keep the class file with the model when moving
it. Restart the app after replacing a model. Predictions are not diagnoses.
