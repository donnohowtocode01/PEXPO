# PEXPO: Brain MRI Classification with a CNN

PEXPO is a student machine-learning project built with Python, TensorFlow
and Keras. It trains a Convolutional Neural Network (CNN) to sort brain MRI
images into the two folder classes of a public dataset: `no` and `yes`. It
also compares the CNN with a transfer-learning model (MobileNetV2) and
includes a small Streamlit demo.

> **Medical disclaimer:** PEXPO is an educational project. It is not
> clinically validated and must not be used to diagnose or rule out a
> tumour, make treatment decisions, or replace a radiologist.

## 1. What the project does

1. Splits the images into train / validation / test sets (random, stratified,
   fixed seed).
2. Resizes images to 224 x 224 and scales pixel values to 0-1.
3. Augments **only the training images** (small rotation, zoom, brightness,
   horizontal flip).
4. Trains a baseline CNN and a MobileNetV2 transfer model.
5. Evaluates on the held-out test set: confusion matrix, ROC curve,
   sensitivity / specificity, confidence intervals, list of mistakes.
6. Runs 5-fold cross-validation, because one split of a small dataset can
   be misleading.
7. Predicts a single image from the command line or a Streamlit app.
8. Optionally draws a Grad-CAM heatmap.

This is **classification**, not tumour localisation or segmentation. It does
not outline a tumour or say where it is.

## 2. Project structure

```text
pexpo/
|-- data/                    # you create this (see section 4)
|   |-- raw/{no,yes}/        # original images
|   |-- train/ val/ test/    # created by make_split.py
|-- models/                  # saved models and class mapping
|-- outputs/                 # graphs, CSV files
|
|-- config.py                # shared settings (paths, image size, seed)
|-- preprocess.py            # one preprocessing function for all scripts
|-- data.py                  # data generators, class weights
|-- model.py                 # baseline CNN and MobileNetV2 model
|-- make_split.py            # build train / val / test folders
|-- train.py                 # train the baseline CNN
|-- train_transfer.py        # train the MobileNetV2 model
|-- evaluate.py              # test-set evaluation
|-- cross_validate.py        # 5-fold cross-validation
|-- predict.py               # predict one image
|-- plot_history.py          # training curves
|-- gradcam.py               # optional heatmap
|-- app.py                   # Streamlit demo
|-- requirements.txt
`-- README.md
```

## 3. Installation

Use Python 3.10, 3.11 or 3.12 in a virtual environment.

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The code was tested with TensorFlow 2.22 / Keras 3.16 on Python 3.12. If
TensorFlow fails to install, see https://www.tensorflow.org/install

## 4. Dataset and split

PEXPO works with a two-folder image dataset such as the Kaggle
[Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
(about 250 images). It does not come with a train/test split, so create one:

1. Put the images here (folder names are the labels):

   ```text
   data/raw/no/...
   data/raw/yes/...
   ```

2. Run:

   ```bash
   python make_split.py
   ```

   This copies the images into `data/train`, `data/val` and `data/test`
   (70 / 15 / 15 by default). The split is random and stratified (each part
   keeps the same no/yes ratio) with a fixed seed, so it is repeatable.
   Exact duplicate files are detected by SHA-256; duplicates are removed
   before splitting, and copies appearing under different class labels are
   excluded.

**Leakage warning.** The split is done per image. If the dataset contains
several slices from one patient, or near-duplicate images, the same patient
can end up in both train and test, which makes the results look better than
they really are. Split by patient if patient IDs are available.

Keras sorts class names alphabetically, so `no` is class 0 and `yes` is
class 1. The mapping is saved to `models/class_indices.json` and reused by
every script.

## 5. Run the project

```bash
python make_split.py                 # 1. split the data
python train.py                      # 2. train the baseline CNN
python train_transfer.py             # 3. train the MobileNetV2 model (optional)
python evaluate.py                   # 4. test the CNN
python evaluate.py --model models/pexpo_mobilenet.keras
python cross_validate.py             # 5. 5-fold cross-validation (CNN)
python plot_history.py               # training curves
python predict.py path/to/image.jpg  # predict one image
python gradcam.py path/to/image.jpg  # optional heatmap (CNN only)
streamlit run app.py                 # 6. web demo
```

The hero's GitHub link can be enabled by setting `PEXPO_GITHUB_URL` to the
project's HTTPS repository URL. Set `PEXPO_DOWNLOAD_URL` to an HTTPS release
URL to use that download destination; otherwise, the app provides a source ZIP
with the code and active baseline model.

Useful options: `--epochs N` (train scripts), `--no-show` (evaluate,
plot_history, gradcam: save figures without opening windows),
`--folds` / `--epochs` (cross_validate).

## 6. How the training works

- **Clean validation set.** Validation images are only rescaled, never
  augmented, so `val_loss` (used to pick the best epoch) is stable.
- **Class weights.** If one class has fewer images, it gets a larger weight
  so the model does not just favour the bigger class.
- **Metrics.** Accuracy, recall and AUC are tracked in training. For a
  medical-style task, accuracy alone is not enough.
- **Checkpointing.** The best epoch (lowest validation loss) is saved. The
  test folder is only used after training.
- **Same preprocessing everywhere.** `preprocess.py` is used by predict,
  the app and Grad-CAM and matches what Keras does in training (RGB,
  224 x 224, nearest-neighbour resize, divide by 255).
- **Transfer learning.** MobileNetV2 (ImageNet weights) is trained in two
  stages: first only the new head, then the top 30 layers fine-tuned with a
  very small learning rate.

## 7. The baseline CNN

| Layer | Why it is used |
|---|---|
| Conv2D (32) + MaxPooling | Learns simple patterns such as edges |
| Conv2D (64) + MaxPooling | Learns more detailed patterns |
| Conv2D (128) + MaxPooling | Learns higher-level features |
| SpatialDropout2D (0.3) | Randomly drops whole feature maps against overfitting |
| GlobalAveragePooling2D | Averages each feature map; far fewer parameters than Flatten |
| Dense (128) + Dropout (0.3) | Combines the extracted features |
| Dense (1), sigmoid | Outputs a score for class index 1 (`yes`) |

The model has roughly 110 thousand parameters. An earlier version used
`Flatten`, which created about 11 million parameters for a dataset of a
couple of hundred images and overfitted easily.

## 8. Results

Fill this in after running the scripts on your own data. The numbers depend
heavily on the split, so report the confidence intervals.

| Model | Accuracy | Sensitivity (recall for `yes`) | Specificity | AUC |
|---|---|---|---|---|
| Baseline CNN | | | | |
| MobileNetV2 | | | | |

Test set size: ___ images (no = ___, yes = ___)

95% bootstrap confidence intervals (from `evaluate.py`):

| Model | Accuracy CI | AUC CI |
|---|---|---|
| Baseline CNN | | |
| MobileNetV2 | | |

5-fold cross-validation (baseline CNN, mean +/- std from `cross_validate.py`):

Each fold selects its own threshold using only its inner validation subset.
`outputs/cross_validation.csv` records the fold threshold, accuracy,
precision, recall, specificity and AUC. The summary reports mean +/- standard
deviation for each metric.

| Accuracy | Precision | Recall | Specificity | AUC |
|---|---|---|---|---|
| | | | | |

Notes: ______________________________________________

## 9. Limitations

- **Small dataset.** A few hundred images and a test set of about 40 mean one
  or two mistakes can move the accuracy by several percent.
- **Near-duplicates and patient leakage.** See section 4.
- **Threshold selection.** `evaluate.py` selects a threshold on validation
  data using Youden's J and saves it beside the model metadata. `predict.py`
  and the app load that model-specific threshold internally; the app does
  not expose it. If no saved threshold exists, they use the documented
  0.5 default. If validation scores do not separate the classes, threshold
  selection warns and falls back to 0.5. `evaluate.py` also reports
  sensitivity and specificity at 0.3 for comparison.
- **Small validation set.** With only a few dozen validation images, the
  selected threshold can be noisy and vary noticeably between runs or folds.
  Treat it as an estimate, not a clinically established operating point.
- **No external validation.** Scanners, protocols and hospitals differ. The
  model was never tested on data from a different source.
- **Only two labels.** The app will answer even for a photo that is not a
  brain MRI. It has no "unknown" option.
- **Score is not a probability.** The sigmoid output is not calibrated.
- **Augmentation.** Flips and small rotations are plausible for MRI, but
  each augmentation should be justified. Shear was removed because it can
  distort anatomy.
- **Grad-CAM.** A heatmap shows what influenced the score, not that the
  model reasons correctly.
- **Segmentation.** Outlining a tumour needs a model such as U-Net and
  pixel-level masks.

## 10. Possible future work

- Split by patient, and test on a second dataset.
- Calibrate the model scores and validate thresholds on a larger independent
  dataset.
- Move from `ImageDataGenerator` (deprecated in Keras 3) to
  `image_dataset_from_directory` with Keras augmentation layers.
- Try other pretrained backbones (EfficientNet, ResNet).

## 11. References

- TensorFlow image classification tutorial:
  https://www.tensorflow.org/tutorials/images/classification
- Transfer learning guide:
  https://www.tensorflow.org/tutorials/images/transfer_learning
- Keras Conv2D documentation:
  https://keras.io/api/layers/convolution_layers/convolution2d/
- Dataset:
  https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection

---

Built as an educational student project using TensorFlow and Keras.
#   P E X P O  
 