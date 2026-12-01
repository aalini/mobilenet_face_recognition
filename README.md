# MobileNet Face Recognition

Face identification and verification in PyTorch using a shared MobileNet-inspired convolutional network. The project consolidates two coursework notebooks into reusable modules, so both tasks use the same architecture, image preprocessing, and checkpoint loader.

- **Classification:** assign an image to one of the identities seen during training.
- **Verification:** score whether two images show the same person using cosine similarity between their backbone features.

## Model

The custom network uses depthwise separable convolutions, inverted bottleneck blocks, and learned convolutional shortcuts. It takes **32 × 32 RGB images** and produces a **5,120-dimensional feature vector**. A linear classifier is trained with cross entropy; verification uses the backbone features directly.

An auxiliary feature projection is retained for compatibility with the original checkpoints. It is not trained with a center-loss objective and is not used for verification. This is the coursework's MobileNet-style architecture, rather than a pretrained torchvision MobileNetV2.

## Project structure

| File | Purpose |
| --- | --- |
| `dataset.py` | Labeled image folders, inference images, and verification trial parsing |
| `model.py` | Shared network, feature extraction, initialization, and checkpoint loading |
| `train.py` | Training, classification evaluation, prediction, and verification scoring |
| `main.py` | Command-line interface and CSV export |

## Setup

Use Python 3.10 or newer with PyTorch, NumPy, and Pillow. From the cloned repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy pillow
python main.py --help
```

The refactor was checked with Python 3.12, PyTorch 2.11.0, NumPy 2.3.2, and Pillow 12.2.0. Commands use CUDA when available and otherwise use the CPU; pass `--device cpu` to select the CPU explicitly.

## Data

Training and validation images are grouped by identity. Validation uses the training identity mapping.

```text
data/
├── train_data/medium/
│   ├── person_001/image_a.jpg
│   └── person_002/image_b.jpg
├── validation_classification/medium/
│   ├── person_001/image_c.jpg
│   └── person_002/image_d.jpg
├── test_classification/5000.jpg
├── test_verification/100000.jpg
└── test_trials_verification_student.txt
```

Inference accepts either flat or nested image folders. Images are converted to RGB and scaled to `[0, 1]`. The loader requires 32 × 32 inputs and does not resize or augment them.

Verification trial files contain one image pair per line, without a header:

```text
100000.jpg 100001.jpg
100002.jpg 100003.jpg
```

Optional third-column labels are `1` for the same person and `0` for different people. All rows must either include labels or omit them. Use paths relative to the verification image folder, or unique basenames for nested folders.

## Train and evaluate

```bash
python main.py train \
  --train-dir data/train_data/medium \
  --val-dir data/validation_classification/medium \
  --checkpoint-dir checkpoints \
  --epochs 45

python main.py evaluate \
  --data-dir data/validation_classification/medium \
  --checkpoint checkpoints/epoch_45.pth
```

Training infers the number of identities from the training folders. Defaults are batch size 128, SGD with learning rate `0.00008`, momentum `0.9`, weight decay `0.0005`, and a validation-loss plateau scheduler. Evaluation reports cross-entropy loss and classification accuracy.

Each epoch saves model parameters, optimizer and scheduler state, the epoch number, and the identity mapping. To train for five additional epochs:

```bash
python main.py train \
  --train-dir data/train_data/medium \
  --val-dir data/validation_classification/medium \
  --checkpoint-dir checkpoints \
  --checkpoint checkpoints/epoch_45.pth \
  --epochs 5
```

Resuming a full checkpoint restores its saved optimizer settings, including the learning rate.

## Classify images

```bash
python main.py classify \
  --data-dir data/test_classification \
  --checkpoint checkpoints/epoch_45.pth \
  --output classify_predictions.csv
```

The CSV has columns `Id,Category`. IDs are the actual image basenames, and categories are the saved identity names. Basenames must be unique.

## Verify image pairs

```bash
python main.py verify \
  --data-dir data/test_verification \
  --trials data/test_trials_verification_student.txt \
  --checkpoint checkpoints/epoch_45.pth \
  --output verify_predictions.csv
```

The CSV has columns `trial,score`, preserving trial order. Higher cosine similarity indicates more similar face features. For labeled trials, the command also reports accuracy at `--threshold` (default `0.5`); this threshold has not been calibrated for a deployment setting.

## Original checkpoints and validation

Original notebook state dictionaries can be loaded directly. Because those files do not store identity names, classification and evaluation also require `--classes-dir data/train_data/medium`. Verification only needs the model parameters.

Checks covered synthetic training and inference, checkpoint loading and resuming, CSV ordering, and identical classification outputs after transferring the original notebook model's parameters. Full dataset accuracy has not been re-evaluated. Datasets, trained weights, notebooks, and generated predictions are not included in this repository.
