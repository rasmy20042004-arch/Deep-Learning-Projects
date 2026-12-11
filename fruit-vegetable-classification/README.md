# Fruit and Vegetable Classification

A PyTorch image-classification research project covering 36 produce categories. Compares a custom residual CNN trained from scratch with a two-stage ImageNet-pretrained EfficientNet-B0 transfer-learning pipeline.

## Experimental results

| Model | Test accuracy | Macro F1 | Top-5 accuracy |
|---|---:|---:|---:|
| Custom CNN | 51.21% | 49.63% | 82.35% |
| EfficientNet-B0 | **83.39%** | **83.25%** | **96.54%** |

EfficientNet-B0 improves test accuracy by 32.18 percentage points. Both final models use 2,319 training, 290 validation and 289 test images. The cleaning pipeline validates files, removes SHA-1 exact duplicates, excludes conflicting labels, and rebuilds a stratified split. Near-duplicate images may remain; external camera-image testing is still needed.

![EfficientNet-B0 test confusion matrix](results/efficientnet_b0_output/test_confusion_matrix.png)

[Model comparison CSV](results/model_comparison.csv) · [Original experimental report](docs/original_experimental_report.docx) · [Classes](results/efficientnet_b0_output/classes.txt)

## Dataset

Strongly matching candidate: [Fruits and Vegetables Image Recognition Dataset — Kritik Seth, Kaggle](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition). The 36 labels and original folder structure match; the exact original download/version is not recorded. See [data instructions](data/README.md). No original full image dataset is included.

## Quick start

Use Python 3.11 and run commands from the repository root. On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Linux/macOS and CUDA setup, see [environment guide](docs/ENVIRONMENT.md). Training downloads ImageNet weights where the model uses transfer learning.
## Train and predict

Download and extract the original dataset into `data/Data/` as explained in the dataset guide. Run the v2 cleaner before training:

```bash
python src/cnn/prepare_clean_dataset_v2.py
python src/cnn/train_cnn_clean.py
python src/efficientnet/train_efficientnet.py
python src/efficientnet/compare_models.py
```

The comparison command reads archived results by default. To compare a new run, edit `CUSTOM_OUTPUT` and `EFFICIENTNET_OUTPUT` in that script to the corresponding `runs/` directories. Training the two models is independent once the cleaned dataset exists. The cleaner replaces `data/Data_clean/` if present; back it up first.

After training or restoring the local-assets checkpoints:

```bash
python src/efficientnet/predict_efficientnet.py --image path/to/image.jpg
python src/cnn/predict_cnn.py --image path/to/image.jpg
python src/cnn/predict_cnn.py --folder path/to/images
```

## Repository layout

```text
src/cnn/          Custom CNN, cleaners and prediction
src/efficientnet/ Transfer learning, prediction and comparison
src/legacy/       Earlier 64x64 CNN experiment (historical)
results/          Saved metrics, curves, reports and cleaning audit
 data/            Dataset setup guide (local images ignored)
 docs/            Environment and original report
 runs/            Local checkpoints and new output (ignored)
```

The older raw-split CNN script is retained for reference; it writes to a separate run directory because its uncleaned split is not equivalent to the final experiment. Legacy prediction uses the configured image path in `src/legacy/predict_legacy.py`.

## Reproducibility and publication

The metrics and plots in `results/` are archived from the original experiments, not a new training run. New runs write under `runs/`, which is ignored by Git. The optional local-assets archive contains the original checkpoints at their expected paths; merge its matching repository folder into this one. Do not publish these assets without confirming the relevant redistribution rights. See [publishing notes](docs/PUBLISHING.md).
