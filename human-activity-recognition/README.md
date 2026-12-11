# Human Activity Recognition Using Smartphone Sensors

A PyTorch time-series classification project using a residual 1D CNN, bidirectional GRU and attention pooling to recognize six daily activities from smartphone inertial signals.

## Experimental results

| Model | Official test accuracy | Macro F1 |
|---|---:|---:|
| CNN + BiGRU (historical baseline) | 89.96% | 89.97% |
| Residual CNN + BiGRU + Attention | **93.28%** | **93.38%** |

The final experiment used five-fold subject-wise GroupKFold on the official training partition, then retrained using the median selected epoch count (5). Mean fold validation accuracy was 93.72% (standard deviation 2.91 percentage points). Official test: 2,947 windows from nine held-out subjects. The historical baseline results and checkpoint are retained, but its training/evaluation source was not included in the original archive.

![Official test confusion matrix](results/HAR_CV_Results/official_test/confusion_matrix_raw.png)

[Cross-validation summary](results/HAR_CV_Results/cv_summary.csv) · [Test metrics](results/HAR_CV_Results/official_test/metrics.json)

## Dataset

Required: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), Anguita et al., DOI: 10.24432/C54S4K. The scripts read nine inertial channels, each containing 128 samples at 50 Hz; the official train/test split contains 7,352/2,947 windows.

The provided [WalkingSittingStanding benchmark](https://www.timeseriesclassification.com/description.php?Dataset=WalkingSittingStanding) derives from UCI HAR but contains three channels and length 206 as listed by that archive; it is not a drop-in replacement for these scripts. See [data setup](data/README.md).

## Quick start

Use Python 3.11 and run commands from the repository root. On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Linux/macOS and CUDA setup, see [environment guide](docs/ENVIRONMENT.md). Training downloads ImageNet weights where the model uses transfer learning.
## Training and official test

```bash
python src/train_har_rescnn_bigru_attention_cv.py
python src/test_har_rescnn_bigru_attention_cv.py
```

The test command requires the original UCI dataset and a final model checkpoint. Restore the optional local-assets archive to evaluate the saved model without retraining.

## Repository layout

```text
src/       Subject-wise training and official-test evaluation
results/   CV folds, baseline metrics, test reports and plots
data/      Original dataset setup guide
runs/      Local model weights and generated outputs (ignored)
docs/      Environment and publication guidance
```

## Reproducibility and publication

The metrics and plots in `results/` are archived from the original experiments, not a new training run. New runs write under `runs/`, which is ignored by Git. The optional local-assets archive contains the original checkpoints at their expected paths; merge its matching repository folder into this one. Do not publish these assets without confirming the relevant redistribution rights. See [publishing notes](docs/PUBLISHING.md).
