# Vehicle Sound Classification

An audio classification pipeline using 128-bin log-Mel spectrograms and MobileNetV2 transfer learning to identify eight vehicle types. The model processes 16 kHz mono audio in five-second chunks, then averages class probabilities for multi-chunk inference.

## Experimental results

| Metric | Recorded value |
|---|---:|
| Test accuracy | **96.60%** |
| Test macro F1 | **96.57%** |
| Best validation macro F1 | 98.67% |
| Best epoch | 6 |
| Test spectrograms | 294 |

![Test confusion matrix](results/TrainingOutput/confusion_matrix.png)

[Training curves](results/TrainingOutput/training_curves.png) · [Dataset manifest](results/TrainingOutput/dataset_manifest.csv)

## Dataset

Plausible candidate: [Vehicle Sounds Dataset — Jan Boubia Abderrahim, Kaggle](https://www.kaggle.com/datasets/janboubiabderrahim/vehicle-sounds-dataset). Its eight vehicle categories are corroborated by a public project using this dataset ([reference](https://github.com/LokeshBhaskarNR/Generic-Audio-Classifier)). The original archive does not contain a source URL or raw audio, so the exact source/version and licensing remain unverified. The local project contains 1,980 processed spectrograms, preserved separately for local use. See [dataset guide](data/README.md).

Classes: Airplane, Bicycle, Bus, Car, Helicopter, Motorcycle, Train, Truck. The original folder spellings are retained to preserve model-label mapping.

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

To train from the archived spectrograms, merge the optional local-assets bundle into the repository, then run:

```bash
python src/vehicle_audio_training_complete.py
```

To rebuild from original audio (replaces existing processed data), place the source files in `data/Data/` and run:

```bash
python src/vehicle_audio_training_complete.py --rebuild
```

If there is no processed training directory, preprocessing is attempted automatically. FFmpeg may be needed for audio formats not supported by the installed soundfile/libsndfile backend. Install it separately if required.

For inference after training or restoring the original checkpoint:

```bash
python src/test_vehicle_audio_with_path.py "path/to/vehicle.wav"
```

Running without an audio argument opens a file picker (or prompts for a path). Predictions are written under `runs/TestOutput/`.

## Limitations

The original splitter separates individual audio files before chunking. Several filenames suggest multiple source clips originate from the same recordings; recording-level overlap across partitions may inflate accuracy. The 96.60% figure is the archived file-split result, not a verified recording-independent benchmark. A future evaluation should group by original recording and use independently collected audio.

## Repository layout

```text
src/       Audio processing, training, evaluation and prediction
results/   Archived metrics, manifest, plots and prediction text
data/      Raw/processed data guide (actual data kept local)
runs/      Local checkpoints and generated output (ignored)
docs/      Environment and publishing guidance
```

## Reproducibility and publication

The metrics and plots in `results/` are archived from the original experiments, not a new training run. New runs write under `runs/`, which is ignored by Git. The optional local-assets archive contains the original checkpoints at their expected paths; merge its matching repository folder into this one. Do not publish these assets without confirming the relevant redistribution rights. See [publishing notes](docs/PUBLISHING.md).
