# Dataset setup

Possible source: https://www.kaggle.com/datasets/janboubiabderrahim/vehicle-sounds-dataset (Jan Boubia Abderrahim). This is a candidate, not a confirmed attribution. The archived manifest preserves original filenames for comparison. Raw WAV files and exact download metadata were not included. Confirm matching recordings, source rights, and terms before any public redistribution.

Raw layout (exact original spellings):

```text
data/Data/Airplane/
data/Data/Bics/
data/Data/bus/
data/Data/Cars/
data/Data/Helicopter/
data/Data/Motocycles/
data/Data/Train/
data/Data/Truck/
```

Each class folder contains the corresponding audio recordings. Supported extensions: WAV, MP3, FLAC, OGG, M4A and AAC (decoder availability varies). Preprocessing uses a 70/15/15 file split, 16 kHz mono, five-second chunks with 50% overlap when needed, 128 Mel bins, FFT 1024 and hop 512.

The optional local-assets bundle preserves the original 1,980 PNGs in `data/ProcessedVehicleDataset/{train,val,test}/<class>/`. Use these to retrain locally without raw audio. See `results/TrainingOutput/dataset_summary.csv` (1,386 train / 300 validation / 294 test). The manifest contains original relative source and spectrogram paths for traceability. Do not publicly upload the processed data until licensing is confirmed.
