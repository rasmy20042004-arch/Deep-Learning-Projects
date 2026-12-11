"""
Complete Vehicle Sound Classification Pipeline
=============================================

Pipeline:
1. Scan raw class folders.
2. Split ORIGINAL audio files into train/validation/test BEFORE chunking.
3. Load audio -> mono -> 16 kHz -> clean/normalize.
4. Cut each recording into fixed-length chunks.
5. Convert every chunk to a 128-bin log-Mel spectrogram PNG.
6. Train MobileNetV2 with class balancing and augmentation.
7. Save the BEST model using validation macro-F1.
8. Evaluate on the independent test set.
9. Save history CSV, training curves, confusion matrix, and classification report.
10. Optionally predict one new audio file with identical preprocessing.

Portable repository; raw audio belongs in data/Data.
"""

from __future__ import annotations

import os
import argparse
import csv
import json
import math
import random
import shutil
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. CONFIGURATION - EDIT THESE ONLY IF NEEDED
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_DIR / "data" / "Data"
PROCESSED_DIR = PROJECT_DIR / "data" / "ProcessedVehicleDataset"
OUTPUT_DIR = PROJECT_DIR / "runs" / "TrainingOutput"
MODEL_PATH = OUTPUT_DIR / "vehicle_mobilenetv2_best.pth"

# Your current folder names are preserved exactly.
# The right side is only the nicer display name used in reports/predictions.
DISPLAY_NAME_MAP = {
    "Airplane": "Airplane",
    "Bics": "Bicycle",         # change if Bics means something else
    "Cars": "Car",
    "Helicopter": "Helicopter",
    "Motocycles": "Motorcycle",
    "Train": "Train",
    "Truck": "Truck",
    "bus": "Bus",
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

# Audio / Mel spectrogram settings
SAMPLE_RATE = 16_000
CLIP_SECONDS = 5.0
MIN_AUDIO_SECONDS = 1.0
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
FMIN = 20
FMAX = 8_000
TOP_DB = 80

# Multiple chunks can be created from long recordings.
# Keeping this modest prevents one long source recording from dominating the dataset.
CHUNK_OVERLAP = 0.50
MAX_CHUNKS_PER_FILE = 5

# Source-level split. IMPORTANT: split happens BEFORE chunking.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Training
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
EARLY_STOPPING_PATIENCE = 7
NUM_WORKERS = 0       # safest setting on Windows
USE_CLASS_BALANCING = True

# Set False if you already generated ProcessedVehicleDataset and want to reuse it.
REBUILD_PROCESSED_DATA = False  # reuse existing spectrograms; set True to rebuild from raw audio

# Optional: after training/evaluation, predict a new recording.
# Example:

PREDICT_AUDIO_FILE: Path | None = None


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Gives repeatable behavior where possible.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. SMALL HELPERS
# ============================================================

def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def list_class_folders() -> list[Path]:
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Raw dataset folder not found:\n{RAW_DATA_DIR}\n"
            "Edit RAW_DATA_DIR at the top of this script."
        )

    folders = sorted([p for p in RAW_DATA_DIR.iterdir() if p.is_dir()])
    if len(folders) < 2:
        raise RuntimeError(
            f"Expected at least 2 class folders in {RAW_DATA_DIR}, found {len(folders)}."
        )
    return folders


def list_audio_files(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def display_name(folder_name: str) -> str:
    return DISPLAY_NAME_MAP.get(folder_name, folder_name)


# ============================================================
# 4. AUDIO PREPROCESSING
# ============================================================

def load_and_clean_audio(audio_path: Path) -> np.ndarray:
    """Load a supported audio file as mono 16 kHz float32 audio.

    The first path uses librosa's default resampler. This avoids forcing
    the optional ``resampy`` backend that ``res_type="kaiser_fast"`` may
    require on some installations. If librosa cannot decode the file, a
    SoundFile fallback is attempted for formats supported by libsndfile.
    """
    first_error = None

    try:
        # IMPORTANT: do not force res_type="kaiser_fast" here.
        # Let the installed librosa version choose its supported default.
        y, _ = librosa.load(
            str(audio_path),
            sr=SAMPLE_RATE,
            mono=True,
        )
    except Exception as exc:
        first_error = exc

        try:
            # Fallback decoder. Read at the file's native sample rate first.
            y, original_sr = sf.read(
                str(audio_path),
                dtype="float32",
                always_2d=False,
            )

            y = np.asarray(y, dtype=np.float32)

            # Convert stereo/multichannel -> mono. SoundFile returns
            # shape (samples, channels) for multichannel recordings.
            if y.ndim == 2:
                y = np.mean(y, axis=1)
            elif y.ndim > 2:
                raise ValueError(f"Unsupported audio shape: {y.shape}")

            if int(original_sr) != SAMPLE_RATE:
                y = librosa.resample(
                    y,
                    orig_sr=int(original_sr),
                    target_sr=SAMPLE_RATE,
                )

        except Exception as fallback_exc:
            raise RuntimeError(
                f"Could not decode audio. "
                f"librosa error: {type(first_error).__name__}: {first_error}; "
                f"soundfile fallback error: {type(fallback_exc).__name__}: {fallback_exc}"
            ) from fallback_exc

    y = np.asarray(y, dtype=np.float32).reshape(-1)

    # Replace invalid values.
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    if y.size == 0:
        raise ValueError("Audio contains no samples")

    # Remove DC offset.
    y = y - float(np.mean(y))

    # Peak normalization, only when the clip is not effectively silent.
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak

    return y.astype(np.float32)


def split_audio_into_chunks(y: np.ndarray) -> list[np.ndarray]:
    """Create fixed-size clips. Short recordings are zero-padded."""
    clip_samples = int(SAMPLE_RATE * CLIP_SECONDS)
    min_samples = int(SAMPLE_RATE * MIN_AUDIO_SECONDS)

    if len(y) < min_samples:
        return []

    if len(y) <= clip_samples:
        padded = np.zeros(clip_samples, dtype=np.float32)
        padded[: len(y)] = y
        return [padded]

    step = max(1, int(clip_samples * (1.0 - CHUNK_OVERLAP)))
    starts = list(range(0, len(y) - clip_samples + 1, step))

    # Include the final region if the last regular chunk misses it substantially.
    final_start = len(y) - clip_samples
    if starts and final_start - starts[-1] > step // 3:
        starts.append(final_start)

    # Avoid a few very long files producing most of the training data.
    if len(starts) > MAX_CHUNKS_PER_FILE:
        idx = np.linspace(0, len(starts) - 1, MAX_CHUNKS_PER_FILE).round().astype(int)
        starts = [starts[i] for i in idx]

    return [y[s:s + clip_samples].astype(np.float32) for s in starts]


def audio_to_logmel(chunk: np.ndarray) -> np.ndarray:
    """Convert a fixed-length waveform to a normalized log-Mel matrix in [0, 1]."""
    mel = librosa.feature.melspectrogram(
        y=chunk,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )

    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=TOP_DB)

    # With top_db=80, values are usually [-80, 0]. Normalize robustly to [0, 1].
    mel_min = float(mel_db.min())
    mel_max = float(mel_db.max())
    mel_norm = (mel_db - mel_min) / (mel_max - mel_min + 1e-8)

    return mel_norm.astype(np.float32)


def save_spectrogram_png(mel_norm: np.ndarray, save_path: Path) -> None:
    """
    Save the spectrogram directly as an 8-bit grayscale PNG.
    No axes, labels, colorbar, matplotlib border, or arbitrary colormap are added.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image_u8 = np.clip(mel_norm * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(image_u8, mode="L").save(save_path)


# ============================================================
# 5. SOURCE-LEVEL TRAIN / VAL / TEST SPLIT
# ============================================================

def split_source_files(files: list[Path], seed: int) -> tuple[list[Path], list[Path], list[Path]]:
    """
    Stratification is naturally achieved by calling this separately for every class.
    Source files are split before chunk generation to prevent source leakage.
    """
    files = files.copy()
    rng = random.Random(seed)
    rng.shuffle(files)

    n = len(files)
    if n < 3:
        raise RuntimeError(
            f"Need at least 3 source audio files per class for train/val/test, found {n}."
        )

    n_train = max(1, int(round(n * TRAIN_RATIO)))
    n_val = max(1, int(round(n * VAL_RATIO)))

    # Guarantee at least one test file.
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    if len(test_files) == 0:
        test_files = [val_files.pop()]

    return train_files, val_files, test_files


# ============================================================
# 6. BUILD PROCESSED DATASET
# ============================================================

def build_processed_dataset() -> None:
    print("\n" + "=" * 72)
    print("STEP 1/4 - PREPROCESSING RAW AUDIO")
    print("=" * 72)

    if REBUILD_PROCESSED_DATA and PROCESSED_DIR.exists():
        print(f"Removing old processed dataset: {PROCESSED_DIR}")
        shutil.rmtree(PROCESSED_DIR)

    for split in ("train", "val", "test"):
        (PROCESSED_DIR / split).mkdir(parents=True, exist_ok=True)

    class_folders = list_class_folders()
    manifest_rows: list[dict] = []
    failures: list[dict] = []
    summary_rows: list[dict] = []

    print(f"Raw dataset: {RAW_DATA_DIR}")
    print(f"Classes found: {[p.name for p in class_folders]}")

    for class_index, class_folder in enumerate(class_folders):
        class_name = class_folder.name
        files = list_audio_files(class_folder)

        if len(files) < 3:
            raise RuntimeError(
                f"Class '{class_name}' only has {len(files)} supported audio files. "
                "At least 3 are required."
            )

        train_files, val_files, test_files = split_source_files(
            files,
            seed=RANDOM_SEED + class_index,
        )

        split_dict = {
            "train": train_files,
            "val": val_files,
            "test": test_files,
        }

        print(
            f"\n[{class_name}] sources={len(files)} | "
            f"train={len(train_files)}, val={len(val_files)}, test={len(test_files)}"
        )

        for split_name, source_files in split_dict.items():
            out_class_dir = PROCESSED_DIR / split_name / class_name
            out_class_dir.mkdir(parents=True, exist_ok=True)

            generated_count = 0

            for source_path in tqdm(
                source_files,
                desc=f"{class_name:15s} -> {split_name:5s}",
                leave=False,
            ):
                try:
                    y = load_and_clean_audio(source_path)
                    chunks = split_audio_into_chunks(y)

                    if len(chunks) == 0:
                        failures.append({
                            "file": str(source_path),
                            "class": class_name,
                            "split": split_name,
                            "reason": f"shorter than {MIN_AUDIO_SECONDS}s",
                        })
                        continue

                    # A stable filename based on the original stem.
                    safe_stem = "".join(
                        c if c.isalnum() or c in "-_" else "_"
                        for c in source_path.stem
                    )[:100]

                    for chunk_idx, chunk in enumerate(chunks):
                        mel_norm = audio_to_logmel(chunk)
                        png_name = f"{safe_stem}__chunk{chunk_idx:02d}.png"
                        save_path = out_class_dir / png_name
                        save_spectrogram_png(mel_norm, save_path)

                        manifest_rows.append({
                            "split": split_name,
                            "class_folder": class_name,
                            "display_class": display_name(class_name),
                            "source_audio": str(source_path),
                            "chunk_index": chunk_idx,
                            "spectrogram": str(save_path),
                        })
                        generated_count += 1

                except Exception as exc:
                    failures.append({
                        "file": str(source_path),
                        "class": class_name,
                        "split": split_name,
                        "reason": repr(exc),
                    })

            summary_rows.append({
                "class": class_name,
                "display_class": display_name(class_name),
                "split": split_name,
                "source_files": len(source_files),
                "spectrograms": generated_count,
            })

    manifest_df = pd.DataFrame(manifest_rows)
    failures_df = pd.DataFrame(failures)
    summary_df = pd.DataFrame(summary_rows)

    manifest_df.to_csv(OUTPUT_DIR / "dataset_manifest.csv", index=False)
    failures_df.to_csv(OUTPUT_DIR / "preprocessing_failures.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)

    print("\nDataset summary:")
    if not summary_df.empty:
        print(summary_df.to_string(index=False))

    print(f"\nGenerated spectrograms: {len(manifest_df)}")
    print(f"Failed/skipped source files: {len(failures_df)}")

    # Show real preprocessing errors immediately. This makes dependency/codec
    # problems obvious instead of only reporting "0 spectrograms".
    if not failures_df.empty:
        print("\nFirst preprocessing failures:")
        preview_cols = [c for c in ["file", "reason"] if c in failures_df.columns]
        print(failures_df[preview_cols].head(8).to_string(index=False))

    if len(manifest_df) == 0:
        raise RuntimeError(
            "No spectrograms were generated. Read the 'First preprocessing failures' "
            "shown above and TrainingOutput\\preprocessing_failures.csv."
        )


# ============================================================
# 7. DATA LOADERS
# ============================================================

def get_transforms():
    # Pretrained MobileNetV2 expects ImageNet-style normalization.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        # Small time-axis shift without vertically shifting frequency bins.
        transforms.RandomAffine(
            degrees=0,
            translate=(0.08, 0.0),
            fill=0,
        ),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
        transforms.RandomErasing(
            p=0.25,
            scale=(0.02, 0.10),
            ratio=(0.3, 3.3),
            value=0,
        ),
    ])

    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    return train_tf, eval_tf


def build_dataloaders():
    train_tf, eval_tf = get_transforms()

    train_ds = datasets.ImageFolder(PROCESSED_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(PROCESSED_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(PROCESSED_DIR / "test", transform=eval_tf)

    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise RuntimeError("Train/val/test class folders do not match.")

    class_names = train_ds.classes

    print("\nClasses used by PyTorch:")
    for idx, name in enumerate(class_names):
        print(f"  {idx}: {name} -> {display_name(name)}")

    if USE_CLASS_BALANCING:
        train_targets = np.array(train_ds.targets)
        counts = np.bincount(train_targets, minlength=len(class_names))

        class_weights = 1.0 / np.maximum(counts, 1)
        sample_weights = class_weights[train_targets]

        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle_train = False

        print("\nTraining image counts:")
        for idx, name in enumerate(class_names):
            print(f"  {name:15s}: {counts[idx]}")
    else:
        sampler = None
        shuffle_train = True

    common = dict(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(NUM_WORKERS > 0),
    )

    train_loader = DataLoader(
        train_ds,
        shuffle=shuffle_train,
        sampler=sampler,
        **common,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    return train_loader, val_loader, test_loader, class_names


# ============================================================
# 8. MODEL
# ============================================================

def build_model(num_classes: int, device: torch.device) -> nn.Module:
    try:
        weights = MobileNet_V2_Weights.DEFAULT
        model = mobilenet_v2(weights=weights)
        print("Loaded ImageNet-pretrained MobileNetV2 weights.")
    except Exception as exc:
        print(f"Could not load pretrained weights ({exc}). Using random initialization.")
        model = mobilenet_v2(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(in_features, num_classes),
    )

    return model.to(device)


# ============================================================
# 9. ONE EPOCH
# ============================================================

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    description: str = "",
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []

    progress = tqdm(loader, desc=description, leave=False)

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        amp_enabled = device.type == "cuda"

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if training:
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        preds = outputs.argmax(dim=1)

        total_loss += float(loss.item()) * labels.size(0)
        all_targets.extend(labels.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())

        running_acc = accuracy_score(all_targets, all_preds) * 100.0
        progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{running_acc:.1f}%")

    avg_loss = total_loss / max(1, len(loader.dataset))
    accuracy = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    return avg_loss, accuracy, macro_f1


# ============================================================
# 10. TRAINING
# ============================================================

def train_model(train_loader, val_loader, class_names, device):
    print("\n" + "=" * 72)
    print("STEP 2/4 - TRAINING")
    print("=" * 72)

    model = build_model(len(class_names), device)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    scaler = torch.amp.GradScaler(
        device=device.type,
        enabled=(device.type == "cuda"),
    )

    history: list[dict] = []
    best_val_f1 = -1.0
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, train_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            description=f"Epoch {epoch:02d}/{EPOCHS} TRAIN",
        )

        with torch.no_grad():
            val_loss, val_acc, val_f1 = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                optimizer=None,
                scaler=None,
                description=f"Epoch {epoch:02d}/{EPOCHS} VAL",
            )

        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

        print(
            f"Epoch {epoch:02d}: "
            f"train loss={train_loss:.4f}, acc={train_acc*100:.2f}%, F1={train_f1:.4f} | "
            f"val loss={val_loss:.4f}, acc={val_acc*100:.2f}%, F1={val_f1:.4f} | "
            f"lr={current_lr:.2e}"
        )

        # Best checkpoint is chosen by macro-F1, which is safer for unbalanced classes.
        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            patience_counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "display_name_map": DISPLAY_NAME_MAP,
                "model_name": "mobilenet_v2",
                "best_val_macro_f1": best_val_f1,
                "epoch": epoch,
                "preprocessing": {
                    "sample_rate": SAMPLE_RATE,
                    "clip_seconds": CLIP_SECONDS,
                    "n_mels": N_MELS,
                    "n_fft": N_FFT,
                    "hop_length": HOP_LENGTH,
                    "fmin": FMIN,
                    "fmax": FMAX,
                    "top_db": TOP_DB,
                    "image_size": IMAGE_SIZE,
                },
            }, MODEL_PATH)

            print(f"  -> Saved NEW BEST model: {MODEL_PATH.name}")
        else:
            patience_counter += 1
            print(f"  -> No F1 improvement ({patience_counter}/{EARLY_STOPPING_PATIENCE})")

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    history_df = pd.DataFrame(history)
    plot_training_curves(history_df)

    print(f"\nBest validation macro-F1: {best_val_f1:.4f}")
    return model


def plot_training_curves(history_df: pd.DataFrame) -> None:
    epochs = history_df["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, history_df["train_accuracy"] * 100, label="Train accuracy")
    axes[0].plot(epochs, history_df["val_accuracy"] * 100, label="Validation accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Training and Validation Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history_df["train_loss"], label="Train loss")
    axes[1].plot(epochs, history_df["val_loss"], label="Validation loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Training and Validation Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 11. LOAD BEST MODEL
# ============================================================

def load_best_model(device: torch.device):
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]

    model = mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(in_features, len(class_names)),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, class_names, checkpoint


# ============================================================
# 12. TEST EVALUATION
# ============================================================

def evaluate_test_set(test_loader, device):
    print("\n" + "=" * 72)
    print("STEP 3/4 - FINAL TEST-SET EVALUATION")
    print("=" * 72)

    model, class_names, checkpoint = load_best_model(device)

    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confidences: list[float] = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="TEST"):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confidences, preds = probs.max(dim=1)

            all_targets.extend(labels.tolist())
            all_preds.extend(preds.cpu().tolist())
            all_confidences.extend(confidences.cpu().tolist())

    test_acc = accuracy_score(all_targets, all_preds)
    test_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    print(f"\nTest accuracy : {test_acc * 100:.2f}%")
    print(f"Test macro-F1 : {test_f1:.4f}")

    target_labels = list(range(len(class_names)))
    pretty_names = [display_name(n) for n in class_names]

    report_text = classification_report(
        all_targets,
        all_preds,
        labels=target_labels,
        target_names=pretty_names,
        digits=4,
        zero_division=0,
    )
    print("\nClassification report:\n")
    print(report_text)

    with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    report_dict = classification_report(
        all_targets,
        all_preds,
        labels=target_labels,
        target_names=pretty_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    cm = confusion_matrix(all_targets, all_preds, labels=target_labels)
    plot_confusion_matrix(cm, pretty_names)

    metrics = {
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_f1),
        "best_val_macro_f1": float(checkpoint.get("best_val_macro_f1", float("nan"))),
        "best_epoch": int(checkpoint.get("epoch", -1)),
        "num_test_images": len(all_targets),
    }
    with open(OUTPUT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return model, class_names


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True class",
        xlabel="Predicted class",
        title="Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 13. PREDICT A SINGLE NEW AUDIO FILE
# ============================================================

def tensor_from_mel(mel_norm: np.ndarray) -> torch.Tensor:
    """Apply the exact evaluation image transform to an in-memory Mel matrix."""
    _, eval_tf = get_transforms()
    image_u8 = np.clip(mel_norm * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(image_u8, mode="L")
    return eval_tf(pil_img)


def predict_audio(audio_path: Path, device: torch.device) -> None:
    print("\n" + "=" * 72)
    print("STEP 4/4 - SINGLE AUDIO PREDICTION")
    print("=" * 72)

    if not audio_path.exists():
        print(f"Prediction file does not exist: {audio_path}")
        return

    model, class_names, _ = load_best_model(device)

    y = load_and_clean_audio(audio_path)
    chunks = split_audio_into_chunks(y)
    if not chunks:
        print(f"Audio is shorter than {MIN_AUDIO_SECONDS} seconds.")
        return

    chunk_probs = []

    with torch.no_grad():
        for chunk in chunks:
            mel_norm = audio_to_logmel(chunk)
            x = tensor_from_mel(mel_norm).unsqueeze(0).to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)
            chunk_probs.append(probs.cpu().numpy())

    mean_probs = np.mean(np.stack(chunk_probs, axis=0), axis=0)
    order = np.argsort(mean_probs)[::-1]

    top_idx = int(order[0])
    print(f"Audio: {audio_path.name}")
    print(f"Prediction: {display_name(class_names[top_idx])}")
    print(f"Confidence: {mean_probs[top_idx] * 100:.2f}%")
    print("\nTop probabilities:")

    for idx in order[:min(5, len(order))]:
        print(f"  {display_name(class_names[int(idx)]):15s}: {mean_probs[int(idx)] * 100:6.2f}%")


# ============================================================
# 14. MAIN
# ============================================================

def main() -> None:
    global REBUILD_PROCESSED_DATA
    parser = argparse.ArgumentParser(description="Train vehicle sound classifier")
    parser.add_argument("--rebuild", action="store_true", help="Recreate spectrograms from raw audio (replaces existing processed data)")
    args = parser.parse_args()
    REBUILD_PROCESSED_DATA = args.rebuild
    seed_everything()
    ensure_dirs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("VEHICLE SOUND CLASSIFICATION - COMPLETE TRAINING PIPELINE")
    print("=" * 72)
    print(f"Device      : {device}")
    if torch.cuda.is_available():
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
    print(f"Raw data    : {RAW_DATA_DIR}")
    print(f"Processed   : {PROCESSED_DIR}")
    print(f"Output      : {OUTPUT_DIR}")
    print(f"Model       : {MODEL_PATH}")
    print(f"Audio       : {SAMPLE_RATE} Hz mono, {CLIP_SECONDS:.1f} s clips")
    print(f"Mel         : {N_MELS} bins, n_fft={N_FFT}, hop={HOP_LENGTH}")

    # Preprocessing
    if REBUILD_PROCESSED_DATA or not (PROCESSED_DIR / "train").exists():
        build_processed_dataset()
    else:
        print("\nSkipping preprocessing and using existing processed dataset.")

    # Loaders
    train_loader, val_loader, test_loader, class_names = build_dataloaders()

    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0 or len(test_loader.dataset) == 0:
        raise RuntimeError("One of train/val/test splits is empty.")

    print(
        f"\nImages: train={len(train_loader.dataset)}, "
        f"val={len(val_loader.dataset)}, test={len(test_loader.dataset)}"
    )

    # Train and evaluate
    train_model(train_loader, val_loader, class_names, device)
    evaluate_test_set(test_loader, device)

    # Optional prediction
    if PREDICT_AUDIO_FILE is not None:
        predict_audio(PREDICT_AUDIO_FILE, device)
    else:
        print("\nSTEP 4/4 - prediction skipped (PREDICT_AUDIO_FILE is None).")

    print("\n" + "=" * 72)
    print("DONE")
    print("=" * 72)
    print(f"Best model              : {MODEL_PATH}")
    print(f"Training history        : {OUTPUT_DIR / 'training_history.csv'}")
    print(f"Training curves         : {OUTPUT_DIR / 'training_curves.png'}")
    print(f"Classification report   : {OUTPUT_DIR / 'classification_report.txt'}")
    print(f"Confusion matrix        : {OUTPUT_DIR / 'confusion_matrix.png'}")
    print(f"Dataset summary         : {OUTPUT_DIR / 'dataset_summary.csv'}")
    print(f"Preprocessing failures  : {OUTPUT_DIR / 'preprocessing_failures.csv'}")


if __name__ == "__main__":
    main()
