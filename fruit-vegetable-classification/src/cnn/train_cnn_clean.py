# ============================================================
# FRUIT & VEGETABLE IDENTIFICATION - ROBUST CNN PIPELINE
# ============================================================
# Expected dataset:
#
# Data/
#   train/
#     apple/*.jpg
#     banana/*.jpg
#     ...
#   validation/
#     apple/*.jpg
#     ...
#   test/                 # optional but strongly recommended
#     apple/*.jpg
#     ...
#
# Main improvements:
# - 160x160 input instead of 64x64
# - stronger custom residual CNN
# - batch normalization + adaptive average pooling
# - train-only augmentation
# - normalized inputs
# - label smoothing
# - class weighting
# - AdamW optimizer
# - ReduceLROnPlateau scheduler
# - gradient clipping
# - mixed precision on CUDA
# - early stopping
# - best-checkpoint saving
# - exact duplicate leakage audit between splits
# - corrupt-image audit
# - class-distribution audit
# - macro F1 model selection
# - confusion matrix and classification report
# - per-image test mistakes CSV
# - temperature scaling for more realistic confidence
# ============================================================

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from model import FruitVegCNN


# ============================================================
# CONFIG - EDIT THESE FIRST
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "Data_clean"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"

OUTPUT_DIR = PROJECT_DIR / "runs" / "cnn_pipeline_output"

IMAGE_SIZE = 160
BATCH_SIZE = 32
MAX_EPOCHS = 70
EARLY_STOP_PATIENCE = 12

LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 1e-7
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.08
GRAD_CLIP_NORM = 2.0

NUM_WORKERS = 0       # safest setting on Windows
SEED = 42

RUN_IMAGE_AUDIT = True
STOP_ON_CROSS_SPLIT_DUPLICATES = True

# If one class has very few examples compared with another,
# class weights reduce bias toward large classes.
USE_CLASS_WEIGHTS = True

# ImageNet normalization is also useful for a from-scratch CNN
# because it keeps RGB channels on a stable numeric scale.
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Reproducible first. You can switch benchmark=True later
    # if maximum training speed is more important.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATA AUDIT
# ============================================================

def list_image_files(root: Path):
    if not root.exists():
        return []

    return [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]


def class_from_path(split_root: Path, image_path: Path) -> str:
    relative = image_path.relative_to(split_root)
    if len(relative.parts) < 2:
        return "UNKNOWN"
    return relative.parts[0]


def sha1_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def audit_split(split_name: str, split_dir: Path):
    records = []
    corrupt = []

    for path in tqdm(
        list_image_files(split_dir),
        desc=f"Audit {split_name}",
        leave=False,
    ):
        label = class_from_path(split_dir, path)

        try:
            with Image.open(path) as img:
                img.verify()

            file_hash = sha1_file(path)

            records.append(
                {
                    "split": split_name,
                    "class": label,
                    "path": str(path),
                    "sha1": file_hash,
                }
            )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
        ) as e:
            corrupt.append(
                {
                    "split": split_name,
                    "class": label,
                    "path": str(path),
                    "error": str(e),
                }
            )

    return records, corrupt


def run_dataset_audit(split_dirs: dict[str, Path], output_dir: Path):
    print("\n" + "=" * 72)
    print("DATASET AUDIT")
    print("=" * 72)

    all_records = []
    all_corrupt = []

    for split_name, split_dir in split_dirs.items():
        if not split_dir.exists():
            continue

        records, corrupt = audit_split(split_name, split_dir)
        all_records.extend(records)
        all_corrupt.extend(corrupt)

    audit_df = pd.DataFrame(all_records)
    corrupt_df = pd.DataFrame(all_corrupt)

    if not audit_df.empty:
        audit_df.to_csv(output_dir / "dataset_inventory.csv", index=False)

        distribution = (
            audit_df.groupby(["split", "class"])
            .size()
            .reset_index(name="count")
        )
        distribution.to_csv(
            output_dir / "class_distribution.csv",
            index=False,
        )

        print("\nImage counts:")
        print(
            audit_df.groupby("split")
            .size()
            .to_string()
        )

    if not corrupt_df.empty:
        corrupt_df.to_csv(
            output_dir / "corrupt_images.csv",
            index=False,
        )
        print(
            f"\nERROR: {len(corrupt_df)} corrupt/unreadable images found."
        )
        print(
            f"See: {output_dir / 'corrupt_images.csv'}"
        )
        raise RuntimeError(
            "Remove or repair corrupt images before training."
        )

    # Find exact same image bytes occurring in more than one split.
    cross_split_duplicates = []

    if not audit_df.empty:
        for file_hash, group in audit_df.groupby("sha1"):
            splits = sorted(group["split"].unique().tolist())

            if len(splits) > 1:
                rows = group.to_dict("records")

                for row in rows:
                    row = dict(row)
                    row["appears_in_splits"] = ",".join(splits)
                    cross_split_duplicates.append(row)

    dup_df = pd.DataFrame(cross_split_duplicates)

    if not dup_df.empty:
        dup_path = output_dir / "cross_split_exact_duplicates.csv"
        dup_df.to_csv(dup_path, index=False)

        unique_hashes = dup_df["sha1"].nunique()

        print(
            f"\nWARNING: {unique_hashes} exact image(s) occur across "
            "multiple dataset splits."
        )
        print(f"Leakage report: {dup_path}")
        print(
            "Validation/test scores can look artificially high if the "
            "same image appears in training."
        )

        if STOP_ON_CROSS_SPLIT_DUPLICATES:
            raise RuntimeError(
                "Cross-split duplicates detected. Clean the dataset first."
            )
    else:
        print("\nNo exact cross-split duplicates detected.")

    print("=" * 72 + "\n")


# ============================================================
# TRANSFORMS
# ============================================================

def build_transforms():
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                IMAGE_SIZE,
                scale=(0.72, 1.0),
                ratio=(0.85, 1.15),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
            ),
            transforms.ColorJitter(
                brightness=0.20,
                contrast=0.20,
                saturation=0.20,
                hue=0.03,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                NORMALIZE_MEAN,
                NORMALIZE_STD,
            ),
            transforms.RandomErasing(
                p=0.20,
                scale=(0.02, 0.10),
                ratio=(0.5, 2.0),
                value="random",
            ),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(176),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                NORMALIZE_MEAN,
                NORMALIZE_STD,
            ),
        ]
    )

    return train_transform, eval_transform


# ============================================================
# DATASETS / LOADERS
# ============================================================

def check_class_consistency(
    train_dataset,
    val_dataset,
    test_dataset=None,
):
    train_classes = train_dataset.classes
    val_classes = val_dataset.classes

    if train_classes != val_classes:
        raise RuntimeError(
            "Train and validation class folders do not match.\n"
            f"Train: {train_classes}\n"
            f"Val:   {val_classes}"
        )

    if test_dataset is not None:
        if train_classes != test_dataset.classes:
            raise RuntimeError(
                "Train and test class folders do not match.\n"
                f"Train: {train_classes}\n"
                f"Test:  {test_dataset.classes}"
            )


def build_class_weights(train_dataset, device):
    counts = Counter(train_dataset.targets)
    n_classes = len(train_dataset.classes)
    n_total = len(train_dataset)

    weights = []

    for class_idx in range(n_classes):
        n = counts[class_idx]
        if n == 0:
            raise RuntimeError(
                f"Class has zero training images: "
                f"{train_dataset.classes[class_idx]}"
            )

        # Balanced inverse-frequency weighting:
        # total / (num_classes * class_count)
        weights.append(n_total / (n_classes * n))

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

    # Keep extreme weights from destabilizing learning.
    weights = torch.clamp(weights, 0.40, 3.00)

    return weights


def build_data():
    train_transform, eval_transform = build_transforms()

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

    if not VAL_DIR.exists():
        raise FileNotFoundError(f"Validation folder not found: {VAL_DIR}")

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=eval_transform,
    )

    test_dataset = None
    if TEST_DIR.exists():
        test_dataset = datasets.ImageFolder(
            TEST_DIR,
            transform=eval_transform,
        )

    check_class_consistency(
        train_dataset,
        val_dataset,
        test_dataset,
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=(NUM_WORKERS > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=(NUM_WORKERS > 0),
    )

    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=pin_memory,
            persistent_workers=(NUM_WORKERS > 0),
        )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader,
    )


# ============================================================
# METRICS
# ============================================================

@torch.no_grad()
def predict_loader(model, loader, device, temperature=1.0):
    model.eval()

    all_logits = []
    all_labels = []

    use_amp = device.type == "cuda"

    for images, labels in tqdm(
        loader,
        desc="Evaluating",
        leave=False,
    ):
        images = images.to(
            device,
            non_blocking=True,
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(images)

        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    calibrated_logits = logits / max(float(temperature), 1e-6)
    probs = torch.softmax(calibrated_logits, dim=1)
    preds = probs.argmax(dim=1)

    return logits, labels, probs, preds


def calculate_metrics(labels, preds):
    y_true = labels.numpy()
    y_pred = preds.numpy()

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }


# ============================================================
# TRAIN / VALIDATE
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
):
    model.train()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    use_amp = device.type == "cuda"

    progress = tqdm(loader, desc="Train", leave=False)

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP_NORM,
        )

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        preds = logits.argmax(dim=1)
        all_preds.append(preds.detach().cpu())
        all_labels.append(labels.detach().cpu())

        progress.set_postfix(loss=f"{loss.item():.4f}")

    labels_cpu = torch.cat(all_labels)
    preds_cpu = torch.cat(all_preds)

    metrics = calculate_metrics(labels_cpu, preds_cpu)
    metrics["loss"] = running_loss / len(loader.dataset)

    return metrics


@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    use_amp = device.type == "cuda"

    for images, labels in tqdm(
        loader,
        desc="Validation",
        leave=False,
    ):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(images)
            loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)

        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    labels_cpu = torch.cat(all_labels)
    preds_cpu = torch.cat(all_preds)

    metrics = calculate_metrics(labels_cpu, preds_cpu)
    metrics["loss"] = running_loss / len(loader.dataset)

    return metrics


# ============================================================
# CHECKPOINTS
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    class_names,
    metrics,
    temperature=1.0,
):
    checkpoint = {
        "architecture": "FruitVegCNN",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "class_names": list(class_names),
        "image_size": IMAGE_SIZE,
        "normalize_mean": NORMALIZE_MEAN,
        "normalize_std": NORMALIZE_STD,
        "dropout": 0.35,
        "temperature": float(temperature),
        "metrics": metrics,
    }

    torch.save(checkpoint, path)


def load_model_from_checkpoint(path, device):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    class_names = checkpoint["class_names"]

    model = FruitVegCNN(
        num_classes=len(class_names),
        dropout=float(checkpoint.get("dropout", 0.35)),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    return model, checkpoint


# ============================================================
# CONFIDENCE CALIBRATION
# ============================================================

def fit_temperature(logits, labels):
    """
    Fits one positive temperature scalar on validation logits.
    It does NOT change the predicted class. It makes softmax
    confidence less overconfident when the validation data supports it.
    """

    logits = logits.float()
    labels = labels.long()

    log_temperature = torch.zeros(
        1,
        requires_grad=True,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.05,
        max_iter=75,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        loss = criterion(
            logits / temperature,
            labels,
        )
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
        temperature = float(
            torch.exp(log_temperature.detach()).item()
        )
    except RuntimeError:
        temperature = 1.0

    # Keep calibration in a sane range.
    temperature = float(np.clip(temperature, 0.25, 5.0))
    return temperature


# ============================================================
# FINAL EVALUATION
# ============================================================

def save_evaluation(
    model,
    loader,
    dataset,
    device,
    class_names,
    output_dir,
    split_name,
    temperature,
):
    logits, labels, probs, preds = predict_loader(
        model,
        loader,
        device,
        temperature=temperature,
    )

    metrics = calculate_metrics(labels, preds)

    top_k = min(5, len(class_names))
    topk = probs.topk(top_k, dim=1).indices
    top5_correct = (
        topk == labels.unsqueeze(1)
    ).any(dim=1).float().mean().item()

    metrics["top5_accuracy"] = float(top5_correct)

    y_true = labels.numpy()
    y_pred = preds.numpy()

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(
        output_dir / f"{split_name}_classification_report.csv"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    np.save(
        output_dir / f"{split_name}_confusion_matrix.npy",
        cm,
    )

    # Large 36-class matrix: save a high-resolution image.
    fig, ax = plt.subplots(figsize=(18, 16))
    im = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True class",
        xlabel="Predicted class",
        title=f"{split_name.title()} Confusion Matrix",
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=90,
        ha="center",
        fontsize=7,
    )
    plt.setp(
        ax.get_yticklabels(),
        fontsize=7,
    )

    fig.tight_layout()
    fig.savefig(
        output_dir / f"{split_name}_confusion_matrix.png",
        dpi=220,
    )
    plt.close(fig)

    # Per-image prediction table.
    rows = []
    samples = dataset.samples

    confidences, _ = probs.max(dim=1)

    for i, (path, true_idx) in enumerate(samples):
        pred_idx = int(preds[i].item())

        top_values, top_indices = probs[i].topk(top_k)

        row = {
            "path": path,
            "true_class": class_names[int(true_idx)],
            "predicted_class": class_names[pred_idx],
            "confidence": float(confidences[i].item()),
            "correct": bool(pred_idx == int(true_idx)),
        }

        for rank in range(top_k):
            row[f"top{rank+1}_class"] = class_names[
                int(top_indices[rank].item())
            ]
            row[f"top{rank+1}_probability"] = float(
                top_values[rank].item()
            )

        rows.append(row)

    predictions_df = pd.DataFrame(rows)
    predictions_df.to_csv(
        output_dir / f"{split_name}_predictions.csv",
        index=False,
    )

    mistakes_df = predictions_df[
        predictions_df["correct"] == False
    ]
    mistakes_df.to_csv(
        output_dir / f"{split_name}_mistakes.csv",
        index=False,
    )

    with open(
        output_dir / f"{split_name}_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{split_name.upper()} RESULTS")
    print("-" * 50)
    print(f"Accuracy:      {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro F1:      {metrics['macro_f1'] * 100:.2f}%")
    print(f"Weighted F1:   {metrics['weighted_f1'] * 100:.2f}%")
    print(f"Top-{top_k} Accuracy: {metrics['top5_accuracy'] * 100:.2f}%")
    print(f"Mistakes:      {len(mistakes_df)} / {len(dataset)}")

    return metrics


# ============================================================
# CURVES
# ============================================================

def save_training_curves(history_df, output_dir):
    # Accuracy
    fig = plt.figure(figsize=(9, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_accuracy"],
        label="Train Accuracy",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_accuracy"],
        label="Validation Accuracy",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "accuracy_curve.png", dpi=220)
    plt.close(fig)

    # Loss
    fig = plt.figure(figsize=(9, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Train Loss",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", dpi=220)
    plt.close(fig)

    # Macro F1
    fig = plt.figure(figsize=(9, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_macro_f1"],
        label="Train Macro F1",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_macro_f1"],
        label="Validation Macro F1",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.title("Training vs Validation Macro F1")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "macro_f1_curve.png", dpi=220)
    plt.close(fig)

    # LR
    fig = plt.figure(figsize=(9, 6))
    plt.plot(
        history_df["epoch"],
        history_df["learning_rate"],
    )
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_dir / "learning_rate_curve.png", dpi=220)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 72)
    print("FRUIT & VEGETABLE CNN TRAINING PIPELINE")
    print("=" * 72)
    print(f"Device:       {device}")

    if device.type == "cuda":
        print(f"GPU:          {torch.cuda.get_device_name(0)}")

    print(f"Image size:   {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Batch size:   {BATCH_SIZE}")
    print(f"Output:       {OUTPUT_DIR}")
    print("=" * 72)

    split_dirs = {
        "train": TRAIN_DIR,
        "validation": VAL_DIR,
    }
    if TEST_DIR.exists():
        split_dirs["test"] = TEST_DIR

    if RUN_IMAGE_AUDIT:
        run_dataset_audit(
            split_dirs=split_dirs,
            output_dir=OUTPUT_DIR,
        )

    (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader,
    ) = build_data()

    class_names = train_dataset.classes
    num_classes = len(class_names)

    with open(
        OUTPUT_DIR / "classes.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(class_names))

    print(f"Classes:      {num_classes}")
    print(f"Train images: {len(train_dataset)}")
    print(f"Val images:   {len(val_dataset)}")
    if test_dataset is not None:
        print(f"Test images:  {len(test_dataset)}")

    model = FruitVegCNN(
        num_classes=num_classes,
        dropout=0.35,
    ).to(device)

    total_params = sum(
        p.numel() for p in model.parameters()
    )
    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Parameters:   {total_params:,}")
    print(f"Trainable:    {trainable_params:,}")

    class_weights = None
    if USE_CLASS_WEIGHTS:
        class_weights = build_class_weights(
            train_dataset,
            device,
        )

        weight_df = pd.DataFrame(
            {
                "class": class_names,
                "weight": class_weights.detach().cpu().numpy(),
            }
        )
        weight_df.to_csv(
            OUTPUT_DIR / "class_weights.csv",
            index=False,
        )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=MIN_LEARNING_RATE,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    best_path = OUTPUT_DIR / "best_cnn_model.pth"
    last_path = OUTPUT_DIR / "last_cnn_model.pth"

    history = []

    best_val_f1 = -math.inf
    epochs_without_improvement = 0

    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        print("\n" + "=" * 72)
        print(f"EPOCH {epoch}/{MAX_EPOCHS}")
        print("=" * 72)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
        )

        val_metrics = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        # Scheduler tracks the validation macro-F1.
        scheduler.step(val_metrics["macro_f1"])

        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "learning_rate": current_lr,
        }

        history.append(row)

        history_df = pd.DataFrame(history)
        history_df.to_csv(
            OUTPUT_DIR / "training_history.csv",
            index=False,
        )

        print(
            f"Train loss={train_metrics['loss']:.4f} | "
            f"acc={train_metrics['accuracy']*100:.2f}% | "
            f"macro-F1={train_metrics['macro_f1']*100:.2f}%"
        )
        print(
            f"Val   loss={val_metrics['loss']:.4f} | "
            f"acc={val_metrics['accuracy']*100:.2f}% | "
            f"macro-F1={val_metrics['macro_f1']*100:.2f}%"
        )
        print(f"LR={current_lr:.8f}")

        # Always save last checkpoint.
        save_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            epoch,
            class_names,
            val_metrics,
        )

        # Save BEST checkpoint by validation macro-F1.
        if val_metrics["macro_f1"] > best_val_f1 + 1e-5:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0

            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                class_names,
                val_metrics,
            )

            print(
                f"BEST MODEL UPDATED: "
                f"Val macro-F1={best_val_f1*100:.2f}%"
            )

        else:
            epochs_without_improvement += 1

            print(
                f"No improvement for "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOP_PATIENCE} epoch(s)."
            )

        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    elapsed_minutes = (time.time() - start_time) / 60.0

    history_df = pd.DataFrame(history)
    save_training_curves(
        history_df,
        OUTPUT_DIR,
    )

    print("\n" + "=" * 72)
    print("LOADING BEST MODEL")
    print("=" * 72)

    best_model, best_checkpoint = load_model_from_checkpoint(
        best_path,
        device,
    )

    # --------------------------------------------------------
    # Confidence calibration on validation set
    # --------------------------------------------------------

    val_logits, val_labels, _, _ = predict_loader(
        best_model,
        val_loader,
        device,
        temperature=1.0,
    )

    temperature = fit_temperature(
        val_logits,
        val_labels,
    )

    print(f"Calibrated temperature: {temperature:.4f}")

    # Store calibrated temperature in best checkpoint.
    best_checkpoint["temperature"] = temperature
    torch.save(best_checkpoint, best_path)

    # --------------------------------------------------------
    # Final validation report
    # --------------------------------------------------------

    save_evaluation(
        model=best_model,
        loader=val_loader,
        dataset=val_dataset,
        device=device,
        class_names=class_names,
        output_dir=OUTPUT_DIR,
        split_name="validation",
        temperature=temperature,
    )

    # --------------------------------------------------------
    # Final untouched test report (if test folder exists)
    # --------------------------------------------------------

    if test_loader is not None:
        save_evaluation(
            model=best_model,
            loader=test_loader,
            dataset=test_dataset,
            device=device,
            class_names=class_names,
            output_dir=OUTPUT_DIR,
            split_name="test",
            temperature=temperature,
        )
    else:
        print(
            "\nNo test folder found. "
            "Create Data\\test\\<class folders> for a true final test."
        )

    run_summary = {
        "device": str(device),
        "classes": num_classes,
        "train_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "test_images": (
            len(test_dataset)
            if test_dataset is not None
            else 0
        ),
        "best_val_macro_f1": float(best_val_f1),
        "temperature": float(temperature),
        "training_minutes": float(elapsed_minutes),
        "best_model": str(best_path),
    }

    with open(
        OUTPUT_DIR / "run_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(run_summary, f, indent=2)

    print("\n" + "=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)
    print(f"Best model: {best_path}")
    print(f"Outputs:    {OUTPUT_DIR}")
    print(f"Time:       {elapsed_minutes:.1f} minutes")
    print("=" * 72)


if __name__ == "__main__":
    main()
