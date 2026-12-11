# ============================================================
# EFFICIENTNET-B0 TRANSFER LEARNING PIPELINE
# Fruit & Vegetable Identification - 36 Classes
# ============================================================
#
# Uses the SAME clean split as the custom-CNN baseline:
#

#     train\
#     validation\
#     test\
#
# Stage 1:
#   Freeze EfficientNet feature extractor and train classifier.
#
# Stage 2:
#   Reload the best Stage-1 checkpoint, unfreeze the last
#   EfficientNet feature blocks, and fine-tune with small LR.
#
# Final:
#   Select best model using VALIDATION Macro-F1 only.
#   Then evaluate the untouched TEST split once.
# ============================================================

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "Data_clean"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"

OUTPUT_DIR = PROJECT_DIR / "runs" / "efficientnet_b0_output"

IMAGE_SIZE = 224
BATCH_SIZE = 24          # If CUDA OOM occurs, change this to 16
NUM_WORKERS = 0          # Windows-safe
SEED = 42

# Stage 1: classifier only
STAGE1_EPOCHS = 10
STAGE1_LR = 1e-3
STAGE1_PATIENCE = 5

# Stage 2: fine-tuning
STAGE2_EPOCHS = 30
STAGE2_BACKBONE_LR = 3e-5
STAGE2_CLASSIFIER_LR = 2e-4
STAGE2_PATIENCE = 8

# EfficientNet-B0 has 9 feature blocks (0..8).
# Unfreezing last 3 = blocks 6, 7, 8.
UNFREEZE_LAST_N_BLOCKS = 3

WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
GRAD_CLIP_NORM = 2.0

USE_CLASS_WEIGHTS = True
RUN_EXACT_LEAKAGE_CHECK = True
STOP_ON_LEAKAGE = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Stable/reproducible run.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATA AUDIT
# ============================================================

def list_images(root: Path):
    return [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]


def sha1_file(path: Path, chunk_size=1024 * 1024):
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_dataset_audit():
    print("\n" + "=" * 72)
    print("DATASET AUDIT")
    print("=" * 72)

    split_dirs = {
        "train": TRAIN_DIR,
        "validation": VAL_DIR,
        "test": TEST_DIR,
    }

    records = []
    corrupt = []

    for split_name, split_dir in split_dirs.items():
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing dataset folder: {split_dir}")

        image_files = list_images(split_dir)

        for path in tqdm(image_files, desc=f"Audit {split_name}", leave=False):
            try:
                with Image.open(path) as img:
                    img.verify()

                records.append({
                    "split": split_name,
                    "path": str(path),
                    "sha1": sha1_file(path),
                })

            except (UnidentifiedImageError, OSError, ValueError) as e:
                corrupt.append({
                    "split": split_name,
                    "path": str(path),
                    "error": str(e),
                })

    df = pd.DataFrame(records)

    print("\nImage counts:")
    print(df.groupby("split").size().to_string())

    if corrupt:
        corrupt_path = OUTPUT_DIR / "corrupt_images.csv"
        pd.DataFrame(corrupt).to_csv(corrupt_path, index=False)
        raise RuntimeError(
            f"Corrupt images found. See:\n{corrupt_path}"
        )

    duplicate_rows = []

    for image_hash, group in df.groupby("sha1"):
        splits = sorted(group["split"].unique().tolist())

        if len(splits) > 1:
            for _, row in group.iterrows():
                duplicate_rows.append({
                    "sha1": image_hash,
                    "split": row["split"],
                    "path": row["path"],
                    "appears_in_splits": ",".join(splits),
                })

    if duplicate_rows:
        duplicate_df = pd.DataFrame(duplicate_rows)
        duplicate_path = OUTPUT_DIR / "cross_split_duplicates.csv"
        duplicate_df.to_csv(duplicate_path, index=False)

        n_hashes = duplicate_df["sha1"].nunique()
        print(f"\nWARNING: {n_hashes} exact image(s) occur across splits.")
        print(f"Report: {duplicate_path}")

        if STOP_ON_LEAKAGE:
            raise RuntimeError(
                "Cross-split leakage detected. Training stopped."
            )
    else:
        print("\nNo exact cross-split duplicates detected.")

    print("=" * 72)


# ============================================================
# TRANSFORMS
# ============================================================

def build_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.75, 1.0),
            ratio=(0.85, 1.15),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(12),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.04, 0.04),
            scale=(0.96, 1.04),
        ),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(
            p=0.12,
            scale=(0.02, 0.08),
            ratio=(0.5, 2.0),
            value="random",
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, eval_transform


# ============================================================
# DATASETS / LOADERS
# ============================================================

def build_data():
    train_transform, eval_transform = build_transforms()

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=eval_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=eval_transform)

    if train_dataset.classes != val_dataset.classes:
        raise RuntimeError(
            "Train and validation class-folder names do not match."
        )

    if train_dataset.classes != test_dataset.classes:
        raise RuntimeError(
            "Train and test class-folder names do not match."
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


def build_class_weights(train_dataset, device):
    counts = Counter(train_dataset.targets)
    total = len(train_dataset)
    n_classes = len(train_dataset.classes)

    weights = []

    for class_idx in range(n_classes):
        count = max(counts[class_idx], 1)
        weight = total / (n_classes * count)
        weights.append(weight)

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

    # Dataset is already fairly balanced. Avoid extreme reweighting.
    return torch.clamp(weights, min=0.70, max=1.40)


# ============================================================
# MODEL
# ============================================================

def build_model(num_classes: int, pretrained: bool):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None

    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes,
    )

    return model


def freeze_backbone(model):
    for p in model.features.parameters():
        p.requires_grad = False

    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(model, last_n_blocks: int):
    for p in model.features.parameters():
        p.requires_grad = False

    n_blocks = len(model.features)
    start_idx = max(0, n_blocks - last_n_blocks)

    for block in model.features[start_idx:]:
        for p in block.parameters():
            p.requires_grad = True

    for p in model.classifier.parameters():
        p.requires_grad = True

    return start_idx


def freeze_batchnorm_running_stats(model):
    # For this relatively small dataset, keep pretrained BN running
    # statistics fixed during both stages.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    return total, trainable


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(labels, predictions):
    y_true = labels.numpy()
    y_pred = predictions.numpy()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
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
    stage_name,
):
    model.train()
    freeze_batchnorm_running_stats(model)

    use_amp = device.type == "cuda"

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    progress = tqdm(
        loader,
        desc=f"{stage_name} Train",
        leave=False,
    )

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
            [p for p in model.parameters() if p.requires_grad],
            GRAD_CLIP_NORM,
        )

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        predictions = logits.argmax(dim=1)

        all_labels.append(labels.detach().cpu())
        all_predictions.append(predictions.detach().cpu())

        progress.set_postfix(loss=f"{loss.item():.4f}")

    labels_cpu = torch.cat(all_labels)
    predictions_cpu = torch.cat(all_predictions)

    metrics = calculate_metrics(labels_cpu, predictions_cpu)
    metrics["loss"] = running_loss / len(loader.dataset)

    return metrics


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    use_amp = device.type == "cuda"

    running_loss = 0.0
    all_labels = []
    all_predictions = []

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

        predictions = logits.argmax(dim=1)

        all_labels.append(labels.cpu())
        all_predictions.append(predictions.cpu())

    labels_cpu = torch.cat(all_labels)
    predictions_cpu = torch.cat(all_predictions)

    metrics = calculate_metrics(labels_cpu, predictions_cpu)
    metrics["loss"] = running_loss / len(loader.dataset)

    return metrics


# ============================================================
# CHECKPOINTS
# ============================================================

def save_checkpoint(
    path,
    model,
    class_names,
    global_epoch,
    stage_name,
    val_metrics,
    temperature=1.0,
):
    torch.save(
        {
            "architecture": "efficientnet_b0",
            "model_state_dict": model.state_dict(),
            "class_names": list(class_names),
            "global_epoch": int(global_epoch),
            "stage": stage_name,
            "val_metrics": val_metrics,
            "image_size": IMAGE_SIZE,
            "normalize_mean": IMAGENET_MEAN,
            "normalize_std": IMAGENET_STD,
            "temperature": float(temperature),
        },
        path,
    )


def load_checkpoint(path, device):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    class_names = checkpoint["class_names"]

    model = build_model(
        num_classes=len(class_names),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    return model, checkpoint


# ============================================================
# STAGE RUNNER
# ============================================================

def run_stage(
    *,
    stage_name,
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    device,
    class_names,
    max_epochs,
    patience,
    start_global_epoch,
    best_model_path,
    history,
):
    best_f1 = -math.inf
    no_improvement = 0
    last_global_epoch = start_global_epoch

    for local_epoch in range(1, max_epochs + 1):
        global_epoch = start_global_epoch + local_epoch
        last_global_epoch = global_epoch

        print("\n" + "=" * 72)
        print(f"{stage_name} | EPOCH {local_epoch}/{max_epochs}")
        print("=" * 72)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            stage_name,
        )

        val_metrics = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        scheduler.step(val_metrics["macro_f1"])

        learning_rates = [
            group["lr"]
            for group in optimizer.param_groups
        ]

        history.append({
            "global_epoch": global_epoch,
            "stage": stage_name,
            "stage_epoch": local_epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "learning_rates": ",".join(
                f"{lr:.10f}" for lr in learning_rates
            ),
        })

        pd.DataFrame(history).to_csv(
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

        print(
            "LR=" + ", ".join(
                f"{lr:.8f}" for lr in learning_rates
            )
        )

        if val_metrics["macro_f1"] > best_f1 + 1e-5:
            best_f1 = val_metrics["macro_f1"]
            no_improvement = 0

            save_checkpoint(
                best_model_path,
                model,
                class_names,
                global_epoch,
                stage_name,
                val_metrics,
            )

            print(
                f"BEST {stage_name} MODEL UPDATED: "
                f"Val macro-F1={best_f1*100:.2f}%"
            )

        else:
            no_improvement += 1
            print(
                f"No improvement for "
                f"{no_improvement}/{patience} epoch(s)."
            )

        if no_improvement >= patience:
            print(f"\n{stage_name} early stopping triggered.")
            break

    return history, last_global_epoch, best_f1


# ============================================================
# PREDICTION / TEMPERATURE CALIBRATION
# ============================================================

@torch.no_grad()
def predict_loader(model, loader, device, temperature=1.0):
    model.eval()

    use_amp = device.type == "cuda"

    all_logits = []
    all_labels = []

    for images, labels in tqdm(
        loader,
        desc="Evaluating",
        leave=False,
    ):
        images = images.to(device, non_blocking=True)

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
    probabilities = torch.softmax(calibrated_logits, dim=1)
    predictions = probabilities.argmax(dim=1)

    return logits, labels, probabilities, predictions


def fit_temperature(logits, labels):
    logits = logits.float()
    labels = labels.long()

    log_temperature = torch.zeros(1, requires_grad=True)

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

    return float(np.clip(temperature, 0.25, 5.0))


# ============================================================
# FINAL EVALUATION
# ============================================================

def save_evaluation(
    *,
    model,
    loader,
    dataset,
    device,
    class_names,
    split_name,
    temperature,
):
    logits, labels, probabilities, predictions = predict_loader(
        model,
        loader,
        device,
        temperature=temperature,
    )

    metrics = calculate_metrics(labels, predictions)

    top_k = min(5, len(class_names))

    topk_indices = probabilities.topk(
        top_k,
        dim=1,
    ).indices

    topk_accuracy = (
        (topk_indices == labels.unsqueeze(1))
        .any(dim=1)
        .float()
        .mean()
        .item()
    )

    metrics["top5_accuracy"] = float(topk_accuracy)

    y_true = labels.numpy()
    y_pred = predictions.numpy()

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / f"{split_name}_classification_report.csv"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    np.save(
        OUTPUT_DIR / f"{split_name}_confusion_matrix.npy",
        cm,
    )

    fig, ax = plt.subplots(figsize=(18, 16))

    image = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted class",
        ylabel="True class",
        title=f"{split_name.title()} Confusion Matrix",
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=90,
        fontsize=7,
    )
    plt.setp(
        ax.get_yticklabels(),
        fontsize=7,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{split_name}_confusion_matrix.png",
        dpi=220,
    )

    plt.close(fig)

    confidences = probabilities.max(dim=1).values
    rows = []

    for i, (image_path, true_idx) in enumerate(dataset.samples):
        pred_idx = int(predictions[i].item())

        values, indices = probabilities[i].topk(top_k)

        row = {
            "path": image_path,
            "true_class": class_names[int(true_idx)],
            "predicted_class": class_names[pred_idx],
            "confidence": float(confidences[i].item()),
            "correct": bool(pred_idx == int(true_idx)),
        }

        for rank in range(top_k):
            row[f"top{rank+1}_class"] = class_names[
                int(indices[rank].item())
            ]
            row[f"top{rank+1}_probability"] = float(
                values[rank].item()
            )

        rows.append(row)

    prediction_df = pd.DataFrame(rows)

    prediction_df.to_csv(
        OUTPUT_DIR / f"{split_name}_predictions.csv",
        index=False,
    )

    mistakes_df = prediction_df[
        prediction_df["correct"] == False
    ]

    mistakes_df.to_csv(
        OUTPUT_DIR / f"{split_name}_mistakes.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / f"{split_name}_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{split_name.upper()} RESULTS")
    print("-" * 50)
    print(f"Accuracy:       {metrics['accuracy']*100:.2f}%")
    print(f"Macro F1:       {metrics['macro_f1']*100:.2f}%")
    print(f"Weighted F1:    {metrics['weighted_f1']*100:.2f}%")
    print(f"Top-{top_k} Accuracy: {metrics['top5_accuracy']*100:.2f}%")
    print(f"Mistakes:       {len(mistakes_df)} / {len(dataset)}")

    return metrics


# ============================================================
# PLOTS
# ============================================================

def save_training_curves(history_df):
    # Accuracy
    fig = plt.figure(figsize=(9, 6))
    plt.plot(
        history_df["global_epoch"],
        history_df["train_accuracy"],
        label="Train Accuracy",
    )
    plt.plot(
        history_df["global_epoch"],
        history_df["val_accuracy"],
        label="Validation Accuracy",
    )
    plt.xlabel("Global Epoch")
    plt.ylabel("Accuracy")
    plt.title("EfficientNet-B0 Accuracy")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "accuracy_curve.png", dpi=220)
    plt.close(fig)

    # Macro F1
    fig = plt.figure(figsize=(9, 6))
    plt.plot(
        history_df["global_epoch"],
        history_df["train_macro_f1"],
        label="Train Macro F1",
    )
    plt.plot(
        history_df["global_epoch"],
        history_df["val_macro_f1"],
        label="Validation Macro F1",
    )
    plt.xlabel("Global Epoch")
    plt.ylabel("Macro F1")
    plt.title("EfficientNet-B0 Macro F1")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "macro_f1_curve.png", dpi=220)
    plt.close(fig)

    # Loss
    fig = plt.figure(figsize=(9, 6))
    plt.plot(
        history_df["global_epoch"],
        history_df["train_loss"],
        label="Train Loss",
    )
    plt.plot(
        history_df["global_epoch"],
        history_df["val_loss"],
        label="Validation Loss",
    )
    plt.xlabel("Global Epoch")
    plt.ylabel("Loss")
    plt.title("EfficientNet-B0 Loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=220)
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
    print("EFFICIENTNET-B0 TRANSFER LEARNING")
    print("=" * 72)
    print(f"Device:       {device}")

    if device.type == "cuda":
        print(f"GPU:          {torch.cuda.get_device_name(0)}")

    print(f"Image size:   {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Batch size:   {BATCH_SIZE}")
    print(f"Data:         {DATA_DIR}")
    print(f"Output:       {OUTPUT_DIR}")
    print("=" * 72)

    if RUN_EXACT_LEAKAGE_CHECK:
        run_dataset_audit()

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

    print(f"\nClasses:      {num_classes}")
    print(f"Train images: {len(train_dataset)}")
    print(f"Val images:   {len(val_dataset)}")
    print(f"Test images:  {len(test_dataset)}")

    print("\nLoading ImageNet pretrained EfficientNet-B0...")
    print("The first run may download pretrained weights.")

    model = build_model(
        num_classes=num_classes,
        pretrained=True,
    ).to(device)

    class_weights = None

    if USE_CLASS_WEIGHTS:
        class_weights = build_class_weights(
            train_dataset,
            device,
        )

        pd.DataFrame({
            "class": class_names,
            "weight": class_weights.detach().cpu().numpy(),
        }).to_csv(
            OUTPUT_DIR / "class_weights.csv",
            index=False,
        )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
    )

    history = []
    start_time = time.time()

    # ========================================================
    # STAGE 1
    # ========================================================

    print("\n" + "=" * 72)
    print("STAGE 1: TRAIN NEW CLASSIFIER")
    print("=" * 72)

    freeze_backbone(model)

    total_params, trainable_params = count_parameters(model)

    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    stage1_optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=STAGE1_LR,
        weight_decay=WEIGHT_DECAY,
    )

    stage1_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        stage1_optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    stage1_path = OUTPUT_DIR / "best_stage1_model.pth"

    history, global_epoch, stage1_best_f1 = run_stage(
        stage_name="STAGE1",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=stage1_optimizer,
        scheduler=stage1_scheduler,
        scaler=scaler,
        device=device,
        class_names=class_names,
        max_epochs=STAGE1_EPOCHS,
        patience=STAGE1_PATIENCE,
        start_global_epoch=0,
        best_model_path=stage1_path,
        history=history,
    )

    # ========================================================
    # STAGE 2
    # ========================================================

    print("\n" + "=" * 72)
    print("STAGE 2: FINE-TUNE UPPER EFFICIENTNET BLOCKS")
    print("=" * 72)

    model, _ = load_checkpoint(
        stage1_path,
        device,
    )

    start_idx = unfreeze_last_blocks(
        model,
        UNFREEZE_LAST_N_BLOCKS,
    )

    total_params, trainable_params = count_parameters(model)

    print(
        f"Unfrozen EfficientNet feature blocks: "
        f"{start_idx} to {len(model.features)-1}"
    )
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    backbone_params = []

    for block in model.features[start_idx:]:
        backbone_params.extend(
            [p for p in block.parameters() if p.requires_grad]
        )

    classifier_params = [
        p for p in model.classifier.parameters()
        if p.requires_grad
    ]

    stage2_optimizer = optim.AdamW(
        [
            {
                "params": backbone_params,
                "lr": STAGE2_BACKBONE_LR,
            },
            {
                "params": classifier_params,
                "lr": STAGE2_CLASSIFIER_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    stage2_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        stage2_optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
    )

    best_model_path = OUTPUT_DIR / "best_efficientnet_b0.pth"

    history, final_global_epoch, stage2_best_f1 = run_stage(
        stage_name="STAGE2",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=stage2_optimizer,
        scheduler=stage2_scheduler,
        scaler=scaler,
        device=device,
        class_names=class_names,
        max_epochs=STAGE2_EPOCHS,
        patience=STAGE2_PATIENCE,
        start_global_epoch=global_epoch,
        best_model_path=best_model_path,
        history=history,
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        OUTPUT_DIR / "training_history.csv",
        index=False,
    )

    save_training_curves(history_df)

    # ========================================================
    # LOAD BEST MODEL + CALIBRATE
    # ========================================================

    print("\n" + "=" * 72)
    print("LOADING BEST EFFICIENTNET MODEL")
    print("=" * 72)

    best_model, best_checkpoint = load_checkpoint(
        best_model_path,
        device,
    )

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

    best_checkpoint["temperature"] = temperature

    torch.save(
        best_checkpoint,
        best_model_path,
    )

    # ========================================================
    # FINAL VALIDATION / TEST
    # ========================================================

    validation_metrics = save_evaluation(
        model=best_model,
        loader=val_loader,
        dataset=val_dataset,
        device=device,
        class_names=class_names,
        split_name="validation",
        temperature=temperature,
    )

    test_metrics = save_evaluation(
        model=best_model,
        loader=test_loader,
        dataset=test_dataset,
        device=device,
        class_names=class_names,
        split_name="test",
        temperature=temperature,
    )

    elapsed_minutes = (time.time() - start_time) / 60.0

    summary = {
        "architecture": "EfficientNet-B0",
        "pretrained": True,
        "num_classes": num_classes,
        "train_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "test_images": len(test_dataset),
        "stage1_best_val_macro_f1": float(stage1_best_f1),
        "stage2_best_val_macro_f1": float(stage2_best_f1),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "temperature": float(temperature),
        "training_minutes": float(elapsed_minutes),
        "best_model": str(best_model_path),
    }

    with open(
        OUTPUT_DIR / "run_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)
    print(f"Best model: {best_model_path}")
    print(f"Outputs:    {OUTPUT_DIR}")
    print(f"Time:       {elapsed_minutes:.1f} minutes")
    print("=" * 72)


if __name__ == "__main__":
    main()
