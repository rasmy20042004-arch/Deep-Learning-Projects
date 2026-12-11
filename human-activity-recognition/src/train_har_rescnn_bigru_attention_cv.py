# train_har_rescnn_bigru_attention_cv.py
# ============================================================
# RESEARCH-GRADE UCI HAR TRAINING PIPELINE
#
# Model:
#   Residual 1D CNN -> 2-layer BiGRU -> Attention/Mean/Max Pool
#
# Validation:
#   5-fold SUBJECT-WISE GroupKFold
#
# Final training:
#   - Official UCI TEST split is NEVER opened here.
#   - Best epoch is selected independently in each fold.
#   - Median best epoch across folds is used for final retraining.
#   - Final model is retrained from scratch on ALL official TRAIN data.
#
# Outputs:
#   HAR_CV_Results/
#     cv_summary.csv
#     cv_summary.json
#     fold_1_history.csv ... fold_5_history.csv
#     final_retrain_history.csv
#     har_rescnn_bigru_attention_final.pth
# ============================================================

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_DIR = str(Path(__file__).resolve().parents[1] / "data" / "UCI HAR Dataset")

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "runs" / "HAR_CV_Results"
CHECKPOINT_PATH = OUTPUT_DIR / "har_rescnn_bigru_attention_final.pth"

SEED = 42
N_SPLITS = 5

BATCH_SIZE = 64
MAX_EPOCHS = 80
EARLY_STOPPING_PATIENCE = 12

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0

NUM_WORKERS = 0
PIN_MEMORY = True

# Training-only augmentation
USE_AUGMENTATION = True
JITTER_STD = 0.010
SCALE_MIN = 0.98
SCALE_MAX = 1.02
MAX_TIME_SHIFT = 2

# Model
STEM_CHANNELS = 64
CNN_CHANNELS = 128
GRU_HIDDEN_SIZE = 128
GRU_NUM_LAYERS = 2
CNN_DROPOUT = 0.20
GRU_DROPOUT = 0.30
CLASSIFIER_DROPOUT = 0.30

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# 3. DATA LOADING
# ============================================================

def load_signals(dataset_dir: str, split: str) -> np.ndarray:
    signal_dir = Path(dataset_dir) / split / "Inertial Signals"

    channels = []
    for signal in SIGNALS:
        path = signal_dir / f"{signal}_{split}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        values = np.loadtxt(path, dtype=np.float32)
        channels.append(values)

    X = np.stack(channels, axis=-1)
    return X.astype(np.float32)


def load_labels(dataset_dir: str, split: str) -> np.ndarray:
    path = Path(dataset_dir) / split / f"y_{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    return np.loadtxt(path, dtype=np.int64) - 1


def load_subjects(dataset_dir: str, split: str) -> np.ndarray:
    path = Path(dataset_dir) / split / f"subject_{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    return np.loadtxt(path, dtype=np.int64)


def load_activity_names(dataset_dir: str) -> list[str]:
    path = Path(dataset_dir) / "activity_labels.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    labels = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                labels[int(parts[0])] = parts[1]

    return [labels[i] for i in sorted(labels)]


# ============================================================
# 4. NORMALIZATION
# ============================================================

def compute_channel_stats(X: np.ndarray):
    mean = X.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = X.std(axis=(0, 1), keepdims=True).astype(np.float32) + 1e-8
    return mean, std


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return ((X - mean) / std).astype(np.float32)


# ============================================================
# 5. DATASET + TRAINING-ONLY AUGMENTATION
# ============================================================

class HARDataset(Dataset):
    def __init__(
        self,
        X,
        y,
        augment=False,
        jitter_std=0.01,
        scale_min=0.98,
        scale_max=1.02,
        max_time_shift=2,
    ):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

        self.augment = augment
        self.jitter_std = jitter_std
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.max_time_shift = max_time_shift

    def __len__(self):
        return len(self.X)

    def _augment(self, x):
        # Small Gaussian sensor noise
        if self.jitter_std > 0:
            x = x + torch.randn_like(x) * self.jitter_std

        # Small channel-wise scaling
        scales = torch.empty(
            x.shape[1], dtype=x.dtype, device=x.device
        ).uniform_(self.scale_min, self.scale_max)
        x = x * scales.unsqueeze(0)

        # Small non-circular time shift
        if self.max_time_shift > 0:
            shift = random.randint(-self.max_time_shift, self.max_time_shift)

            if shift > 0:
                original = x.clone()
                x[shift:] = original[:-shift]
                x[:shift] = original[0]

            elif shift < 0:
                k = abs(shift)
                original = x.clone()
                x[:-k] = original[k:]
                x[-k:] = original[-1]

        return x

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.y[idx]

        if self.augment:
            x = self._augment(x)

        return x, y


# ============================================================
# 6. MODEL COMPONENTS
# ============================================================

class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.20):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=5,
            padding=2,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)

        return out


class AttentionPooling(nn.Module):
    """
    Learns one attention weight for each timestep.
    Input:  (B, T, D)
    Output: (B, D)
    """
    def __init__(self, feature_dim):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.Tanh(),
            nn.Linear(feature_dim // 2, 1),
        )

    def forward(self, x):
        scores = self.attention(x).squeeze(-1)   # (B, T)
        weights = torch.softmax(scores, dim=1)   # (B, T)

        pooled = torch.sum(
            x * weights.unsqueeze(-1),
            dim=1,
        )

        return pooled, weights


class ResCNNBiGRUAttention(nn.Module):
    def __init__(
        self,
        num_classes,
        input_channels=9,
        stem_channels=64,
        cnn_channels=128,
        gru_hidden_size=128,
        gru_num_layers=2,
        cnn_dropout=0.20,
        gru_dropout=0.30,
        classifier_dropout=0.30,
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels,
                stem_channels,
                kernel_size=5,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm1d(stem_channels),
            nn.ReLU(),
        )

        self.res1 = ResidualConvBlock(
            stem_channels,
            cnn_channels,
            dropout=cnn_dropout,
        )

        self.res2 = ResidualConvBlock(
            cnn_channels,
            cnn_channels,
            dropout=cnn_dropout,
        )

        self.bigru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if gru_num_layers > 1 else 0.0,
        )

        temporal_dim = gru_hidden_size * 2

        self.attention_pool = AttentionPooling(
            temporal_dim
        )

        # attention + mean + max
        classifier_input = temporal_dim * 3

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, 256),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),

            nn.Linear(128, num_classes),
        )

    def forward(self, x, return_attention=False):
        # Input: (B, T, C)
        x = x.transpose(1, 2)  # -> (B, C, T)

        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)

        x = x.transpose(1, 2)  # -> (B, T, features)

        x, _ = self.bigru(x)

        attention_pool, attention_weights = self.attention_pool(x)
        mean_pool = x.mean(dim=1)
        max_pool = x.max(dim=1).values

        features = torch.cat(
            [attention_pool, mean_pool, max_pool],
            dim=1,
        )

        logits = self.classifier(features)

        if return_attention:
            return logits, attention_weights

        return logits


def build_model(num_classes: int):
    return ResCNNBiGRUAttention(
        num_classes=num_classes,
        input_channels=len(SIGNALS),
        stem_channels=STEM_CHANNELS,
        cnn_channels=CNN_CHANNELS,
        gru_hidden_size=GRU_HIDDEN_SIZE,
        gru_num_layers=GRU_NUM_LAYERS,
        cnn_dropout=CNN_DROPOUT,
        gru_dropout=GRU_DROPOUT,
        classifier_dropout=CLASSIFIER_DROPOUT,
    )


# ============================================================
# 7. TRAINING FUNCTIONS
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):
    model.train()

    total_loss = 0.0
    all_true = []
    all_pred = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(
            device,
            non_blocking=True,
        )
        y_batch = y_batch.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP_NORM,
        )

        optimizer.step()

        total_loss += (
            loss.item() * X_batch.size(0)
        )

        preds = logits.argmax(dim=1)

        all_true.extend(
            y_batch.detach().cpu().numpy()
        )
        all_pred.extend(
            preds.detach().cpu().numpy()
        )

    loss = total_loss / len(loader.dataset)
    acc = accuracy_score(
        all_true,
        all_pred,
    )
    macro_f1 = f1_score(
        all_true,
        all_pred,
        average="macro",
        zero_division=0,
    )

    return loss, acc, macro_f1


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    total_loss = 0.0
    all_true = []
    all_pred = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(
            device,
            non_blocking=True,
        )
        y_batch = y_batch.to(
            device,
            non_blocking=True,
        )

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        total_loss += (
            loss.item() * X_batch.size(0)
        )

        preds = logits.argmax(dim=1)

        all_true.extend(
            y_batch.cpu().numpy()
        )
        all_pred.extend(
            preds.cpu().numpy()
        )

    loss = total_loss / len(loader.dataset)

    acc = accuracy_score(
        all_true,
        all_pred,
    )

    macro_f1 = f1_score(
        all_true,
        all_pred,
        average="macro",
        zero_division=0,
    )

    return loss, acc, macro_f1


# ============================================================
# 8. ONE SUBJECT-WISE CV FOLD
# ============================================================

def run_fold(
    fold_number,
    train_idx,
    val_idx,
    X_all,
    y_all,
    subjects_all,
    class_names,
    device,
):
    # Different but deterministic seed per fold.
    set_seed(SEED + fold_number)

    fold_dir = OUTPUT_DIR / f"fold_{fold_number}"
    fold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    X_train_raw = X_all[train_idx]
    y_train = y_all[train_idx]

    X_val_raw = X_all[val_idx]
    y_val = y_all[val_idx]

    train_subjects = sorted(
        np.unique(subjects_all[train_idx]).tolist()
    )
    val_subjects = sorted(
        np.unique(subjects_all[val_idx]).tolist()
    )

    # No subject overlap is allowed.
    overlap = (
        set(train_subjects)
        .intersection(set(val_subjects))
    )
    if overlap:
        raise RuntimeError(
            f"Subject leakage detected in fold {fold_number}: {overlap}"
        )

    # TRAIN-ONLY statistics for this fold.
    mean, std = compute_channel_stats(
        X_train_raw
    )

    X_train = normalize(
        X_train_raw,
        mean,
        std,
    )
    X_val = normalize(
        X_val_raw,
        mean,
        std,
    )

    train_ds = HARDataset(
        X_train,
        y_train,
        augment=USE_AUGMENTATION,
        jitter_std=JITTER_STD,
        scale_min=SCALE_MIN,
        scale_max=SCALE_MAX,
        max_time_shift=MAX_TIME_SHIFT,
    )

    val_ds = HARDataset(
        X_val,
        y_val,
        augment=False,
    )

    loader_common = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": (
            PIN_MEMORY
            and device.type == "cuda"
        ),
    }

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        **loader_common,
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **loader_common,
    )

    model = build_model(
        len(class_names)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=4,
        )
    )

    best_f1 = -1.0
    best_acc = -1.0
    best_epoch = 1
    best_state = None

    epochs_without_improvement = 0
    history = []

    print("\n" + "=" * 72)
    print(f"FOLD {fold_number}/{N_SPLITS}")
    print("=" * 72)
    print("Train subjects:", train_subjects)
    print("Val subjects  :", val_subjects)
    print("Train windows :", len(train_idx))
    print("Val windows   :", len(val_idx))

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):
        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_loss, val_acc, val_f1 = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        history.append({
            "fold": fold_number,
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
        })

        print(
            f"Epoch {epoch:03d} | "
            f"LR {current_lr:.2e} | "
            f"Train Acc {train_acc:.4f} "
            f"F1 {train_f1:.4f} | "
            f"Val Acc {val_acc:.4f} "
            f"F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1 + 1e-6:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v
                in model.state_dict().items()
            }

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        scheduler.step(val_f1)

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print(
                f"Early stopping at epoch {epoch}."
            )
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(
        fold_dir / "history.csv",
        index=False,
    )

    # Save the fold-best checkpoint too.
    fold_checkpoint = {
        "model_state_dict": best_state,
        "fold": fold_number,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_acc,
        "best_val_macro_f1": best_f1,
        "train_subjects": train_subjects,
        "validation_subjects": val_subjects,
        "channel_mean": torch.tensor(
            mean.reshape(-1),
            dtype=torch.float32,
        ),
        "channel_std": torch.tensor(
            std.reshape(-1),
            dtype=torch.float32,
        ),
        "class_names": class_names,
    }

    torch.save(
        fold_checkpoint,
        fold_dir / "best_fold_model.pth",
    )

    return {
        "fold": fold_number,
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(best_acc),
        "best_val_macro_f1": float(best_f1),
        "train_subjects": train_subjects,
        "validation_subjects": val_subjects,
        "train_windows": int(len(train_idx)),
        "validation_windows": int(len(val_idx)),
    }


# ============================================================
# 9. FINAL TRAINING ON ALL OFFICIAL TRAIN DATA
# ============================================================

def final_retrain(
    X_all,
    y_all,
    class_names,
    selected_epochs,
    cv_summary,
    device,
):
    print("\n" + "=" * 72)
    print("FINAL RETRAIN ON ALL OFFICIAL TRAIN DATA")
    print("=" * 72)
    print("Selected final epochs:", selected_epochs)

    set_seed(SEED)

    mean, std = compute_channel_stats(
        X_all
    )

    X_all_normalized = normalize(
        X_all,
        mean,
        std,
    )

    train_ds = HARDataset(
        X_all_normalized,
        y_all,
        augment=USE_AUGMENTATION,
        jitter_std=JITTER_STD,
        scale_min=SCALE_MIN,
        scale_max=SCALE_MAX,
        max_time_shift=MAX_TIME_SHIFT,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(
            PIN_MEMORY
            and device.type == "cuda"
        ),
    )

    model = build_model(
        len(class_names)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Fixed cosine schedule because the number of epochs is now fixed.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, selected_epochs),
        eta_min=LEARNING_RATE * 0.1,
    )

    history = []

    for epoch in range(
        1,
        selected_epochs + 1,
    ):
        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        history.append({
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
        })

        print(
            f"Final Epoch {epoch:03d}/{selected_epochs} | "
            f"LR {current_lr:.2e} | "
            f"Loss {train_loss:.4f} | "
            f"Acc {train_acc:.4f} | "
            f"F1 {train_f1:.4f}"
        )

        scheduler.step()

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "final_retrain_history.csv",
        index=False,
    )

    model_config = {
        "input_channels": len(SIGNALS),
        "stem_channels": STEM_CHANNELS,
        "cnn_channels": CNN_CHANNELS,
        "gru_hidden_size": GRU_HIDDEN_SIZE,
        "gru_num_layers": GRU_NUM_LAYERS,
        "cnn_dropout": CNN_DROPOUT,
        "gru_dropout": GRU_DROPOUT,
        "classifier_dropout": CLASSIFIER_DROPOUT,
        "num_classes": len(class_names),
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "class_names": class_names,
        "signal_names": SIGNALS,

        "channel_mean": torch.tensor(
            mean.reshape(-1),
            dtype=torch.float32,
        ),
        "channel_std": torch.tensor(
            std.reshape(-1),
            dtype=torch.float32,
        ),

        "selected_final_epochs": int(selected_epochs),

        "cv_mean_accuracy": float(
            np.mean([
                row["best_val_accuracy"]
                for row in cv_summary
            ])
        ),
        "cv_std_accuracy": float(
            np.std([
                row["best_val_accuracy"]
                for row in cv_summary
            ])
        ),
        "cv_mean_macro_f1": float(
            np.mean([
                row["best_val_macro_f1"]
                for row in cv_summary
            ])
        ),
        "cv_std_macro_f1": float(
            np.std([
                row["best_val_macro_f1"]
                for row in cv_summary
            ])
        ),

        "cv_results": cv_summary,

        "training_config": {
            "seed": SEED,
            "n_splits": N_SPLITS,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip_norm": GRAD_CLIP_NORM,
            "use_augmentation": USE_AUGMENTATION,
            "jitter_std": JITTER_STD,
            "scale_min": SCALE_MIN,
            "scale_max": SCALE_MAX,
            "max_time_shift": MAX_TIME_SHIFT,
        },

        "dataset_dir_used": DATASET_DIR,
        "pytorch_version": torch.__version__,
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH,
    )

    print("\nFinal checkpoint saved:")
    print(CHECKPOINT_PATH)


# ============================================================
# 10. MAIN
# ============================================================

def main():
    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 72)
    print("UCI HAR - 5-FOLD SUBJECT-WISE CROSS-VALIDATION")
    print("Residual CNN + BiGRU + Attention")
    print("=" * 72)
    print("PyTorch:", torch.__version__)
    print("Device :", device)

    if device.type == "cuda":
        print(
            "GPU    :",
            torch.cuda.get_device_name(0),
        )

    print("\nLoading OFFICIAL TRAIN split only...")

    X = load_signals(
        DATASET_DIR,
        "train",
    )
    y = load_labels(
        DATASET_DIR,
        "train",
    )
    subjects = load_subjects(
        DATASET_DIR,
        "train",
    )
    class_names = load_activity_names(
        DATASET_DIR
    )

    if not (
        len(X) == len(y) == len(subjects)
    ):
        raise ValueError(
            "X, y, and subject counts do not match."
        )

    print("X shape  :", X.shape)
    print("y shape  :", y.shape)
    print(
        "Subjects :",
        sorted(np.unique(subjects).tolist()),
    )
    print(
        "Classes  :",
        class_names,
    )
    print("NaNs     :", int(np.isnan(X).sum()))
    print("Infs     :", int(np.isinf(X).sum()))

    group_kfold = GroupKFold(
        n_splits=N_SPLITS
    )

    cv_results = []

    for fold_number, (
        train_idx,
        val_idx,
    ) in enumerate(
        group_kfold.split(
            X,
            y,
            groups=subjects,
        ),
        start=1,
    ):
        result = run_fold(
            fold_number,
            train_idx,
            val_idx,
            X,
            y,
            subjects,
            class_names,
            device,
        )

        cv_results.append(result)

        # Free fold GPU memory before next fold.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # CV SUMMARY
    # --------------------------------------------------------
    cv_df = pd.DataFrame(cv_results)
    cv_df.to_csv(
        OUTPUT_DIR / "cv_summary.csv",
        index=False,
    )

    best_epochs = [
        row["best_epoch"]
        for row in cv_results
    ]

    accuracies = [
        row["best_val_accuracy"]
        for row in cv_results
    ]

    macro_f1s = [
        row["best_val_macro_f1"]
        for row in cv_results
    ]

    # Robust choice: median rather than max or mean.
    selected_epochs = max(
        1,
        int(round(np.median(best_epochs))),
    )

    summary = {
        "n_splits": N_SPLITS,
        "best_epochs": best_epochs,
        "selected_final_epochs_median": selected_epochs,

        "mean_validation_accuracy":
            float(np.mean(accuracies)),
        "std_validation_accuracy":
            float(np.std(accuracies)),

        "mean_validation_macro_f1":
            float(np.mean(macro_f1s)),
        "std_validation_macro_f1":
            float(np.std(macro_f1s)),

        "folds": cv_results,
        "official_test_used_during_training": False,
    }

    with open(
        OUTPUT_DIR / "cv_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=4,
        )

    print("\n" + "=" * 72)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 72)

    for row in cv_results:
        print(
            f"Fold {row['fold']} | "
            f"Best epoch {row['best_epoch']:3d} | "
            f"Val Acc {row['best_val_accuracy']:.4f} | "
            f"Val F1 {row['best_val_macro_f1']:.4f}"
        )

    print("\nBest epochs:", best_epochs)
    print(
        "Selected final epoch count (median):",
        selected_epochs,
    )
    print(
        f"Mean CV Accuracy: "
        f"{np.mean(accuracies):.4f} "
        f"± {np.std(accuracies):.4f}"
    )
    print(
        f"Mean CV Macro-F1: "
        f"{np.mean(macro_f1s):.4f} "
        f"± {np.std(macro_f1s):.4f}"
    )

    # --------------------------------------------------------
    # FINAL RETRAIN
    # --------------------------------------------------------
    final_retrain(
        X,
        y,
        class_names,
        selected_epochs,
        cv_results,
        device,
    )

    print("\n" + "=" * 72)
    print("TRAINING COMPLETE")
    print("=" * 72)
    print(
        "The official UCI TEST split was never opened."
    )
    print(
        "\nNext run:\n"
        "python test_har_rescnn_bigru_attention.py"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
