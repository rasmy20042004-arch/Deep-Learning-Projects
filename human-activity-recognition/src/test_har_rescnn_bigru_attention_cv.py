# test_har_rescnn_bigru_attention.py
# ============================================================
# OFFICIAL UCI HAR TEST FOR:
# Residual CNN + BiGRU + Attention
#
# Loads:
#   HAR_CV_Results/har_rescnn_bigru_attention_final.pth
#
# Evaluates:
#   Official UCI HAR TEST split exactly once per run.
#
# Saves:
#   accuracy / macro-F1 / classification report
#   raw & normalized confusion matrix
#   all predictions
#   all errors with confidence
#   per-subject accuracy & macro-F1
#   per-subject confusion matrices
#   sitting-vs-standing analysis
#   confidence analysis
# ============================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_DIR = str(Path(__file__).resolve().parents[1] / "data" / "UCI HAR Dataset")

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_RESULTS_DIR = (
    PROJECT_DIR / "runs" / "HAR_CV_Results"
)

CHECKPOINT_PATH = (
    TRAIN_RESULTS_DIR
    / "har_rescnn_bigru_attention_final.pth"
)

TEST_RESULTS_DIR = (
    TRAIN_RESULTS_DIR
    / "official_test"
)

BATCH_SIZE = 128
NUM_WORKERS = 0
PRINT_EACH_SAMPLE = False

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]


# ============================================================
# 2. DATA
# ============================================================

def load_signals(dataset_dir: str, split: str):
    signal_dir = (
        Path(dataset_dir)
        / split
        / "Inertial Signals"
    )

    channels = []

    for signal in SIGNALS:
        path = (
            signal_dir
            / f"{signal}_{split}.txt"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}"
            )

        channels.append(
            np.loadtxt(
                path,
                dtype=np.float32,
            )
        )

    return np.stack(
        channels,
        axis=-1,
    ).astype(np.float32)


def load_labels(dataset_dir: str, split: str):
    path = (
        Path(dataset_dir)
        / split
        / f"y_{split}.txt"
    )

    return (
        np.loadtxt(
            path,
            dtype=np.int64,
        )
        - 1
    )


def load_subjects(dataset_dir: str, split: str):
    path = (
        Path(dataset_dir)
        / split
        / f"subject_{split}.txt"
    )

    return np.loadtxt(
        path,
        dtype=np.int64,
    )


def normalize(X, mean, std):
    return (
        (X - mean) / std
    ).astype(np.float32)


class HARDataset(Dataset):
    def __init__(
        self,
        X,
        y,
        indices,
    ):
        self.X = torch.tensor(
            X,
            dtype=torch.float32,
        )
        self.y = torch.tensor(
            y,
            dtype=torch.long,
        )
        self.indices = torch.tensor(
            indices,
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.y[idx],
            self.indices[idx],
        )


# ============================================================
# 3. MODEL
# ============================================================

class ResidualConvBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        dropout=0.20,
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=5,
            padding=2,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(
            out_channels
        )

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(
            out_channels
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(
            dropout
        )

        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm1d(
                    out_channels
                ),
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
    def __init__(
        self,
        feature_dim,
    ):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(
                feature_dim,
                feature_dim // 2,
            ),
            nn.Tanh(),
            nn.Linear(
                feature_dim // 2,
                1,
            ),
        )

    def forward(self, x):
        scores = (
            self.attention(x)
            .squeeze(-1)
        )

        weights = torch.softmax(
            scores,
            dim=1,
        )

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
            nn.BatchNorm1d(
                stem_channels
            ),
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
            dropout=(
                gru_dropout
                if gru_num_layers > 1
                else 0.0
            ),
        )

        temporal_dim = (
            gru_hidden_size * 2
        )

        self.attention_pool = (
            AttentionPooling(
                temporal_dim
            )
        )

        classifier_input = (
            temporal_dim * 3
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                classifier_input,
                256,
            ),
            nn.ReLU(),
            nn.Dropout(
                classifier_dropout
            ),

            nn.Linear(
                256,
                128,
            ),
            nn.ReLU(),
            nn.Dropout(
                classifier_dropout
            ),

            nn.Linear(
                128,
                num_classes,
            ),
        )

    def forward(
        self,
        x,
        return_attention=False,
    ):
        x = x.transpose(1, 2)

        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)

        x = x.transpose(1, 2)
        x, _ = self.bigru(x)

        att_pool, att_weights = (
            self.attention_pool(x)
        )

        mean_pool = x.mean(dim=1)
        max_pool = x.max(dim=1).values

        features = torch.cat(
            [
                att_pool,
                mean_pool,
                max_pool,
            ],
            dim=1,
        )

        logits = self.classifier(
            features
        )

        if return_attention:
            return logits, att_weights

        return logits


# ============================================================
# 4. PLOTTING
# ============================================================

def save_confusion_matrix(
    cm,
    class_names,
    title,
    save_path,
    value_format="d",
):
    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    image = ax.imshow(cm)

    ax.set_title(title)
    ax.set_xlabel(
        "Predicted Activity"
    )
    ax.set_ylabel(
        "Actual Activity"
    )

    ax.set_xticks(
        np.arange(
            len(class_names)
        )
    )
    ax.set_yticks(
        np.arange(
            len(class_names)
        )
    )

    ax.set_xticklabels(
        class_names,
        rotation=45,
        ha="right",
    )
    ax.set_yticklabels(
        class_names
    )

    fig.colorbar(
        image,
        ax=ax,
    )

    threshold = (
        cm.max() / 2.0
        if cm.size
        else 0
    )

    for i in range(
        cm.shape[0]
    ):
        for j in range(
            cm.shape[1]
        ):
            ax.text(
                j,
                i,
                format(
                    cm[i, j],
                    value_format,
                ),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                ),
                fontsize=8,
            )

    fig.tight_layout()

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 5. MAIN TEST
# ============================================================

def main():
    TEST_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    subject_cm_dir = (
        TEST_RESULTS_DIR
        / "subject_confusion_matrices"
    )
    subject_cm_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 72)
    print(
        "UCI HAR OFFICIAL TEST - "
        "Residual CNN + BiGRU + Attention"
    )
    print("=" * 72)
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU   :",
            torch.cuda.get_device_name(0),
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT_PATH}\n\n"
            "Run the CV training script first."
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    class_names = (
        checkpoint["class_names"]
    )
    config = (
        checkpoint["model_config"]
    )

    print("\nCheckpoint:")
    print(CHECKPOINT_PATH)

    print(
        "\nCV mean accuracy:",
        f'{checkpoint["cv_mean_accuracy"]:.4f}'
        f' ± {checkpoint["cv_std_accuracy"]:.4f}',
    )
    print(
        "CV mean Macro-F1:",
        f'{checkpoint["cv_mean_macro_f1"]:.4f}'
        f' ± {checkpoint["cv_std_macro_f1"]:.4f}',
    )
    print(
        "Final epochs:",
        checkpoint["selected_final_epochs"],
    )

    model = ResCNNBiGRUAttention(
        num_classes=config["num_classes"],
        input_channels=config["input_channels"],
        stem_channels=config["stem_channels"],
        cnn_channels=config["cnn_channels"],
        gru_hidden_size=config["gru_hidden_size"],
        gru_num_layers=config["gru_num_layers"],
        cnn_dropout=config["cnn_dropout"],
        gru_dropout=config["gru_dropout"],
        classifier_dropout=config["classifier_dropout"],
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    # --------------------------------------------------------
    # Official TEST split
    # --------------------------------------------------------
    X_raw = load_signals(
        DATASET_DIR,
        "test",
    )
    y = load_labels(
        DATASET_DIR,
        "test",
    )
    subjects = load_subjects(
        DATASET_DIR,
        "test",
    )

    mean = (
        checkpoint["channel_mean"]
        .cpu()
        .numpy()
        .reshape(1, 1, -1)
    )

    std = (
        checkpoint["channel_std"]
        .cpu()
        .numpy()
        .reshape(1, 1, -1)
    )

    X = normalize(
        X_raw,
        mean,
        std,
    )

    indices = np.arange(
        len(X)
    )

    dataset = HARDataset(
        X,
        y,
        indices,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    all_true = []
    all_pred = []
    all_conf = []
    all_indices = []

    with torch.no_grad():
        for (
            X_batch,
            y_batch,
            idx_batch,
        ) in loader:

            X_batch = X_batch.to(
                device,
                non_blocking=True,
            )

            logits = model(
                X_batch
            )

            probs = torch.softmax(
                logits,
                dim=1,
            )

            conf, pred = (
                probs.max(dim=1)
            )

            all_true.extend(
                y_batch.numpy()
            )
            all_pred.extend(
                pred.cpu().numpy()
            )
            all_conf.extend(
                conf.cpu().numpy()
            )
            all_indices.extend(
                idx_batch.numpy()
            )

    y_true = np.asarray(
        all_true
    )
    y_pred = np.asarray(
        all_pred
    )
    confidence = np.asarray(
        all_conf
    )
    indices = np.asarray(
        all_indices
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------
    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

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

    print("\n" + "=" * 72)
    print("FINAL OFFICIAL TEST RESULTS")
    print("=" * 72)

    print(
        f"Accuracy        : "
        f"{accuracy:.4f} "
        f"({accuracy:.2%})"
    )
    print(
        f"Macro Precision : "
        f"{macro_precision:.4f}"
    )
    print(
        f"Macro Recall    : "
        f"{macro_recall:.4f}"
    )
    print(
        f"Macro F1        : "
        f"{macro_f1:.4f}"
    )
    print(
        f"Weighted F1     : "
        f"{weighted_f1:.4f}"
    )

    metrics = {
        "test_samples":
            int(len(y_true)),
        "test_subjects":
            int(len(np.unique(subjects))),
        "accuracy":
            float(accuracy),
        "macro_precision":
            float(macro_precision),
        "macro_recall":
            float(macro_recall),
        "macro_f1":
            float(macro_f1),
        "weighted_f1":
            float(weighted_f1),
    }

    with open(
        TEST_RESULTS_DIR / "metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(
        "\nCLASSIFICATION REPORT\n"
    )
    print(report_text)

    with open(
        TEST_RESULTS_DIR
        / "classification_report.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(report_text)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        report_dict
    ).transpose().to_csv(
        TEST_RESULTS_DIR
        / "classification_report.csv"
    )

    # --------------------------------------------------------
    # Overall confusion matrices
    # --------------------------------------------------------
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(
            len(class_names)
        ),
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    ).to_csv(
        TEST_RESULTS_DIR
        / "confusion_matrix_raw.csv"
    )

    save_confusion_matrix(
        cm,
        class_names,
        (
            "UCI HAR Official Test "
            "Confusion Matrix\n"
            f"Accuracy={accuracy:.2%}, "
            f"Macro-F1={macro_f1:.4f}"
        ),
        TEST_RESULTS_DIR
        / "confusion_matrix_raw.png",
        "d",
    )

    row_sums = cm.sum(
        axis=1,
        keepdims=True,
    )

    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(
            cm,
            dtype=np.float64,
        ),
        where=row_sums != 0,
    )

    pd.DataFrame(
        cm_norm,
        index=class_names,
        columns=class_names,
    ).to_csv(
        TEST_RESULTS_DIR
        / "confusion_matrix_normalized.csv"
    )

    save_confusion_matrix(
        cm_norm,
        class_names,
        (
            "UCI HAR Official Test "
            "Normalized Confusion Matrix"
        ),
        TEST_RESULTS_DIR
        / "confusion_matrix_normalized.png",
        ".2f",
    )

    # --------------------------------------------------------
    # Prediction and error files
    # --------------------------------------------------------
    rows = []

    for idx, actual, pred, conf in zip(
        indices,
        y_true,
        y_pred,
        confidence,
    ):
        subject_id = int(
            subjects[idx]
        )

        rows.append({
            "sample_index":
                int(idx),
            "subject_id":
                subject_id,
            "actual_id":
                int(actual),
            "actual_activity":
                class_names[actual],
            "predicted_id":
                int(pred),
            "predicted_activity":
                class_names[pred],
            "confidence":
                float(conf),
            "correct":
                bool(actual == pred),
        })

        if PRINT_EACH_SAMPLE:
            print(
                f"{idx:4d} | "
                f"S{subject_id:02d} | "
                f"{class_names[actual]:<20} -> "
                f"{class_names[pred]:<20} | "
                f"{conf:.2%}"
            )

    predictions_df = pd.DataFrame(
        rows
    )

    predictions_df.to_csv(
        TEST_RESULTS_DIR
        / "all_predictions.csv",
        index=False,
    )

    errors_df = predictions_df[
        predictions_df["correct"] == False
    ].copy()

    errors_df.to_csv(
        TEST_RESULTS_DIR
        / "errors.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Confidence analysis
    # --------------------------------------------------------
    correct_mask = (
        y_true == y_pred
    )
    wrong_mask = (
        y_true != y_pred
    )

    confidence_summary = {
        "mean_confidence_all":
            float(
                confidence.mean()
            ),
        "mean_confidence_correct":
            float(
                confidence[
                    correct_mask
                ].mean()
            ),
        "mean_confidence_wrong":
            float(
                confidence[
                    wrong_mask
                ].mean()
            )
            if wrong_mask.any()
            else None,
        "wrong_predictions_over_90pct_confidence":
            int(
                np.sum(
                    wrong_mask
                    & (confidence >= 0.90)
                )
            ),
        "wrong_predictions_over_95pct_confidence":
            int(
                np.sum(
                    wrong_mask
                    & (confidence >= 0.95)
                )
            ),
    }

    with open(
        TEST_RESULTS_DIR
        / "confidence_analysis.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            confidence_summary,
            f,
            indent=4,
        )

    print("\nCONFIDENCE ANALYSIS")
    for key, value in (
        confidence_summary.items()
    ):
        print(
            f"{key}: {value}"
        )

    # --------------------------------------------------------
    # Per-subject metrics + per-subject confusion matrices
    # --------------------------------------------------------
    subject_rows = []

    subjects_for_predictions = (
        subjects[indices]
    )

    for subject_id in sorted(
        np.unique(subjects)
    ):
        mask = (
            subjects_for_predictions
            == subject_id
        )

        s_true = y_true[mask]
        s_pred = y_pred[mask]

        s_acc = accuracy_score(
            s_true,
            s_pred,
        )

        s_f1 = f1_score(
            s_true,
            s_pred,
            average="macro",
            zero_division=0,
        )

        subject_rows.append({
            "subject_id":
                int(subject_id),
            "samples":
                int(mask.sum()),
            "accuracy":
                float(s_acc),
            "macro_f1":
                float(s_f1),
        })

        s_cm = confusion_matrix(
            s_true,
            s_pred,
            labels=np.arange(
                len(class_names)
            ),
        )

        save_confusion_matrix(
            s_cm,
            class_names,
            (
                f"Subject {subject_id} "
                f"Confusion Matrix\n"
                f"Accuracy={s_acc:.2%}, "
                f"Macro-F1={s_f1:.4f}"
            ),
            subject_cm_dir
            / (
                f"subject_{subject_id:02d}"
                "_confusion_matrix.png"
            ),
            "d",
        )

    subject_df = pd.DataFrame(
        subject_rows
    )

    subject_df.to_csv(
        TEST_RESULTS_DIR
        / "subject_metrics.csv",
        index=False,
    )

    print(
        "\nPER-SUBJECT SUMMARY"
    )
    print(
        subject_df.to_string(
            index=False
        )
    )

    subject_summary = {
        "mean_subject_accuracy":
            float(
                subject_df[
                    "accuracy"
                ].mean()
            ),
        "std_subject_accuracy":
            float(
                subject_df[
                    "accuracy"
                ].std(ddof=0)
            ),
        "worst_subject_accuracy":
            float(
                subject_df[
                    "accuracy"
                ].min()
            ),
        "best_subject_accuracy":
            float(
                subject_df[
                    "accuracy"
                ].max()
            ),
    }

    with open(
        TEST_RESULTS_DIR
        / "subject_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            subject_summary,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # Sitting/Standing analysis
    # --------------------------------------------------------
    class_to_id = {
        name: idx
        for idx, name
        in enumerate(class_names)
    }

    if (
        "SITTING" in class_to_id
        and
        "STANDING" in class_to_id
    ):
        sitting = (
            class_to_id["SITTING"]
        )
        standing = (
            class_to_id["STANDING"]
        )

        sit_to_stand_mask = (
            (y_true == sitting)
            & (y_pred == standing)
        )

        stand_to_sit_mask = (
            (y_true == standing)
            & (y_pred == sitting)
        )

        static_analysis = {
            "SITTING_to_STANDING_errors":
                int(
                    sit_to_stand_mask.sum()
                ),
            "STANDING_to_SITTING_errors":
                int(
                    stand_to_sit_mask.sum()
                ),
            "mean_confidence_SITTING_to_STANDING":
                float(
                    confidence[
                        sit_to_stand_mask
                    ].mean()
                )
                if sit_to_stand_mask.any()
                else None,
            "mean_confidence_STANDING_to_SITTING":
                float(
                    confidence[
                        stand_to_sit_mask
                    ].mean()
                )
                if stand_to_sit_mask.any()
                else None,
        }

        with open(
            TEST_RESULTS_DIR
            / "sitting_standing_analysis.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                static_analysis,
                f,
                indent=4,
            )

        print(
            "\nSITTING / STANDING ANALYSIS"
        )
        print(
            "SITTING -> STANDING:",
            static_analysis[
                "SITTING_to_STANDING_errors"
            ],
        )
        print(
            "STANDING -> SITTING:",
            static_analysis[
                "STANDING_to_SITTING_errors"
            ],
        )

    print("\n" + "=" * 72)
    print("TEST COMPLETE")
    print("=" * 72)
    print("Results:")
    print(TEST_RESULTS_DIR)
    print(
        "\nAlso created per-subject "
        "confusion matrices in:"
    )
    print(subject_cm_dir)
    print("=" * 72)


if __name__ == "__main__":
    main()
