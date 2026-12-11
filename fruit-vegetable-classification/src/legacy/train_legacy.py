from pathlib import Path

import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# =====================================================
# CONFIG
# =====================================================

TRAIN_PATH = str(Path(__file__).resolve().parents[2] / "data" / "Data" / "train")
VAL_PATH = str(Path(__file__).resolve().parents[2] / "data" / "Data" / "validation")

OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / "runs" / "legacy_baseline")

IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# MODEL
# =====================================================

class VegFruitCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),

            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# =====================================================
# MAIN
# =====================================================

def main():

    # -------------------------------------------------
    # GPU
    # -------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("=" * 60)

    # -------------------------------------------------
    # IMAGE TRANSFORMS
    # -------------------------------------------------

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    # -------------------------------------------------
    # DATASETS
    # -------------------------------------------------

    train_dataset = datasets.ImageFolder(
        root=TRAIN_PATH,
        transform=transform
    )

    val_dataset = datasets.ImageFolder(
        root=VAL_PATH,
        transform=transform
    )

    class_names = train_dataset.classes
    num_classes = len(class_names)

    print("\nClasses:")
    print(class_names)

    # Save class names

    with open(
        os.path.join(OUTPUT_DIR, "classes.txt"),
        "w"
    ) as f:

        for cls in class_names:
            f.write(cls + "\n")

    # -------------------------------------------------
    # DATALOADERS
    # -------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,      # Windows-safe
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # -------------------------------------------------
    # SHOW SAMPLE IMAGES
    # -------------------------------------------------

    images, labels = next(iter(train_loader))

    plt.figure(figsize=(10, 10))

    for i in range(min(9, len(images))):

        plt.subplot(3, 3, i + 1)

        img = images[i].permute(1, 2, 0).numpy()

        plt.imshow(img)
        plt.title(class_names[labels[i]])
        plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "sample_images.png"
        ),
        dpi=300
    )

    plt.close()

    # -------------------------------------------------
    # MODEL
    # -------------------------------------------------

    model = VegFruitCNN(num_classes)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # -------------------------------------------------
    # HISTORY
    # -------------------------------------------------

    train_loss_history = []
    val_loss_history = []

    train_acc_history = []
    val_acc_history = []

    batch_losses = []
    batch_steps = []

    global_step = 0

    # -------------------------------------------------
    # TRAINING LOOP
    # -------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        correct = 0
        total = 0

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{EPOCHS}"
        )

        for images, labels in progress_bar:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            batch_losses.append(loss.item())
            batch_steps.append(global_step)

            global_step += 1

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = (
            running_loss / len(train_loader)
        )

        train_acc = (
            100 * correct / total
        )

        # -----------------------------------------
        # VALIDATION
        # -----------------------------------------

        model.eval()

        val_running_loss = 0

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

                val_running_loss += loss.item()

                _, predicted = torch.max(
                    outputs,
                    1
                )

                total += labels.size(0)

                correct += (
                    predicted == labels
                ).sum().item()

        val_loss = (
            val_running_loss / len(val_loader)
        )

        val_acc = (
            100 * correct / total
        )

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)

        print(
            f"\nEpoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss={train_loss:.4f} "
            f"Train Acc={train_acc:.2f}% "
            f"Val Loss={val_loss:.4f} "
            f"Val Acc={val_acc:.2f}%"
        )

        if torch.cuda.is_available():

            allocated = (
                torch.cuda.memory_allocated()
                / 1024**2
            )

            reserved = (
                torch.cuda.memory_reserved()
                / 1024**2
            )

            print(
                f"GPU Allocated: "
                f"{allocated:.2f} MB | "
                f"Reserved: "
                f"{reserved:.2f} MB"
            )

    # -------------------------------------------------
    # SAVE TRAINING HISTORY
    # -------------------------------------------------

    history_df = pd.DataFrame({

        "epoch":
        range(1, EPOCHS + 1),

        "train_loss":
        train_loss_history,

        "val_loss":
        val_loss_history,

        "train_accuracy":
        train_acc_history,

        "val_accuracy":
        val_acc_history
    })

    history_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "training_history.csv"
        ),
        index=False
    )

    # -------------------------------------------------
    # SAVE BATCH LOSS HISTORY
    # -------------------------------------------------

    batch_df = pd.DataFrame({

        "batch_step":
        batch_steps,

        "loss":
        batch_losses
    })

    batch_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "batch_loss.csv"
        ),
        index=False
    )

    # -------------------------------------------------
    # EPOCH PLOTS
    # -------------------------------------------------

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(
        train_acc_history,
        label="Train Accuracy"
    )

    plt.plot(
        val_acc_history,
        label="Validation Accuracy"
    )

    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(
        train_loss_history,
        label="Train Loss"
    )

    plt.plot(
        val_loss_history,
        label="Validation Loss"
    )

    plt.title("Loss")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "epoch_metrics.png"
        ),
        dpi=300
    )

    plt.close()

    # -------------------------------------------------
    # BATCH LOSS PLOT
    # -------------------------------------------------

    plt.figure(figsize=(12, 6))

    plt.plot(
        batch_steps,
        batch_losses,
        color="blue"
    )

    plt.xlabel("Batch Number")
    plt.ylabel("Loss")

    plt.title(
        "Training Loss per Batch"
    )

    plt.grid(True)

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "batch_loss.png"
        ),
        dpi=300
    )

    plt.close()

    # -------------------------------------------------
    # SAVE MODEL
    # -------------------------------------------------

    torch.save(
        {
            "model_state_dict":
            model.state_dict(),

            "class_names":
            class_names
        },
        os.path.join(
            OUTPUT_DIR,
            "Image_classify.pth"
        )
    )

    print("\nTraining Complete.")
    print(
        f"All files saved to:\n"
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()