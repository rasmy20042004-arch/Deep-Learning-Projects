# ============================================================
# SIMPLE EFFICIENTNET-B0 IMAGE TEST
# ============================================================
# Edit ONLY IMAGE_PATH below, then run this file.
# ============================================================

from pathlib import Path
import argparse

from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0


# ============================================================
# CONFIG - EDIT THIS SECTION
# ============================================================

# Put the image you want to test here:
IMAGE_PATH = Path("image.jpg")

# Trained EfficientNet model:
MODEL_PATH = Path(__file__).resolve().parents[2] / "runs" / "efficientnet_b0_output" / "best_efficientnet_b0.pth"

# If confidence is below this value, result becomes UNCERTAIN.
CONFIDENCE_THRESHOLD = 0.60

TOP_K = 5


# ============================================================
# MODEL
# ============================================================

def build_model(num_classes):
    model = efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes,
    )

    return model


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model(model_path, device):
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False,
    )

    class_names = checkpoint["class_names"]

    image_size = int(
        checkpoint.get(
            "image_size",
            224,
        )
    )

    mean = tuple(
        checkpoint.get(
            "normalize_mean",
            (0.485, 0.456, 0.406),
        )
    )

    std = tuple(
        checkpoint.get(
            "normalize_std",
            (0.229, 0.224, 0.225),
        )
    )

    temperature = float(
        checkpoint.get(
            "temperature",
            1.0,
        )
    )

    model = build_model(
        len(class_names)
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean,
                std,
            ),
        ]
    )

    return (
        model,
        class_names,
        transform,
        temperature,
    )


# ============================================================
# PREDICT
# ============================================================

@torch.no_grad()
def predict_image(
    image_path,
    model,
    class_names,
    transform,
    temperature,
    device,
):
    image = Image.open(
        image_path
    ).convert("RGB")

    tensor = (
        transform(image)
        .unsqueeze(0)
        .to(device)
    )

    logits = model(tensor)

    logits = logits / max(
        temperature,
        1e-6,
    )

    probabilities = torch.softmax(
        logits,
        dim=1,
    )[0]

    k = min(
        TOP_K,
        len(class_names),
    )

    values, indices = probabilities.topk(k)

    best_confidence = float(
        values[0].item()
    )

    best_class = class_names[
        int(indices[0].item())
    ]

    prediction = (
        best_class
        if best_confidence >= CONFIDENCE_THRESHOLD
        else "UNCERTAIN"
    )

    return (
        prediction,
        best_class,
        best_confidence,
        values,
        indices,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    global IMAGE_PATH, MODEL_PATH
    parser = argparse.ArgumentParser(description="Classify a fruit or vegetable image")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    IMAGE_PATH, MODEL_PATH = args.image, args.model
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"\nImage not found:\n{IMAGE_PATH}\n\n"
            "Edit IMAGE_PATH at the top of this file."
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"\nModel not found:\n{MODEL_PATH}\n\n"
            "Train EfficientNet first or correct MODEL_PATH."
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("EFFICIENTNET-B0 FRUIT / VEGETABLE PREDICTION")
    print("=" * 70)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(
            "GPU:    "
            f"{torch.cuda.get_device_name(0)}"
        )

    print(f"Image:  {IMAGE_PATH}")
    print(f"Model:  {MODEL_PATH}")

    (
        model,
        class_names,
        transform,
        temperature,
    ) = load_model(
        MODEL_PATH,
        device,
    )

    print(f"Classes:     {len(class_names)}")
    print(f"Temperature: {temperature:.4f}")

    (
        prediction,
        raw_top1,
        confidence,
        values,
        indices,
    ) = predict_image(
        IMAGE_PATH,
        model,
        class_names,
        transform,
        temperature,
        device,
    )

    print("\n" + "=" * 70)
    print("RESULT")
    print("=" * 70)

    print(
        f"Prediction: {prediction}"
    )

    print(
        f"Confidence: {confidence*100:.2f}%"
    )

    if prediction == "UNCERTAIN":
        print(
            f"Best guess:  {raw_top1}"
        )

        print(
            "The model confidence is below "
            f"{CONFIDENCE_THRESHOLD*100:.0f}%."
        )

    print("\nTop predictions:")

    for rank, (
        probability,
        class_index,
    ) in enumerate(
        zip(values, indices),
        start=1,
    ):
        class_name = class_names[
            int(class_index.item())
        ]

        print(
            f"{rank}. "
            f"{class_name:<20} "
            f"{probability.item()*100:6.2f}%"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()
