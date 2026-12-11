# ============================================================
# PREDICT ONE IMAGE OR A WHOLE FOLDER WITH THE TRAINED CNN
# ============================================================

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms

from model import FruitVegCNN


DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "runs" / "cnn_pipeline_output" / "best_cnn_model.pth"

DEFAULT_CONFIDENCE_THRESHOLD = 0.60


def load_model(model_path: Path, device):
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False,
    )

    class_names = checkpoint["class_names"]
    image_size = int(checkpoint.get("image_size", 160))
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
    dropout = float(checkpoint.get("dropout", 0.35))
    temperature = float(checkpoint.get("temperature", 1.0))

    model = FruitVegCNN(
        num_classes=len(class_names),
        dropout=dropout,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize(176),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    return (
        model,
        class_names,
        transform,
        temperature,
    )


@torch.no_grad()
def predict_image(
    image_path: Path,
    model,
    class_names,
    transform,
    temperature,
    device,
    top_k=5,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
):
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    logits = model(x)
    logits = logits / max(temperature, 1e-6)

    probs = torch.softmax(logits, dim=1)[0]

    k = min(top_k, len(class_names))
    values, indices = probs.topk(k)

    best_confidence = float(values[0].item())
    best_class = class_names[int(indices[0].item())]

    accepted = best_confidence >= confidence_threshold

    return {
        "image": str(image_path),
        "prediction": best_class if accepted else "UNCERTAIN",
        "raw_top1_class": best_class,
        "confidence": best_confidence,
        "accepted": accepted,
        "top_predictions": [
            {
                "class": class_names[int(idx.item())],
                "probability": float(prob.item()),
            }
            for prob, idx in zip(values, indices)
        ],
    }


def print_result(result):
    print("\n" + "=" * 64)
    print(f"Image:      {result['image']}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']*100:.2f}%")

    if not result["accepted"]:
        print(
            "Status:     UNCERTAIN - do not trust top-1 automatically."
        )

    print("\nTop predictions:")
    for rank, item in enumerate(
        result["top_predictions"],
        start=1,
    ):
        print(
            f"  {rank}. {item['class']:<18} "
            f"{item['probability']*100:6.2f}%"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Fruit/vegetable CNN prediction"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--image",
        type=Path,
        help="Path to one image",
    )
    group.add_argument(
        "--folder",
        type=Path,
        help="Predict every image in a folder",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    (
        model,
        class_names,
        transform,
        temperature,
    ) = load_model(args.model, device)

    print(f"Device:      {device}")
    print(f"Classes:     {len(class_names)}")
    print(f"Temperature: {temperature:.3f}")

    if args.image is not None:
        result = predict_image(
            args.image,
            model,
            class_names,
            transform,
            temperature,
            device,
            confidence_threshold=args.threshold,
        )
        print_result(result)
        return

    valid_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
    }

    image_paths = sorted(
        p
        for p in args.folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in valid_extensions
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No supported images found in {args.folder}"
        )

    for image_path in image_paths:
        try:
            result = predict_image(
                image_path,
                model,
                class_names,
                transform,
                temperature,
                device,
                confidence_threshold=args.threshold,
            )
            print_result(result)
        except Exception as e:
            print(f"\nFAILED: {image_path}")
            print(f"Reason: {e}")


if __name__ == "__main__":
    main()
