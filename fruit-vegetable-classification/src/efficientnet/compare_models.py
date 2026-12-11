# ============================================================
# COMPARE CUSTOM CNN VS EFFICIENTNET-B0
# ============================================================

import json
from pathlib import Path
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]

CUSTOM_OUTPUT = (
    PROJECT_DIR
    / "results" / "cnn_pipeline_output"
)

EFFICIENTNET_OUTPUT = (
    PROJECT_DIR
    / "results" / "efficientnet_b0_output"
)


def read_json(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def main():
    custom_metrics_path = (
        CUSTOM_OUTPUT
        / "test_metrics.json"
    )

    efficient_metrics_path = (
        EFFICIENTNET_OUTPUT
        / "test_metrics.json"
    )

    if not custom_metrics_path.exists():
        raise FileNotFoundError(
            f"Custom CNN test metrics not found:\n"
            f"{custom_metrics_path}\n\n"
            "If you renamed the old output folder, "
            "edit CUSTOM_OUTPUT at the top of this script."
        )

    if not efficient_metrics_path.exists():
        raise FileNotFoundError(
            f"EfficientNet test metrics not found:\n"
            f"{efficient_metrics_path}\n\n"
            "Train EfficientNet first."
        )

    custom = read_json(custom_metrics_path)
    efficient = read_json(efficient_metrics_path)

    df = pd.DataFrame([
        {
            "model": "Custom CNN",
            "test_accuracy": custom["accuracy"],
            "test_macro_f1": custom["macro_f1"],
            "test_weighted_f1": custom["weighted_f1"],
            "test_top5_accuracy": custom["top5_accuracy"],
        },
        {
            "model": "EfficientNet-B0",
            "test_accuracy": efficient["accuracy"],
            "test_macro_f1": efficient["macro_f1"],
            "test_weighted_f1": efficient["weighted_f1"],
            "test_top5_accuracy": efficient["top5_accuracy"],
        },
    ])

    output_path = (
        PROJECT_DIR
        / "runs" / "model_comparison.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        output_path,
        index=False,
    )

    display = df.copy()

    for column in [
        "test_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "test_top5_accuracy",
    ]:
        display[column] = (
            display[column]
            * 100
        ).round(2)

    print("\nMODEL COMPARISON (%)")
    print("=" * 72)
    print(display.to_string(index=False))
    print("=" * 72)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
