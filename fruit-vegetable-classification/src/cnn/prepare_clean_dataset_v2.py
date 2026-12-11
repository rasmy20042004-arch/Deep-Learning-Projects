# ============================================================
# PREPARE CLEAN FRUIT/VEGETABLE DATASET
# ============================================================
# This script:
#   1. Reads ALL images from Data/train, Data/validation, Data/test
#   2. Detects exact duplicates using SHA-1
#   3. Removes duplicate copies
#   4. Detects label conflicts (same image under different classes)
#   5. Creates a NEW Data_clean folder
#   6. Makes fresh class-stratified train/validation/test splits
#   7. Does NOT modify the original Data folder
#
# Default split:
#   80% train / 10% validation / 10% test
# ============================================================

from __future__ import annotations

import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

SOURCE_DATA_DIR = PROJECT_DIR / "data" / "Data"
OUTPUT_DATA_DIR = PROJECT_DIR / "data" / "Data_clean"
REPORT_DIR = PROJECT_DIR / "runs" / "dataset_cleaning_report"

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

SEED = 42

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


# ============================================================
# HELPERS
# ============================================================

def sha1_file(path: Path, chunk_size=1024 * 1024):
    h = hashlib.sha1()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)

    return h.hexdigest()


def get_class_name(split_dir: Path, image_path: Path):
    relative = image_path.relative_to(split_dir)

    if len(relative.parts) < 2:
        return None

    return relative.parts[0]


def verify_image(path: Path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True, ""
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as e:
        return False, str(e)


def safe_filename(path: Path, image_hash: str):
    # Preserve extension, but make collisions impossible.
    ext = path.suffix.lower()
    stem = path.stem[:80]
    return f"{stem}_{image_hash[:10]}{ext}"


def split_counts(n: int):
    """
    Return train/val/test counts.
    Tries to keep at least one image in val/test when enough
    unique images exist for the class.
    """

    if n <= 1:
        return n, 0, 0

    if n == 2:
        return 1, 1, 0

    if n == 3:
        return 1, 1, 1

    n_train = int(round(n * TRAIN_RATIO))
    n_val = int(round(n * VAL_RATIO))

    # Reserve at least one test item.
    n_train = min(n_train, n - 2)
    n_train = max(n_train, 1)

    remaining = n - n_train

    n_val = min(max(n_val, 1), remaining - 1)
    n_test = n - n_train - n_val

    return n_train, n_val, n_test


# ============================================================
# MAIN
# ============================================================

def main():
    random.seed(SEED)

    if abs(
        TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0
    ) > 1e-9:
        raise ValueError(
            "TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0"
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("CLEAN DATASET BUILDER")
    print("=" * 72)
    print(f"Source: {SOURCE_DATA_DIR}")
    print(f"Output: {OUTPUT_DATA_DIR}")
    print("=" * 72)

    split_names = [
        "train",
        "validation",
        "test",
    ]

    records = []
    corrupt_records = []

    # --------------------------------------------------------
    # Scan all current splits
    # --------------------------------------------------------

    for split_name in split_names:
        split_dir = SOURCE_DATA_DIR / split_name

        if not split_dir.exists():
            print(
                f"Skipping missing split: {split_dir}"
            )
            continue

        image_paths = [
            p for p in split_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in VALID_EXTENSIONS
        ]

        for path in tqdm(
            image_paths,
            desc=f"Scanning {split_name}",
        ):
            class_name = get_class_name(
                split_dir,
                path,
            )

            if not class_name:
                continue

            ok, error = verify_image(path)

            if not ok:
                corrupt_records.append(
                    {
                        "split": split_name,
                        "class": class_name,
                        "path": str(path),
                        "error": error,
                    }
                )
                continue

            image_hash = sha1_file(path)

            records.append(
                {
                    "split": split_name,
                    "class": class_name,
                    "path": str(path),
                    "sha1": image_hash,
                }
            )

    inventory_df = pd.DataFrame(records)

    if inventory_df.empty:
        raise RuntimeError(
            "No valid images were found."
        )

    inventory_df.to_csv(
        REPORT_DIR / "original_inventory.csv",
        index=False,
    )

    if corrupt_records:
        pd.DataFrame(corrupt_records).to_csv(
            REPORT_DIR / "corrupt_images.csv",
            index=False,
        )

        print(
            f"\nWARNING: {len(corrupt_records)} corrupt images "
            "will be excluded."
        )

    # --------------------------------------------------------
    # Detect same exact image assigned to different labels
    # --------------------------------------------------------

    conflicts = []
    conflict_hashes = set()

    for image_hash, group in inventory_df.groupby("sha1"):
        labels = sorted(
            group["class"].unique().tolist()
        )

        if len(labels) > 1:
            conflict_hashes.add(image_hash)

            for _, row in group.iterrows():
                conflicts.append(
                    {
                        "sha1": image_hash,
                        "class": row["class"],
                        "split": row["split"],
                        "path": row["path"],
                        "all_labels_for_hash": ",".join(labels),
                    }
                )

    if conflicts:
        conflict_df = pd.DataFrame(conflicts)

        conflict_path = (
            REPORT_DIR
            / "LABEL_CONFLICTS_EXCLUDED.csv"
        )

        conflict_df.to_csv(
            conflict_path,
            index=False,
        )

        print("\n" + "!" * 72)
        print("LABEL CONFLICTS FOUND")
        print("!" * 72)
        print(
            f"Conflicting unique images: {len(conflict_hashes)}"
        )
        print(
            f"Conflicting image files:   {len(conflict_df)}"
        )
        print(
            "These images will be EXCLUDED from the clean dataset."
        )
        print(
            "No automatic label guessing will be performed."
        )
        print(f"Report: {conflict_path}")
        print("!" * 72 + "\n")

        inventory_df = inventory_df[
            ~inventory_df["sha1"].isin(conflict_hashes)
        ].copy()

        if inventory_df.empty:
            raise RuntimeError(
                "All images were excluded because of label conflicts."
            )
    else:
        print("\nNo cross-label exact-image conflicts detected.")

    # --------------------------------------------------------
    # Deduplicate
    # --------------------------------------------------------

    # Same hash now always has one label.
    # Keep one representative physical file.
    unique_rows = []

    for image_hash, group in inventory_df.groupby("sha1"):
        first = group.iloc[0]

        unique_rows.append(
            {
                "sha1": image_hash,
                "class": first["class"],
                "source_path": first["path"],
                "original_copy_count": len(group),
                "original_splits": ",".join(
                    sorted(group["split"].unique())
                ),
            }
        )

    unique_df = pd.DataFrame(unique_rows)

    removed_duplicate_copies = (
        len(inventory_df) - len(unique_df)
    )

    unique_df.to_csv(
        REPORT_DIR / "unique_images.csv",
        index=False,
    )

    duplicate_groups = unique_df[
        unique_df["original_copy_count"] > 1
    ].copy()

    duplicate_groups.to_csv(
        REPORT_DIR / "duplicate_groups.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Build fresh stratified split
    # --------------------------------------------------------

    if OUTPUT_DATA_DIR.exists():
        print(
            f"\nRemoving previous clean dataset:\n"
            f"{OUTPUT_DATA_DIR}"
        )
        shutil.rmtree(OUTPUT_DATA_DIR)

    output_records = []

    classes = sorted(
        unique_df["class"].unique().tolist()
    )

    print(
        f"\nUnique classes: {len(classes)}"
    )

    for class_name in classes:
        class_df = unique_df[
            unique_df["class"] == class_name
        ].copy()

        rows = class_df.to_dict("records")
        random.shuffle(rows)

        n = len(rows)
        n_train, n_val, n_test = split_counts(n)

        assignments = (
            ["train"] * n_train
            + ["validation"] * n_val
            + ["test"] * n_test
        )

        if len(assignments) != n:
            raise RuntimeError(
                f"Split count error for {class_name}"
            )

        print(
            f"{class_name:<20} "
            f"unique={n:4d} | "
            f"train={n_train:4d} | "
            f"val={n_val:3d} | "
            f"test={n_test:3d}"
        )

        for row, split_name in zip(
            rows,
            assignments,
        ):
            source_path = Path(
                row["source_path"]
            )

            dest_dir = (
                OUTPUT_DATA_DIR
                / split_name
                / class_name
            )

            dest_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            filename = safe_filename(
                source_path,
                row["sha1"],
            )

            dest_path = (
                dest_dir / filename
            )

            shutil.copy2(
                source_path,
                dest_path,
            )

            output_records.append(
                {
                    "split": split_name,
                    "class": class_name,
                    "sha1": row["sha1"],
                    "source_path": str(source_path),
                    "destination_path": str(dest_path),
                    "original_copy_count": row[
                        "original_copy_count"
                    ],
                    "original_splits": row[
                        "original_splits"
                    ],
                }
            )

    output_df = pd.DataFrame(
        output_records
    )

    output_df.to_csv(
        REPORT_DIR / "clean_split_manifest.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Verify ZERO exact leakage in rebuilt dataset
    # --------------------------------------------------------

    leakage = []

    for image_hash, group in output_df.groupby("sha1"):
        splits = group["split"].unique()

        if len(splits) > 1:
            leakage.append(
                {
                    "sha1": image_hash,
                    "splits": ",".join(
                        sorted(splits)
                    ),
                }
            )

    if leakage:
        pd.DataFrame(leakage).to_csv(
            REPORT_DIR / "UNEXPECTED_LEAKAGE.csv",
            index=False,
        )

        raise RuntimeError(
            "Unexpected leakage detected after rebuilding."
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = (
        output_df.groupby(["split", "class"])
        .size()
        .reset_index(name="count")
    )

    summary.to_csv(
        REPORT_DIR / "clean_class_distribution.csv",
        index=False,
    )

    split_totals = (
        output_df.groupby("split")
        .size()
    )

    print("\n" + "=" * 72)
    print("CLEAN DATASET COMPLETE")
    print("=" * 72)

    original_valid_files = len(records)

    print(
        f"Original valid image files: "
        f"{original_valid_files}"
    )

    print(
        f"Conflicting unique images excluded: "
        f"{len(conflict_hashes)}"
    )

    print(
        f"Conflicting image files excluded:   "
        f"{len(conflicts)}"
    )

    print(
        f"Unique images retained:     "
        f"{len(unique_df)}"
    )

    print(
        f"Duplicate copies removed:   "
        f"{removed_duplicate_copies}"
    )

    print("\nNew split totals:")
    print(split_totals.to_string())

    print(
        "\nExact cross-split leakage after rebuild: 0"
    )

    print(
        f"\nClean data folder:\n{OUTPUT_DATA_DIR}"
    )

    print(
        f"\nReports:\n{REPORT_DIR}"
    )

    print("=" * 72)


if __name__ == "__main__":
    main()
