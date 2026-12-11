# Dataset setup

Likely source: https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition (Kritik Seth). Class names and layout match the archive; original download and version are not documented, so verify against `results/dataset_cleaning_report/original_inventory.csv` and its hashes. Review the dataset's license before reuse or redistribution.

Download the dataset ZIP manually or use the Kaggle CLI (requires Kaggle credentials/configuration):

```bash
kaggle datasets download -d kritikseth/fruit-and-vegetable-image-recognition
```

Extract such that the directories are:

```text
data/Data/train/apple/...
data/Data/validation/apple/...
data/Data/test/apple/...
```

Each split must contain all 36 class directories. Keep spellings as provided by the dataset, including `jalepeno` and `raddish`. Run `python src/cnn/prepare_clean_dataset_v2.py` to construct `data/Data_clean/{train,validation,test}/`. It excludes conflicting exact hashes and deduplicates files before splitting (80/10/10, seed 42). Archived counts: 2,319/290/289. A different version may yield different counts.
