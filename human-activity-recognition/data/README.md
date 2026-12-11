# Dataset setup

Primary citation: Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). Human Activity Recognition Using Smartphones [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K

Download: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Extract the official archive (including any inner ZIP) to the following folder; do not use just the 561-feature CSV version:

```text
data/UCI HAR Dataset/activity_labels.txt
data/UCI HAR Dataset/train/y_train.txt
data/UCI HAR Dataset/train/subject_train.txt
data/UCI HAR Dataset/train/Inertial Signals/body_acc_x_train.txt
data/UCI HAR Dataset/test/y_test.txt
data/UCI HAR Dataset/test/subject_test.txt
data/UCI HAR Dataset/test/Inertial Signals/body_acc_x_test.txt
```

Both `Inertial Signals` folders must also have the other eight files: body_acc_y/z, body_gyro_x/y/z and total_acc_x/y/z (each with the appropriate `_train.txt` or `_test.txt` suffix). The six classes are walking, walking upstairs, walking downstairs, sitting, standing and laying. The dataset is not bundled; use the source terms.

Related but incompatible alternative: https://www.timeseriesclassification.com/description.php?Dataset=WalkingSittingStanding (three channels, listed length 206; the source scripts use nine channels with 128 samples). The original Kaggle mirror, if any, is unknown.
