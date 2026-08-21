import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


# ============================================================
# 1. LOAD SPLITS
# ============================================================

train_path = Path("ml_splits/train.csv")
validation_path = Path("ml_splits/validation.csv")
test_path = Path("ml_splits/test.csv")


train_df = pd.read_csv(train_path)
validation_df = pd.read_csv(validation_path)
test_df = pd.read_csv(test_path)


print("=" * 70)
print("LOADED SPLITS")
print("=" * 70)

print("Training:", train_df.shape)
print("Validation:", validation_df.shape)
print("Test:", test_df.shape)


# ============================================================
# 2. FEATURE COLUMNS
# ============================================================

feature_columns = [
    column
    for column in train_df.columns
    if column.startswith("cqt_")
    or column.startswith("chroma_")
]


print("\nNumber of features:", len(feature_columns))


if len(feature_columns) != 96:
    raise ValueError(
        f"Expected 96 features, but found {len(feature_columns)}."
    )


# ============================================================
# 3. CREATE X
# ============================================================

X_train = train_df[feature_columns].values
X_validation = validation_df[feature_columns].values
X_test = test_df[feature_columns].values


# ============================================================
# 4. CREATE Y
# ============================================================

y_train_text = train_df["chord"].values
y_validation_text = validation_df["chord"].values
y_test_text = test_df["chord"].values


# ============================================================
# 5. CREATE OUTPUT FOLDER
# ============================================================

output_folder = Path(
    "prepared_ml_data"
)

output_folder.mkdir(
    exist_ok=True
)


# ============================================================
# 6. SCALE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("SCALING FEATURES")
print("=" * 70)

scaler = StandardScaler()

# IMPORTANT:
# Fit ONLY on training data.

X_train_scaled = scaler.fit_transform(
    X_train
)

X_validation_scaled = scaler.transform(
    X_validation
)

X_test_scaled = scaler.transform(
    X_test
)


print(
    "Training scaled:",
    X_train_scaled.shape
)

print(
    "Validation scaled:",
    X_validation_scaled.shape
)

print(
    "Test scaled:",
    X_test_scaled.shape
)


# ============================================================
# 7. SAVE STANDARD SCALER
# ============================================================

scaler_path = (
    output_folder /
    "standard_scaler.joblib"
)

joblib.dump(
    scaler,
    scaler_path
)

print(
    "StandardScaler saved:",
    scaler_path
)


# ============================================================
# 8. LABEL ENCODING
# ============================================================

print("\n" + "=" * 70)
print("LABEL ENCODING")
print("=" * 70)

label_encoder = LabelEncoder()

# Fit ONLY on training chord classes.

y_train = label_encoder.fit_transform(
    y_train_text
)


print(
    "Training classes:",
    len(label_encoder.classes_)
)

print("\nTraining chord classes:")

for index, chord in enumerate(
    label_encoder.classes_
):

    print(
        index,
        "->",
        chord
    )


# ============================================================
# 9. HANDLE UNSEEN VALIDATION / TEST CHORDS
# ============================================================

def encode_known_labels(
    labels,
    encoder
):

    encoded = np.full(
        len(labels),
        -1,
        dtype=int
    )

    known_classes = set(
        encoder.classes_
    )

    for i, label in enumerate(labels):

        if label in known_classes:

            encoded[i] = encoder.transform(
                [label]
            )[0]

    return encoded


y_validation = encode_known_labels(
    y_validation_text,
    label_encoder
)

y_test = encode_known_labels(
    y_test_text,
    label_encoder
)


# ============================================================
# 10. REPORT UNSEEN LABELS
# ============================================================

validation_unseen = sorted(
    set(y_validation_text)
    -
    set(label_encoder.classes_)
)

test_unseen = sorted(
    set(y_test_text)
    -
    set(label_encoder.classes_)
)


print("\nValidation unseen chords:")
print(validation_unseen)

print("\nTest unseen chords:")
print(test_unseen)


# ============================================================
# 11. CHECK SCALING
# ============================================================

print("\n" + "=" * 70)
print("SCALING CHECK")
print("=" * 70)

print(
    "Training mean:",
    np.mean(X_train_scaled)
)

print(
    "Training standard deviation:",
    np.std(X_train_scaled)
)


# ============================================================
# 12. SAVE PREPARED DATA
# ============================================================

print("\n" + "=" * 70)
print("SAVING PREPARED DATA")
print("=" * 70)


np.save(
    output_folder / "X_train.npy",
    X_train_scaled
)

np.save(
    output_folder / "X_validation.npy",
    X_validation_scaled
)

np.save(
    output_folder / "X_test.npy",
    X_test_scaled
)

np.save(
    output_folder / "y_train.npy",
    y_train
)

np.save(
    output_folder / "y_validation.npy",
    y_validation
)

np.save(
    output_folder / "y_test.npy",
    y_test
)


# ============================================================
# 13. SAVE LABEL CLASSES
# ============================================================

np.save(
    output_folder / "label_classes.npy",
    label_encoder.classes_
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print(
    "Output folder:",
    output_folder.resolve()
)

print(
    "Scaler:",
    scaler_path.resolve()
)

print(
    "X_train:",
    output_folder / "X_train.npy"
)

print(
    "X_validation:",
    output_folder / "X_validation.npy"
)

print(
    "X_test:",
    output_folder / "X_test.npy"
)

print(
    "y_train:",
    output_folder / "y_train.npy"
)

print(
    "y_validation:",
    output_folder / "y_validation.npy"
)

print(
    "y_test:",
    output_folder / "y_test.npy"
)

print(
    "Label classes:",
    output_folder / "label_classes.npy"
)

print("\n" + "=" * 70)
print("FILE 07 COMPLETE")
