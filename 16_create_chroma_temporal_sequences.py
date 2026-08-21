import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

WINDOW_SIZE = 11
HALF_WINDOW = WINDOW_SIZE // 2

DATA_FOLDER = Path("ml_splits")
OUTPUT_FOLDER = Path("temporal_chroma_11")

OUTPUT_FOLDER.mkdir(exist_ok=True)


# ============================================================
# CREATE SEQUENCES
# ============================================================

def create_sequences(
    df,
    feature_columns,
    label_to_int
):

    X_sequences = []
    y_sequences = []

    for song, song_df in df.groupby("song"):

        song_df = song_df.sort_values(
            "time"
        ).reset_index(drop=True)

        features = song_df[
            feature_columns
        ].values

        labels = song_df[
            "chord"
        ].values

        for center in range(
            HALF_WINDOW,
            len(song_df) - HALF_WINDOW
        ):

            start = center - HALF_WINDOW
            end = center + HALF_WINDOW + 1

            target_chord = labels[center]

            # Ignore labels not present in training
            if target_chord not in label_to_int:
                continue

            X_sequences.append(
                features[start:end]
            )

            y_sequences.append(
                label_to_int[target_chord]
            )

    return (
        np.asarray(
            X_sequences,
            dtype=np.float32
        ),

        np.asarray(
            y_sequences,
            dtype=np.int64
        )
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

train_df = pd.read_csv(
    DATA_FOLDER / "train.csv"
)

validation_df = pd.read_csv(
    DATA_FOLDER / "validation.csv"
)

test_df = pd.read_csv(
    DATA_FOLDER / "test.csv"
)


print("Training:", train_df.shape)
print("Validation:", validation_df.shape)
print("Test:", test_df.shape)


# ============================================================
# CHROMA FEATURES ONLY
# ============================================================

chroma_columns = [
    f"chroma_{i}"
    for i in range(12)
]


print("\n" + "=" * 70)
print("CHROMA FEATURES")
print("=" * 70)

print(
    "Number of features:",
    len(chroma_columns)
)

print(chroma_columns)


# ============================================================
# LABEL ENCODING
# ============================================================

label_classes = np.load(
    "prepared_ml_data/label_classes.npy",
    allow_pickle=True
)

label_to_int = {
    chord: index
    for index, chord in enumerate(
        label_classes
    )
}


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 70)
print("CREATING TRAINING SEQUENCES")
print("=" * 70)

X_train, y_train = create_sequences(
    train_df,
    chroma_columns,
    label_to_int
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("CREATING VALIDATION SEQUENCES")
print("=" * 70)

X_validation, y_validation = create_sequences(
    validation_df,
    chroma_columns,
    label_to_int
)

print(
    "X_validation:",
    X_validation.shape
)

print(
    "y_validation:",
    y_validation.shape
)


# ============================================================
# TEST
# ============================================================

print("\n" + "=" * 70)
print("CREATING TEST SEQUENCES")
print("=" * 70)

X_test, y_test = create_sequences(
    test_df,
    chroma_columns,
    label_to_int
)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ============================================================
# SAVE
# ============================================================

print("\n" + "=" * 70)
print("SAVING CHROMA TEMPORAL DATA")
print("=" * 70)

np.save(
    OUTPUT_FOLDER / "X_train_seq.npy",
    X_train
)

np.save(
    OUTPUT_FOLDER / "y_train_seq.npy",
    y_train
)

np.save(
    OUTPUT_FOLDER / "X_validation_seq.npy",
    X_validation
)

np.save(
    OUTPUT_FOLDER / "y_validation_seq.npy",
    y_validation
)

np.save(
    OUTPUT_FOLDER / "X_test_seq.npy",
    X_test
)

np.save(
    OUTPUT_FOLDER / "y_test_seq.npy",
    y_test
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CHROMA-ONLY TEMPORAL DATA SUMMARY")
print("=" * 70)

print("Window size:", WINDOW_SIZE)
print("Features per frame:", 12)

print(
    "Training sequences:",
    len(X_train)
)

print(
    "Validation sequences:",
    len(X_validation)
)

print(
    "Test sequences:",
    len(X_test)
)

print(
    "\nExpected shape:"
)

print(
    "(number_of_sequences, 11, 12)"
)

print("\nDONE!")