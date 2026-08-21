import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 1. SETTINGS
# ============================================================

WINDOW_SIZE = 11
HALF_WINDOW = WINDOW_SIZE // 2

DATA_FOLDER = Path("ml_splits")
OUTPUT_FOLDER = Path("temporal_data")

OUTPUT_FOLDER.mkdir(exist_ok=True)


# ============================================================
# 2. SONG-LEVEL SEQUENCE CREATION FUNCTION
# ============================================================

def create_sequences(df, feature_columns, label_to_int):
    """
    Create temporal sequences separately for each song.

    Each sequence contains 11 consecutive frames.
    The center frame provides the target chord.
    """

    X_sequences = []
    y_sequences = []

    for song, song_df in df.groupby("song"):

        # Make sure frames are in chronological order
        song_df = song_df.sort_values("time").reset_index(drop=True)

        features = song_df[feature_columns].values
        labels = song_df["chord"].values

        # ----------------------------------------------------
        # Create sliding windows
        # ----------------------------------------------------

        for center in range(
            HALF_WINDOW,
            len(song_df) - HALF_WINDOW
        ):

            start = center - HALF_WINDOW
            end = center + HALF_WINDOW + 1

            window = features[start:end]

            target_chord = labels[center]

            # Only use chords known to the training encoder
            if target_chord not in label_to_int:
                continue

            X_sequences.append(window)

            y_sequences.append(
                label_to_int[target_chord]
            )

    return (
        np.asarray(X_sequences, dtype=np.float32),
        np.asarray(y_sequences, dtype=np.int64)
    )


# ============================================================
# 3. LOAD TRAINING DATA FIRST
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
# 4. IDENTIFY FEATURES
# ============================================================

feature_columns = [
    column
    for column in train_df.columns
    if column.startswith("cqt_")
    or column.startswith("chroma_")
]

print("\nNumber of features:", len(feature_columns))


# ============================================================
# 5. LOAD TRAINING LABEL CLASSES
# ============================================================

label_classes = np.load(
    "prepared_ml_data/label_classes.npy",
    allow_pickle=True
)

label_to_int = {
    chord: index
    for index, chord in enumerate(label_classes)
}

print("Training classes:", len(label_classes))


# ============================================================
# 6. CREATE TRAINING SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("CREATING TRAINING SEQUENCES")
print("=" * 70)

X_train_seq, y_train_seq = create_sequences(
    train_df,
    feature_columns,
    label_to_int
)

print("X_train:", X_train_seq.shape)
print("y_train:", y_train_seq.shape)


# ============================================================
# 7. CREATE VALIDATION SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("CREATING VALIDATION SEQUENCES")
print("=" * 70)

X_validation_seq, y_validation_seq = create_sequences(
    validation_df,
    feature_columns,
    label_to_int
)

print("X_validation:", X_validation_seq.shape)
print("y_validation:", y_validation_seq.shape)


# ============================================================
# 8. CREATE TEST SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("CREATING TEST SEQUENCES")
print("=" * 70)

X_test_seq, y_test_seq = create_sequences(
    test_df,
    feature_columns,
    label_to_int
)

print("X_test:", X_test_seq.shape)
print("y_test:", y_test_seq.shape)


# ============================================================
# 9. SAVE SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("SAVING TEMPORAL DATA")
print("=" * 70)

np.save(
    OUTPUT_FOLDER / "X_train_seq.npy",
    X_train_seq
)

np.save(
    OUTPUT_FOLDER / "y_train_seq.npy",
    y_train_seq
)

np.save(
    OUTPUT_FOLDER / "X_validation_seq.npy",
    X_validation_seq
)

np.save(
    OUTPUT_FOLDER / "y_validation_seq.npy",
    y_validation_seq
)

np.save(
    OUTPUT_FOLDER / "X_test_seq.npy",
    X_test_seq
)

np.save(
    OUTPUT_FOLDER / "y_test_seq.npy",
    y_test_seq
)


# ============================================================
# 10. SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TEMPORAL DATA SUMMARY")
print("=" * 70)

print("Window size:", WINDOW_SIZE)
print("Features per frame:", len(feature_columns))

print(
    "Training sequences:",
    len(X_train_seq)
)

print(
    "Validation sequences:",
    len(X_validation_seq)
)

print(
    "Test sequences:",
    len(X_test_seq)
)

print("\nExpected sequence shape:")
print(
    "(number_of_sequences, 11, 96)"
)

print("\nDONE!")