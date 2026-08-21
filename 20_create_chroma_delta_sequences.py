import numpy as np
import os


# ============================================================
# SETTINGS
# ============================================================

INPUT_FOLDER = "prepared_ml_data"
OUTPUT_FOLDER = "temporal_chroma_delta_11"

WINDOW_SIZE = 11

# In the prepared dataset:
# 0-83  = CQT features
# 84-95 = Chroma features
CHROMA_START = 84
CHROMA_END = 96


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

X_train = np.load(
    f"{INPUT_FOLDER}/X_train.npy"
)

X_validation = np.load(
    f"{INPUT_FOLDER}/X_validation.npy"
)

X_test = np.load(
    f"{INPUT_FOLDER}/X_test.npy"
)

y_train = np.load(
    f"{INPUT_FOLDER}/y_train.npy"
)

y_validation = np.load(
    f"{INPUT_FOLDER}/y_validation.npy"
)

y_test = np.load(
    f"{INPUT_FOLDER}/y_test.npy"
)

print("Training:", X_train.shape)
print("Validation:", X_validation.shape)
print("Test:", X_test.shape)


# ============================================================
# CHECK LABELS BEFORE DOING ANYTHING
# ============================================================

print("\n" + "=" * 70)
print("LABEL CHECK")
print("=" * 70)

print(
    "Training label range:",
    y_train.min(),
    "to",
    y_train.max()
)

print(
    "Validation label range:",
    y_validation.min(),
    "to",
    y_validation.max()
)

print(
    "Test label range:",
    y_test.min(),
    "to",
    y_test.max()
)

print(
    "Training -1 labels:",
    np.sum(y_train == -1)
)

print(
    "Validation -1 labels:",
    np.sum(y_validation == -1)
)

print(
    "Test -1 labels:",
    np.sum(y_test == -1)
)


# ============================================================
# IMPORTANT:
# REMOVE INVALID LABELLED FRAMES IN THE SAME WAY
# FROM FEATURES AND LABELS
# ============================================================

def remove_invalid_labels(X, y):

    mask = y >= 0

    return X[mask], y[mask]


X_train, y_train = remove_invalid_labels(
    X_train,
    y_train
)

X_validation, y_validation = remove_invalid_labels(
    X_validation,
    y_validation
)

X_test, y_test = remove_invalid_labels(
    X_test,
    y_test
)


print("\nAfter removing invalid labels:")

print(
    "Training:",
    X_train.shape,
    y_train.shape
)

print(
    "Validation:",
    X_validation.shape,
    y_validation.shape
)

print(
    "Test:",
    X_test.shape,
    y_test.shape
)


# ============================================================
# EXTRACT CHROMA
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTING CHROMA")
print("=" * 70)

train_chroma = X_train[
    :,
    CHROMA_START:CHROMA_END
]

validation_chroma = X_validation[
    :,
    CHROMA_START:CHROMA_END
]

test_chroma = X_test[
    :,
    CHROMA_START:CHROMA_END
]

print(
    "Training chroma:",
    train_chroma.shape
)

print(
    "Validation chroma:",
    validation_chroma.shape
)

print(
    "Test chroma:",
    test_chroma.shape
)


# ============================================================
# CREATE DELTA
# ============================================================

def create_delta(chroma):

    delta = np.zeros_like(chroma)

    delta[1:] = (
        chroma[1:] -
        chroma[:-1]
    )

    return delta


train_delta = create_delta(
    train_chroma
)

validation_delta = create_delta(
    validation_chroma
)

test_delta = create_delta(
    test_chroma
)


# ============================================================
# COMBINE CHROMA + DELTA
# ============================================================

train_features = np.concatenate(
    [
        train_chroma,
        train_delta
    ],
    axis=1
)

validation_features = np.concatenate(
    [
        validation_chroma,
        validation_delta
    ],
    axis=1
)

test_features = np.concatenate(
    [
        test_chroma,
        test_delta
    ],
    axis=1
)


print("\n" + "=" * 70)
print("COMBINED CHROMA + DELTA FEATURES")
print("=" * 70)

print(
    "Training:",
    train_features.shape
)

print(
    "Validation:",
    validation_features.shape
)

print(
    "Test:",
    test_features.shape
)


# ============================================================
# CREATE TEMPORAL SEQUENCES
# ============================================================

def create_sequences(
    X,
    y,
    window_size
):

    sequences = []
    labels = []

    for i in range(
        len(X) - window_size + 1
    ):

        sequences.append(
            X[i:i + window_size]
        )

        labels.append(
            y[i + window_size - 1]
        )

    return (
        np.asarray(sequences),
        np.asarray(labels)
    )


# ============================================================
# TRAINING SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("CREATING TRAINING SEQUENCES")
print("=" * 70)

X_train_seq, y_train_seq = create_sequences(
    train_features,
    y_train,
    WINDOW_SIZE
)

print(
    "X_train:",
    X_train_seq.shape
)

print(
    "y_train:",
    y_train_seq.shape
)


# ============================================================
# VALIDATION SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("CREATING VALIDATION SEQUENCES")
print("=" * 70)

X_validation_seq, y_validation_seq = create_sequences(
    validation_features,
    y_validation,
    WINDOW_SIZE
)

print(
    "X_validation:",
    X_validation_seq.shape
)

print(
    "y_validation:",
    y_validation_seq.shape
)


# ============================================================
# TEST SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("CREATING TEST SEQUENCES")
print("=" * 70)

X_test_seq, y_test_seq = create_sequences(
    test_features,
    y_test,
    WINDOW_SIZE
)

print(
    "X_test:",
    X_test_seq.shape
)

print(
    "y_test:",
    y_test_seq.shape
)


# ============================================================
# FINAL LABEL SAFETY CHECK
# ============================================================

print("\n" + "=" * 70)
print("FINAL LABEL CHECK")
print("=" * 70)

print(
    "Training -1 labels:",
    np.sum(y_train_seq == -1)
)

print(
    "Validation -1 labels:",
    np.sum(y_validation_seq == -1)
)

print(
    "Test -1 labels:",
    np.sum(y_test_seq == -1)
)


if (
    np.any(y_train_seq < 0)
    or
    np.any(y_validation_seq < 0)
    or
    np.any(y_test_seq < 0)
):

    raise ValueError(
        "Invalid negative labels remain."
    )


# ============================================================
# SAVE
# ============================================================

print("\n" + "=" * 70)
print("SAVING CHROMA + DELTA TEMPORAL DATA")
print("=" * 70)

np.save(
    f"{OUTPUT_FOLDER}/X_train_seq.npy",
    X_train_seq
)

np.save(
    f"{OUTPUT_FOLDER}/y_train_seq.npy",
    y_train_seq
)

np.save(
    f"{OUTPUT_FOLDER}/X_validation_seq.npy",
    X_validation_seq
)

np.save(
    f"{OUTPUT_FOLDER}/y_validation_seq.npy",
    y_validation_seq
)

np.save(
    f"{OUTPUT_FOLDER}/X_test_seq.npy",
    X_test_seq
)

np.save(
    f"{OUTPUT_FOLDER}/y_test_seq.npy",
    y_test_seq
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CHROMA + DELTA TEMPORAL DATA SUMMARY")
print("=" * 70)

print(
    "Window size:",
    WINDOW_SIZE
)

print(
    "Features per frame:",
    X_train_seq.shape[2]
)

print(
    "Training sequences:",
    X_train_seq.shape[0]
)

print(
    "Validation sequences:",
    X_validation_seq.shape[0]
)

print(
    "Test sequences:",
    X_test_seq.shape[0]
)

print(
    "\nExpected feature shape:"
)

print(
    "(number_of_sequences, 11, 24)"
)

print("\nDONE!")