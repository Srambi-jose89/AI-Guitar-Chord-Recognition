import os
import numpy as np
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

PREPARED_FOLDER = "prepared_ml_data"

INFERENCE_FOLDER = "inference_features"

FEATURE_CSV = (
    "all_9_songs_cqt_chroma_features.csv"
)

SONG_NAME = (
    "014_Evansence_-_My_inmortal"
)

WINDOW_SIZE = 11

CHROMA_START = 84
CHROMA_END = 96


# ============================================================
# LOAD PREPARED TRAINING FEATURES
# ============================================================

print("=" * 70)
print("VERIFYING TRAINING VS INFERENCE FEATURES")
print("=" * 70)

print("\n" + "=" * 70)
print("LOADING PREPARED TRAINING DATA")
print("=" * 70)

X_train = np.load(
    f"{PREPARED_FOLDER}/X_train.npy"
)

X_test = np.load(
    f"{PREPARED_FOLDER}/X_test.npy"
)

y_test = np.load(
    f"{PREPARED_FOLDER}/y_test.npy"
)

print(
    "X_train shape:",
    X_train.shape
)

print(
    "X_test shape:",
    X_test.shape
)

print(
    "y_test shape:",
    y_test.shape
)


# ============================================================
# EXTRACT CHROMA FROM PREPARED TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTING CHROMA FROM PREPARED TEST DATA")
print("=" * 70)

prepared_test_chroma = X_test[
    :,
    CHROMA_START:CHROMA_END
]

print(
    "Prepared test chroma shape:",
    prepared_test_chroma.shape
)


# ============================================================
# CREATE DELTA FROM PREPARED TEST DATA
# ============================================================

prepared_test_delta = np.zeros_like(
    prepared_test_chroma
)

prepared_test_delta[1:] = (
    prepared_test_chroma[1:]
    -
    prepared_test_chroma[:-1]
)


prepared_test_features = np.concatenate(
    [
        prepared_test_chroma,
        prepared_test_delta
    ],
    axis=1
)


print(
    "Prepared Chroma + Delta shape:",
    prepared_test_features.shape
)


# ============================================================
# LOAD RAW INFERENCE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("LOADING RAW-AUDIO INFERENCE FEATURES")
print("=" * 70)

inference_path = os.path.join(
    INFERENCE_FOLDER,
    "chroma_delta_features.npy"
)

inference_features = np.load(
    inference_path
)

print(
    "Inference sequence shape:",
    inference_features.shape
)


# ============================================================
# BASIC STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("FEATURE STATISTICS")
print("=" * 70)


def print_statistics(name, data):

    print(
        f"\n{name}"
    )

    print(
        "Shape:",
        data.shape
    )

    print(
        "Minimum:",
        float(np.min(data))
    )

    print(
        "Maximum:",
        float(np.max(data))
    )

    print(
        "Mean:",
        float(np.mean(data))
    )

    print(
        "Standard deviation:",
        float(np.std(data))
    )


print_statistics(
    "Prepared Test Chroma + Delta",
    prepared_test_features
)

print_statistics(
    "Raw Inference Chroma + Delta",
    inference_features
)


# ============================================================
# CHROMA STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("CHROMA FEATURE STATISTICS")
print("=" * 70)

print(
    "Prepared test chroma mean:",
    np.mean(prepared_test_chroma)
)

print(
    "Prepared test chroma std:",
    np.std(prepared_test_chroma)
)

print(
    "Inference chroma mean:",
    np.mean(
        inference_features[:, :, :12]
    )
)

print(
    "Inference chroma std:",
    np.std(
        inference_features[:, :, :12]
    )
)


# ============================================================
# DELTA STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("DELTA FEATURE STATISTICS")
print("=" * 70)

print(
    "Prepared delta mean:",
    np.mean(prepared_test_delta)
)

print(
    "Prepared delta std:",
    np.std(prepared_test_delta)
)

print(
    "Inference delta mean:",
    np.mean(
        inference_features[:, :, 12:]
    )
)

print(
    "Inference delta std:",
    np.std(
        inference_features[:, :, 12:]
    )
)


# ============================================================
# CHECK FIRST CHROMA FRAME
# ============================================================

print("\n" + "=" * 70)
print("FIRST CHROMA FRAME COMPARISON")
print("=" * 70)

print(
    "Prepared test first chroma frame:"
)

print(
    prepared_test_chroma[0]
)

print(
    "\nInference first chroma frame:"
)

print(
    inference_features[0, -1, :12]
)


# ============================================================
# CHECK CHROMA VALUE RANGE
# ============================================================

print("\n" + "=" * 70)
print("CHROMA VALUE RANGE CHECK")
print("=" * 70)

prepared_chroma_min = np.min(
    prepared_test_chroma
)

prepared_chroma_max = np.max(
    prepared_test_chroma
)

inference_chroma_min = np.min(
    inference_features[:, :, :12]
)

inference_chroma_max = np.max(
    inference_features[:, :, :12]
)

print(
    "Prepared chroma range:",
    prepared_chroma_min,
    "to",
    prepared_chroma_max
)

print(
    "Inference chroma range:",
    inference_chroma_min,
    "to",
    inference_chroma_max
)


# ============================================================
# CHECK WHETHER CHROMA IS NORMALIZED
# ============================================================

print("\n" + "=" * 70)
print("NORMALIZATION CHECK")
print("=" * 70)

print(
    "Prepared test maximum:",
    np.max(prepared_test_chroma)
)

print(
    "Prepared test mean:",
    np.mean(prepared_test_chroma)
)

print(
    "Inference maximum:",
    np.max(
        inference_features[:, :, :12]
    )
)

print(
    "Inference mean:",
    np.mean(
        inference_features[:, :, :12]
    )
)


# ============================================================
# CHECK PREPARED TEST LABELS
# ============================================================

print("\n" + "=" * 70)
print("PREPARED TEST LABEL DISTRIBUTION")
print("=" * 70)

unique_labels, counts = np.unique(
    y_test,
    return_counts=True
)

label_classes = np.load(
    f"{PREPARED_FOLDER}/label_classes.npy",
    allow_pickle=True
)

for label, count in zip(
    unique_labels,
    counts
):

    print(
        f"{label:>3}: "
        f"{str(label_classes[label]):<10} "
        f"{count}"
    )


# ============================================================
# LOAD RAW FEATURE CSV
# ============================================================

print("\n" + "=" * 70)
print("CHECKING ORIGINAL FEATURE CSV")
print("=" * 70)

df = pd.read_csv(
    FEATURE_CSV
)

song_df = df[
    df["song"] == SONG_NAME
].copy()

print(
    "Selected song:",
    SONG_NAME
)

print(
    "Song rows:",
    len(song_df)
)

print(
    "Song feature columns:",
    len(
        [
            c for c in df.columns
            if c.startswith("cqt_")
            or c.startswith("chroma_")
        ]
    )
)


# ============================================================
# ORIGINAL CSV CHROMA
# ============================================================

csv_feature_columns = [
    c
    for c in df.columns
    if c.startswith("cqt_")
    or c.startswith("chroma_")
]

csv_features = song_df[
    csv_feature_columns
].to_numpy(
    dtype=np.float32
)

csv_chroma = csv_features[
    :,
    CHROMA_START:CHROMA_END
]

print(
    "CSV chroma shape:",
    csv_chroma.shape
)

print(
    "CSV chroma minimum:",
    np.min(csv_chroma)
)

print(
    "CSV chroma maximum:",
    np.max(csv_chroma)
)

print(
    "CSV chroma mean:",
    np.mean(csv_chroma)
)

print(
    "CSV chroma std:",
    np.std(csv_chroma)
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FEATURE VERIFICATION SUMMARY")
print("=" * 70)

print(
    "Training prepared features:",
    X_train.shape
)

print(
    "Prepared test features:",
    X_test.shape
)

print(
    "Raw inference sequences:",
    inference_features.shape
)

print(
    "Expected model input:",
    "(11, 24)"
)

print(
    "\nIf the raw-audio inference statistics differ "
    "substantially from the prepared training features, "
    "we need to correct File 27 before using the model "
    "for UI predictions."
)

print("\nFILE 29 COMPLETE")