import os
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/chroma_delta_cnn_lstm.keras"

LABEL_PATH = "prepared_ml_data/label_classes.npy"

FEATURE_CSV = (
    "all_9_songs_cqt_chroma_features.csv"
)

WINDOW_SIZE = 11

CHROMA_START = 84
CHROMA_END = 96


# ============================================================
# SELECT SONG
# ============================================================

SONG_NAME = (
    "014_Evansence_-_My_inmortal"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("LOADING CHROMA + DELTA CNN + LSTM MODEL")
print("=" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# LOAD LABEL CLASSES
# ============================================================

label_classes = np.load(
    LABEL_PATH,
    allow_pickle=True
)

print(
    "Number of classes:",
    len(label_classes)
)


# ============================================================
# LOAD FEATURE DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING FEATURE DATA")
print("=" * 70)

df = pd.read_csv(
    FEATURE_CSV
)

print(
    "Total rows:",
    len(df)
)

print(
    "Songs:",
    df["song"].nunique()
)


# ============================================================
# SELECT SONG
# ============================================================

song_df = df[
    df["song"] == SONG_NAME
].copy()

if song_df.empty:

    raise ValueError(
        f"Song not found: {SONG_NAME}"
    )


print(
    "Selected song:",
    SONG_NAME
)

print(
    "Frames:",
    len(song_df)
)


# ============================================================
# EXTRACT FEATURE COLUMNS
# ============================================================

feature_columns = [
    column
    for column in df.columns
    if column.startswith("cqt_")
    or column.startswith("chroma_")
]


print(
    "Number of feature columns:",
    len(feature_columns)
)


# ============================================================
# EXTRACT CHROMA
# ============================================================

X = song_df[
    feature_columns
].to_numpy(
    dtype=np.float32
)


print(
    "Original feature shape:",
    X.shape
)


# ============================================================
# EXTRACT CHROMA
# ============================================================

chroma = X[
    :,
    CHROMA_START:CHROMA_END
]


print(
    "Chroma shape:",
    chroma.shape
)


# ============================================================
# CREATE DELTA
# ============================================================

delta = np.zeros_like(
    chroma
)

delta[1:] = (
    chroma[1:]
    -
    chroma[:-1]
)


print(
    "Delta shape:",
    delta.shape
)


# ============================================================
# COMBINE CHROMA + DELTA
# ============================================================

features = np.concatenate(
    [
        chroma,
        delta
    ],
    axis=1
)


print(
    "Chroma + Delta shape:",
    features.shape
)


# ============================================================
# CREATE TEMPORAL SEQUENCES
# ============================================================

sequences = []

sequence_positions = []


for i in range(
    len(features) - WINDOW_SIZE + 1
):

    sequence = features[
        i:i + WINDOW_SIZE
    ]

    sequences.append(
        sequence
    )

    sequence_positions.append(
        i + WINDOW_SIZE - 1
    )


X_sequences = np.asarray(
    sequences,
    dtype=np.float32
)


print("\n" + "=" * 70)
print("TEMPORAL SEQUENCES")
print("=" * 70)

print(
    "Sequence shape:",
    X_sequences.shape
)

print(
    "Expected:",
    "(number_of_sequences, 11, 24)"
)


# ============================================================
# SAFETY CHECK
# ============================================================

if X_sequences.shape[1:] != (
    WINDOW_SIZE,
    24
):

    raise ValueError(
        "Incorrect model input shape."
    )


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING CHORD PREDICTIONS")
print("=" * 70)

probabilities = model.predict(
    X_sequences,
    verbose=1
)


predicted_labels = np.argmax(
    probabilities,
    axis=1
)


confidence = np.max(
    probabilities,
    axis=1
)


# ============================================================
# CONVERT LABELS TO CHORDS
# ============================================================

predicted_chords = [
    str(label_classes[label])
    for label in predicted_labels
]


# ============================================================
# DISPLAY PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("CHORD PREDICTIONS")
print("=" * 70)

for i in range(
    len(predicted_chords)
):

    frame = sequence_positions[i]

    chord = predicted_chords[i]

    score = confidence[i]

    print(
        f"Frame {frame:>5} | "
        f"Chord: {chord:<10} | "
        f"Confidence: {score * 100:6.2f}%"
    )


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTION")
print("=" * 70)

unique_labels, counts = np.unique(
    predicted_labels,
    return_counts=True
)

for label, count in zip(
    unique_labels,
    counts
):

    print(
        f"{str(label_classes[label]):<12} "
        f"{count}"
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

output_folder = "predictions"

os.makedirs(
    output_folder,
    exist_ok=True
)


output_csv = os.path.join(
    output_folder,
    "24_predictions.csv"
)


prediction_df = pd.DataFrame({

    "Frame":
        sequence_positions,

    "Predicted_Chord":
        predicted_chords,

    "Confidence":
        confidence

})


prediction_df.to_csv(
    output_csv,
    index=False
)


print("\n" + "=" * 70)
print("PREDICTIONS SAVED")
print("=" * 70)

print(
    output_csv
)


print("\n" + "=" * 70)
print("FILE 24 COMPLETE")
print("=" * 70)