import os
import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/chroma_delta_cnn_lstm.keras"

FEATURE_PATH = (
    "inference_features/chroma_delta_features.npy"
)

TIME_PATH = (
    "inference_features/sequence_times.npy"
)

LABEL_PATH = (
    "prepared_ml_data/label_classes.npy"
)

OUTPUT_FOLDER = "predictions"

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "28_audio_chord_predictions.csv"
)


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("LOADING CHROMA + DELTA CNN-LSTM MODEL")
print("=" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# LOAD FEATURES
# ============================================================

print("\n" + "=" * 70)
print("LOADING AUDIO FEATURES")
print("=" * 70)

X = np.load(
    FEATURE_PATH
)

times = np.load(
    TIME_PATH
)

label_classes = np.load(
    LABEL_PATH,
    allow_pickle=True
)

print(
    "Feature shape:",
    X.shape
)

print(
    "Time shape:",
    times.shape
)

print(
    "Number of classes:",
    len(label_classes)
)


# ============================================================
# SAFETY CHECK
# ============================================================

if X.ndim != 3:
    raise ValueError(
        f"Expected 3D input, got {X.ndim}D"
    )

if X.shape[1:] != (11, 24):
    raise ValueError(
        f"Expected (11, 24), got {X.shape[1:]}"
    )

if len(X) != len(times):
    raise ValueError(
        "Number of sequences and timestamps do not match."
    )


# ============================================================
# PREDICT
# ============================================================

print("\n" + "=" * 70)
print("PREDICTING CHORDS")
print("=" * 70)

probabilities = model.predict(
    X,
    batch_size=64,
    verbose=1
)


# ============================================================
# GET PREDICTED LABELS
# ============================================================

predicted_labels = np.argmax(
    probabilities,
    axis=1
)

confidence = np.max(
    probabilities,
    axis=1
)


# ============================================================
# CONVERT LABELS TO CHORD NAMES
# ============================================================

predicted_chords = [
    str(label_classes[label])
    for label in predicted_labels
]


# ============================================================
# CREATE RESULT DATAFRAME
# ============================================================

results = pd.DataFrame({

    "Start_Time":
        times,

    "Predicted_Chord":
        predicted_chords,

    "Confidence":
        confidence

})


# ============================================================
# SAVE RESULTS
# ============================================================

results.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY FIRST PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("FIRST 30 PREDICTIONS")
print("=" * 70)

print(
    results.head(30).to_string(
        index=False
    )
)


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTION")
print("=" * 70)

distribution = (
    results["Predicted_Chord"]
    .value_counts()
)

print(
    distribution.to_string()
)


# ============================================================
# CONFIDENCE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CONFIDENCE SUMMARY")
print("=" * 70)

print(
    f"Average confidence: "
    f"{confidence.mean() * 100:.2f}%"
)

print(
    f"Minimum confidence: "
    f"{confidence.min() * 100:.2f}%"
)

print(
    f"Maximum confidence: "
    f"{confidence.max() * 100:.2f}%"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FILE 28 COMPLETE")
print("=" * 70)

print(
    "Total predictions:",
    len(results)
)

print(
    "Saved:",
    OUTPUT_FILE
)