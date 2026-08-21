import numpy as np
import librosa
import joblib

from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

AUDIO_PATH = Path(
    r"C:\PyCharmMiscProject\Chord Annotation Tool\songs\014_Evansence_-_My_inmortal.mp3"
)

OUTPUT_FOLDER = Path(
    "inference_features"
)

SCALER_PATH = Path(
    "prepared_ml_data/standard_scaler.pkl"
)

SAMPLE_RATE = 22050
HOP_LENGTH = 512

N_BINS = 84
BINS_PER_OCTAVE = 12

WINDOW_SIZE = 11

# Original feature layout:
# 0-83  = CQT
# 84-95 = Chroma

CHROMA_START = 84
CHROMA_END = 96


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

OUTPUT_FOLDER.mkdir(
    exist_ok=True
)


# ============================================================
# CHECK FILES
# ============================================================

print("=" * 70)
print("CORRECTED AUDIO FEATURE EXTRACTION")
print("=" * 70)

if not AUDIO_PATH.exists():

    raise FileNotFoundError(
        f"Audio file not found:\n{AUDIO_PATH}"
    )

if not SCALER_PATH.exists():

    raise FileNotFoundError(
        f"StandardScaler not found:\n{SCALER_PATH}"
    )


print(
    "Audio:",
    AUDIO_PATH.name
)

print(
    "Scaler:",
    SCALER_PATH
)


# ============================================================
# LOAD SCALER
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINING STANDARD SCALER")
print("=" * 70)

scaler = joblib.load(
    SCALER_PATH
)

print(
    "Scaler loaded successfully."
)

print(
    "Expected number of features:",
    scaler.n_features_in_
)

if scaler.n_features_in_ != 96:

    raise ValueError(
        "The saved scaler does not expect 96 features."
    )


# ============================================================
# LOAD AUDIO
# ============================================================

print("\n" + "=" * 70)
print("LOADING AUDIO")
print("=" * 70)

y, sr = librosa.load(
    AUDIO_PATH,
    sr=SAMPLE_RATE,
    mono=True
)

duration = len(y) / sr

print(
    "Sample rate:",
    sr
)

print(
    "Samples:",
    len(y)
)

print(
    "Duration:",
    round(duration, 2),
    "seconds"
)


# ============================================================
# CQT
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTING CQT")
print("=" * 70)

cqt = librosa.cqt(
    y,
    sr=sr,
    hop_length=HOP_LENGTH,
    n_bins=N_BINS,
    bins_per_octave=BINS_PER_OCTAVE
)

cqt_magnitude = np.abs(
    cqt
)

print(
    "CQT shape:",
    cqt_magnitude.shape
)


# ============================================================
# CHROMA
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTING CHROMA")
print("=" * 70)

chroma = librosa.feature.chroma_cqt(
    y=y,
    sr=sr,
    hop_length=HOP_LENGTH,
    n_chroma=12
)

print(
    "Chroma shape:",
    chroma.shape
)


# ============================================================
# CHECK FRAME COUNTS
# ============================================================

if cqt_magnitude.shape[1] != chroma.shape[1]:

    raise ValueError(
        "CQT and Chroma frame counts do not match."
    )


number_of_frames = chroma.shape[1]


# ============================================================
# CREATE 96-FEATURE MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CREATING 96-FEATURE MATRIX")
print("=" * 70)

# Training feature order:
#
# cqt_0 ... cqt_83
# chroma_0 ... chroma_11

raw_features = np.concatenate(
    [
        cqt_magnitude.T,
        chroma.T
    ],
    axis=1
)

print(
    "Raw feature matrix:",
    raw_features.shape
)

if raw_features.shape[1] != 96:

    raise ValueError(
        f"Expected 96 features, "
        f"got {raw_features.shape[1]}"
    )


# ============================================================
# APPLY EXACT TRAINING SCALER
# ============================================================

print("\n" + "=" * 70)
print("APPLYING TRAINING STANDARD SCALER")
print("=" * 70)

scaled_features = scaler.transform(
    raw_features
)

print(
    "Scaled feature matrix:",
    scaled_features.shape
)

print(
    "Scaled minimum:",
    np.min(scaled_features)
)

print(
    "Scaled maximum:",
    np.max(scaled_features)
)

print(
    "Scaled mean:",
    np.mean(scaled_features)
)

print(
    "Scaled standard deviation:",
    np.std(scaled_features)
)


# ============================================================
# EXTRACT SCALED CHROMA
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTING SCALED CHROMA")
print("=" * 70)

scaled_chroma = scaled_features[
    :,
    CHROMA_START:CHROMA_END
]

print(
    "Scaled chroma shape:",
    scaled_chroma.shape
)

print(
    "Scaled chroma minimum:",
    np.min(scaled_chroma)
)

print(
    "Scaled chroma maximum:",
    np.max(scaled_chroma)
)

print(
    "Scaled chroma mean:",
    np.mean(scaled_chroma)
)

print(
    "Scaled chroma standard deviation:",
    np.std(scaled_chroma)
)


# ============================================================
# CREATE DELTA
# ============================================================

print("\n" + "=" * 70)
print("CREATING DELTA FROM SCALED CHROMA")
print("=" * 70)

delta = np.zeros_like(
    scaled_chroma
)

delta[1:] = (
    scaled_chroma[1:]
    -
    scaled_chroma[:-1]
)

print(
    "Delta shape:",
    delta.shape
)

print(
    "Delta minimum:",
    np.min(delta)
)

print(
    "Delta maximum:",
    np.max(delta)
)

print(
    "Delta mean:",
    np.mean(delta)
)

print(
    "Delta standard deviation:",
    np.std(delta)
)


# ============================================================
# COMBINE SCALED CHROMA + DELTA
# ============================================================

print("\n" + "=" * 70)
print("COMBINING CHROMA + DELTA")
print("=" * 70)

features_24 = np.concatenate(
    [
        scaled_chroma,
        delta
    ],
    axis=1
)

print(
    "Combined feature shape:",
    features_24.shape
)

if features_24.shape[1] != 24:

    raise ValueError(
        "Expected 24 features."
    )


# ============================================================
# CREATE TIME AXIS
# ============================================================

times = librosa.frames_to_time(
    np.arange(number_of_frames),
    sr=sr,
    hop_length=HOP_LENGTH
)


# ============================================================
# CREATE TEMPORAL SEQUENCES
# ============================================================

print("\n" + "=" * 70)
print("CREATING 11-FRAME SEQUENCES")
print("=" * 70)

sequences = []

sequence_times = []

for i in range(
    number_of_frames - WINDOW_SIZE + 1
):

    sequences.append(
        features_24[
            i:i + WINDOW_SIZE
        ]
    )

    sequence_times.append(
        times[
            i + WINDOW_SIZE - 1
        ]
    )


X_sequences = np.asarray(
    sequences,
    dtype=np.float32
)

sequence_times = np.asarray(
    sequence_times,
    dtype=np.float32
)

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

if X_sequences.ndim != 3:

    raise ValueError(
        "Sequence data is not 3-dimensional."
    )

if X_sequences.shape[1:] != (
    WINDOW_SIZE,
    24
):

    raise ValueError(
        f"Incorrect model input shape: "
        f"{X_sequences.shape[1:]}"
    )


if len(X_sequences) != len(sequence_times):

    raise ValueError(
        "Sequence and timestamp counts do not match."
    )


# ============================================================
# SAVE
# ============================================================

features_path = (
    OUTPUT_FOLDER /
    "chroma_delta_features.npy"
)

times_path = (
    OUTPUT_FOLDER /
    "sequence_times.npy"
)


np.save(
    features_path,
    X_sequences
)

np.save(
    times_path,
    sequence_times
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CORRECTED FEATURE EXTRACTION COMPLETE")
print("=" * 70)

print(
    "Audio duration:",
    round(duration, 2),
    "seconds"
)

print(
    "Total frames:",
    number_of_frames
)

print(
    "Total sequences:",
    len(X_sequences)
)

print(
    "Features per frame:",
    X_sequences.shape[2]
)

print(
    "Window size:",
    WINDOW_SIZE
)

print(
    "\nSaved:"
)

print(
    features_path
)

print(
    times_path
)

print("\nDONE!")