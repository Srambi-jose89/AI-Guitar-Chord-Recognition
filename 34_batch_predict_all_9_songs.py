import joblib
import numpy as np
import pandas as pd
import librosa
import tensorflow as tf

from pathlib import Path


# ============================================================
# 1. SETTINGS
# ============================================================

AUDIO_FOLDER = Path(
    r"C:\PyCharmMiscProject\Chord Annotation Tool\songs"
)

MODEL_PATH = Path(
    "models/chroma_delta_cnn_lstm.keras"
)

SCALER_PATH = Path(
    "prepared_ml_data/standard_scaler.joblib"
)

LABEL_PATH = Path(
    "prepared_ml_data/label_classes.npy"
)

OUTPUT_FOLDER = Path(
    "predictions/all_songs"
)

SAMPLE_RATE = 22050
HOP_LENGTH = 512

N_BINS = 84
BINS_PER_OCTAVE = 12

WINDOW_SIZE = 11


# ============================================================
# 2. CREATE OUTPUT FOLDER
# ============================================================

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. SONG FILES
# ============================================================

SONG_FILES = [

    "003_Avril_Lavigne_-_Wish_You_Were_Here_Acoustic.mp3",

    "004_Backstreet_Boys_-_Imcomplete.mp3",

    "005_Boyce_Avenue_-_Umbrella_Rihanna_acoustic_cover.mp3",

    "006_Corey_Gray_-_I_Took_a_Pill_in_Ibiza_Acoustic_Version.mp3",

    "012_Elvis_Presley_-_I_Cant_Help_Falling_In_Love_With_You.mp3",

    "014_Evansence_-_My_inmortal.mp3",

    "018_Guns_And_Roses_-_Don_t_You_Cry.mp3",

    "022_Johm_Denver_-_Leaving_On_A_Jet_Plane.mp3",

    "023_Keane_-_Somewhere_Only_We_Know.mp3"
]


# ============================================================
# 4. LOAD MODEL
# ============================================================

print("=" * 70)
print("LOADING FINAL CHROMA + DELTA CNN-LSTM MODEL")
print("=" * 70)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )


model = tf.keras.models.load_model(
    MODEL_PATH
)

print(
    "Model loaded successfully."
)


# ============================================================
# 5. LOAD STANDARD SCALER
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINING STANDARD SCALER")
print("=" * 70)

if not SCALER_PATH.exists():

    raise FileNotFoundError(
        f"Scaler not found:\n{SCALER_PATH}"
    )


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
        "Scaler does not contain 96 features."
    )


# ============================================================
# 6. LOAD LABEL CLASSES
# ============================================================

print("\n" + "=" * 70)
print("LOADING LABEL CLASSES")
print("=" * 70)

if not LABEL_PATH.exists():

    raise FileNotFoundError(
        f"Label classes not found:\n{LABEL_PATH}"
    )


label_classes = np.load(
    LABEL_PATH,
    allow_pickle=True
)

print(
    "Number of classes:",
    len(label_classes)
)

for index, chord in enumerate(
    label_classes
):

    print(
        f"{index:2d}: {chord}"
    )


# ============================================================
# 7. FEATURE EXTRACTION FUNCTION
# ============================================================

def extract_features(
    audio_path
):

    print("\n" + "-" * 70)

    print(
        "PROCESSING:",
        audio_path.name
    )

    print("-" * 70)


    # --------------------------------------------------------
    # LOAD AUDIO
    # --------------------------------------------------------

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    duration = (
        len(y) / sr
    )

    print(
        "Sample rate:",
        sr
    )

    print(
        "Duration:",
        round(duration, 2),
        "seconds"
    )


    # --------------------------------------------------------
    # CQT
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # CHROMA
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # ALIGN FRAME COUNTS
    # --------------------------------------------------------

    frame_count = min(
        cqt_magnitude.shape[1],
        chroma.shape[1]
    )

    cqt_magnitude = (
        cqt_magnitude[
            :,
            :frame_count
        ]
    )

    chroma = (
        chroma[
            :,
            :frame_count
        ]
    )


    # --------------------------------------------------------
    # CREATE 96 FEATURES
    #
    # 0-83  = CQT
    # 84-95 = Chroma
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # APPLY TRAINING STANDARD SCALER
    # --------------------------------------------------------

    scaled_features = scaler.transform(
        raw_features
    )

    print(
        "Scaled feature matrix:",
        scaled_features.shape
    )


    # --------------------------------------------------------
    # EXTRACT SCALED CHROMA
    # --------------------------------------------------------

    scaled_chroma = (
        scaled_features[
            :,
            84:96
        ]
    )

    print(
        "Scaled chroma:",
        scaled_chroma.shape
    )


    # --------------------------------------------------------
    # CREATE DELTA
    # --------------------------------------------------------

    delta = np.zeros_like(
        scaled_chroma
    )

    delta[1:] = (
        scaled_chroma[1:]
        -
        scaled_chroma[:-1]
    )

    print(
        "Delta:",
        delta.shape
    )


    # --------------------------------------------------------
    # COMBINE CHROMA + DELTA
    #
    # 12 chroma + 12 delta = 24
    # --------------------------------------------------------

    combined_features = np.concatenate(
        [
            scaled_chroma,
            delta
        ],
        axis=1
    )

    print(
        "Combined features:",
        combined_features.shape
    )


    if combined_features.shape[1] != 24:

        raise ValueError(
            "Expected 24 Chroma + Delta features."
        )


    # --------------------------------------------------------
    # CREATE TIME AXIS
    # --------------------------------------------------------

    frame_times = librosa.frames_to_time(
        np.arange(frame_count),
        sr=sr,
        hop_length=HOP_LENGTH
    )


    # --------------------------------------------------------
    # CREATE 11-FRAME TEMPORAL SEQUENCES
    # --------------------------------------------------------

    sequences = []
    sequence_times = []


    for i in range(
        frame_count - WINDOW_SIZE + 1
    ):

        sequences.append(
            combined_features[
                i:
                i + WINDOW_SIZE
            ]
        )

        sequence_times.append(
            frame_times[
                i + WINDOW_SIZE - 1
            ]
        )


    sequences = np.asarray(
        sequences,
        dtype=np.float32
    )

    sequence_times = np.asarray(
        sequence_times,
        dtype=np.float32
    )


    print(
        "Sequence shape:",
        sequences.shape
    )

    print(
        "Time shape:",
        sequence_times.shape
    )


    # --------------------------------------------------------
    # FINAL MODEL INPUT CHECK
    # --------------------------------------------------------

    expected_shape = (
        WINDOW_SIZE,
        24
    )

    actual_shape = (
        sequences.shape[1],
        sequences.shape[2]
    )


    if actual_shape != expected_shape:

        raise ValueError(
            f"Expected model input "
            f"{expected_shape}, "
            f"got {actual_shape}"
        )


    return (
        sequences,
        sequence_times
    )


# ============================================================
# 8. PROCESS ALL 9 SONGS
# ============================================================

successful = []
failed = []


for filename in SONG_FILES:

    audio_path = (
        AUDIO_FOLDER /
        filename
    )


    # --------------------------------------------------------
    # CHECK AUDIO FILE
    # --------------------------------------------------------

    if not audio_path.exists():

        print("\n" + "=" * 70)

        print(
            "AUDIO FILE NOT FOUND:"
        )

        print(
            audio_path
        )

        failed.append(
            filename
        )

        continue


    try:

        # ----------------------------------------------------
        # EXTRACT FEATURES
        # ----------------------------------------------------

        X, times = extract_features(
            audio_path
        )


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("PREDICTING CHORDS")
        print("=" * 70)


        probabilities = model.predict(
            X,
            batch_size=64,
            verbose=1
        )


        # ----------------------------------------------------
        # PREDICTED LABELS
        # ----------------------------------------------------

        predicted_labels = np.argmax(
            probabilities,
            axis=1
        )


        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence = np.max(
            probabilities,
            axis=1
        )


        # ----------------------------------------------------
        # CONVERT LABELS TO CHORD NAMES
        # ----------------------------------------------------

        predicted_chords = [

            str(
                label_classes[label]
            )

            for label in predicted_labels
        ]


        # ----------------------------------------------------
        # CREATE OUTPUT DATAFRAME
        # ----------------------------------------------------

        output_df = pd.DataFrame({

            "Start_Time":
                times,

            "Predicted_Label":
                predicted_labels,

            "Predicted_Chord":
                predicted_chords,

            "Confidence":
                confidence
        })


        # ----------------------------------------------------
        # SAVE PREDICTIONS
        # ----------------------------------------------------

        song_name = (
            audio_path.stem
        )

        output_file = (
            OUTPUT_FOLDER /
            f"{song_name}_predictions.csv"
        )


        output_df.to_csv(
            output_file,
            index=False
        )


        # ----------------------------------------------------
        # SONG SUMMARY
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("PREDICTION COMPLETE")
        print("=" * 70)

        print(
            "Song:",
            song_name
        )

        print(
            "Total predictions:",
            len(output_df)
        )

        print(
            "Average confidence:",
            f"{confidence.mean() * 100:.2f}%"
        )

        print(
            "Minimum confidence:",
            f"{confidence.min() * 100:.2f}%"
        )

        print(
            "Maximum confidence:",
            f"{confidence.max() * 100:.2f}%"
        )


        print(
            "\nMost common predicted chords:"
        )

        print(
            output_df[
                "Predicted_Chord"
            ]
            .value_counts()
            .head(10)
            .to_string()
        )


        print(
            "\nSaved:"
        )

        print(
            output_file
        )


        successful.append(
            filename
        )


    except Exception as error:

        print("\n" + "=" * 70)

        print(
            "ERROR PROCESSING SONG:"
        )

        print(
            filename
        )

        print(
            "Error:",
            error
        )

        failed.append(
            filename
        )


# ============================================================
# 9. FINAL BATCH SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("BATCH PREDICTION COMPLETE")
print("=" * 70)


print(
    "Total songs:",
    len(SONG_FILES)
)

print(
    "Successfully processed:",
    len(successful)
)

print(
    "Failed:",
    len(failed)
)


# ============================================================
# SUCCESSFUL SONGS
# ============================================================

if len(successful) > 0:

    print("\nSuccessful songs:")

    for song in successful:

        print(
            "  ✓",
            song
        )


# ============================================================
# FAILED SONGS
# ============================================================

if len(failed) > 0:

    print("\nFailed songs:")

    for song in failed:

        print(
            "  ✗",
            song
        )


# ============================================================
# OUTPUT FOLDER
# ============================================================

print("\nPrediction folder:")

print(
    OUTPUT_FOLDER.resolve()
)


# ============================================================
# FINAL STATUS
# ============================================================

if len(successful) == len(SONG_FILES):

    print("\n" + "=" * 70)
    print("ALL 9 SONGS PROCESSED SUCCESSFULLY")
    print("=" * 70)

else:

    print("\n" + "=" * 70)
    print("BATCH PROCESSING FINISHED WITH SOME FAILURES")
    print("=" * 70)


print("\n" + "=" * 70)
print("FILE 34 COMPLETE")
print("=" * 70)