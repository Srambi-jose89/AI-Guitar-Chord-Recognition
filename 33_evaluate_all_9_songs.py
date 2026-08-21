import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


# ============================================================
# SETTINGS
# ============================================================

ANNOTATION_FILE = Path(
    "combined_chord_annotations_9_songs_corrected_umbrella_ibiza.csv"
)

PREDICTION_FOLDER = Path(
    "predictions"
)

OUTPUT_FOLDER = Path(
    "predictions"
)

SAMPLE_INTERVAL = 0.10


# ============================================================
# SONGS
# ============================================================

SONGS = [
    "003_Avril_Lavigne_-_Wish_You_Were_Here_Acoustic",
    "004_Backstreet_Boys_-_Imcomplete",
    "005_Boyce_Avenue_-_Umbrella_Rihanna_acoustic_cover",
    "006_Corey_Gray_-_I_Took_a_Pill_in_Ibiza_Acoustic_Version",
    "012_Elvis_Presley_-_I_Cant_Help_Falling_In_Love_With_You",
    "014_Evansence_-_My_inmortal",
    "018_Guns_And_Roses_-_Don_t_You_Cry",
    "022_Johm_Denver_-_Leaving_On_A_Jet_Plane",
    "023_Keane_-_Somewhere_Only_We_Know"
]


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

OUTPUT_FOLDER.mkdir(
    exist_ok=True
)


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

print("=" * 70)
print("LOADING 9-SONG ANNOTATIONS")
print("=" * 70)

annotations_df = pd.read_csv(
    ANNOTATION_FILE
)

print(
    "Total annotations:",
    len(annotations_df)
)

print(
    "Songs:",
    annotations_df["Song"].nunique()
)


# ============================================================
# HELPER FUNCTION
# ============================================================

def find_prediction_file(song_name):

    # --------------------------------------------------------
    # First check the known My Immortal output.
    # --------------------------------------------------------

    if song_name == "014_Evansence_-_My_inmortal":

        path = (
            PREDICTION_FOLDER /
            "28_audio_chord_predictions.csv"
        )

        if path.exists():

            return path


    # --------------------------------------------------------
    # Try song-name based prediction files.
    # --------------------------------------------------------

    possible_files = [
        PREDICTION_FOLDER /
        f"{song_name}_predictions.csv",

        PREDICTION_FOLDER /
        f"{song_name}_chord_predictions.csv",

        PREDICTION_FOLDER /
        f"{song_name}_audio_chord_predictions.csv"
    ]

    for path in possible_files:

        if path.exists():

            return path


    return None


# ============================================================
# HELPER: GET CHORD AT TIME
# ============================================================

def get_chord_at_time(
    dataframe,
    time,
    chord_column
):

    matching = dataframe[
        (dataframe["Start_Time"] <= time)
        &
        (time < dataframe["End_Time"])
    ]

    if len(matching) == 0:

        return None

    return str(
        matching.iloc[0][chord_column]
    )


# ============================================================
# EVALUATE SONG
# ============================================================

def evaluate_song(
    song_name,
    prediction_file
):

    print("\n" + "=" * 70)
    print(
        "EVALUATING:",
        song_name
    )
    print("=" * 70)

    prediction_df = pd.read_csv(
        prediction_file
    )

    song_annotations = annotations_df[
        annotations_df["Song"] == song_name
    ].copy()

    song_annotations = (
        song_annotations
        .sort_values("Start_Time")
        .reset_index(drop=True)
    )

    prediction_df = (
        prediction_df
        .sort_values("Start_Time")
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # Check columns
    # --------------------------------------------------------

    required_prediction_columns = [
        "Start_Time",
        "Predicted_Chord"
    ]

    for column in required_prediction_columns:

        if column not in prediction_df.columns:

            raise ValueError(
                f"{prediction_file} is missing "
                f"column: {column}"
            )


    required_annotation_columns = [
        "Start_Time",
        "End_Time",
        "Sounding_Chord"
    ]

    for column in required_annotation_columns:

        if column not in song_annotations.columns:

            raise ValueError(
                f"Annotation data is missing "
                f"column: {column}"
            )


    # --------------------------------------------------------
    # Convert frame predictions to segments
    # --------------------------------------------------------

    prediction_times = (
        prediction_df["Start_Time"]
        .values
    )

    prediction_chords = (
        prediction_df["Predicted_Chord"]
        .astype(str)
        .values
    )


    if len(prediction_times) < 2:

        print(
            "Not enough predictions."
        )

        return None


    frame_interval = np.median(
        np.diff(prediction_times)
    )


    prediction_segments = []

    for i in range(
        len(prediction_times)
    ):

        start_time = (
            prediction_times[i]
        )

        if i + 1 < len(prediction_times):

            end_time = (
                prediction_times[i + 1]
            )

        else:

            end_time = (
                start_time
                +
                frame_interval
            )

        prediction_segments.append({

            "Start_Time":
                start_time,

            "End_Time":
                end_time,

            "Chord":
                prediction_chords[i]
        })


    prediction_segments_df = (
        pd.DataFrame(
            prediction_segments
        )
    )


    # --------------------------------------------------------
    # Determine overlap
    # --------------------------------------------------------

    annotation_end = (
        song_annotations["End_Time"]
        .max()
    )

    prediction_end = (
        prediction_segments_df["End_Time"]
        .max()
    )

    evaluation_end = min(
        annotation_end,
        prediction_end
    )


    # --------------------------------------------------------
    # Evaluation points
    # --------------------------------------------------------

    times = np.arange(
        0,
        evaluation_end,
        SAMPLE_INTERVAL
    )

    y_true = []
    y_pred = []

    for time in times:

        actual = get_chord_at_time(
            song_annotations,
            time,
            "Sounding_Chord"
        )

        predicted = get_chord_at_time(
            prediction_segments_df,
            time,
            "Chord"
        )

        if (
            actual is None
            or
            predicted is None
        ):

            continue

        y_true.append(
            actual
        )

        y_pred.append(
            predicted
        )


    if len(y_true) == 0:

        print(
            "No overlapping evaluation points."
        )

        return None


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    )


    print(
        "Evaluation samples:",
        len(y_true)
    )

    print(
        "Accuracy:",
        f"{accuracy * 100:.2f}%"
    )

    print(
        "Weighted precision:",
        f"{precision:.4f}"
    )

    print(
        "Weighted recall:",
        f"{recall:.4f}"
    )

    print(
        "Weighted F1:",
        f"{f1:.4f}"
    )


    return {

        "Song":
            song_name,

        "Prediction_File":
            str(prediction_file),

        "Evaluation_Samples":
            len(y_true),

        "Annotation_Duration":
            annotation_end,

        "Prediction_Duration":
            prediction_end,

        "Evaluation_Duration":
            evaluation_end,

        "Accuracy":
            accuracy,

        "Accuracy_Percent":
            accuracy * 100,

        "Weighted_Precision":
            precision,

        "Weighted_Recall":
            recall,

        "Weighted_F1":
            f1
    }


# ============================================================
# RUN EVALUATION
# ============================================================

results = []

missing_songs = []


for song in SONGS:

    prediction_file = (
        find_prediction_file(song)
    )

    if prediction_file is None:

        print("\n" + "-" * 70)

        print(
            "NO PREDICTION FILE FOUND:"
        )

        print(song)

        missing_songs.append(
            song
        )

        continue


    result = evaluate_song(
        song,
        prediction_file
    )

    if result is not None:

        results.append(
            result
        )


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_file = (
    OUTPUT_FOLDER /
    "33_all_song_evaluation.csv"
)

results_df.to_csv(
    results_file,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("ALL AVAILABLE SONG RESULTS")
print("=" * 70)

if len(results_df) > 0:

    display_columns = [
        "Song",
        "Evaluation_Samples",
        "Accuracy_Percent",
        "Weighted_Precision",
        "Weighted_Recall",
        "Weighted_F1"
    ]

    print(
        results_df[
            display_columns
        ].to_string(
            index=False
        )
    )

else:

    print(
        "No songs could be evaluated."
    )


# ============================================================
# OVERALL METRICS
# ============================================================

print("\n" + "=" * 70)
print("OVERALL AVAILABLE-SONG PERFORMANCE")
print("=" * 70)

if len(results_df) > 0:

    total_samples = (
        results_df[
            "Evaluation_Samples"
        ].sum()
    )

    weighted_accuracy = (
        (
            results_df["Accuracy"]
            *
            results_df[
                "Evaluation_Samples"
            ]
        ).sum()
        /
        total_samples
    )

    weighted_precision = (
        (
            results_df[
                "Weighted_Precision"
            ]
            *
            results_df[
                "Evaluation_Samples"
            ]
        ).sum()
        /
        total_samples
    )

    weighted_recall = (
        (
            results_df[
                "Weighted_Recall"
            ]
            *
            results_df[
                "Evaluation_Samples"
            ]
        ).sum()
        /
        total_samples
    )

    weighted_f1 = (
        (
            results_df[
                "Weighted_F1"
            ]
            *
            results_df[
                "Evaluation_Samples"
            ]
        ).sum()
        /
        total_samples
    )


    print(
        "Songs evaluated:",
        len(results_df)
    )

    print(
        "Total evaluation samples:",
        total_samples
    )

    print(
        "Overall accuracy:",
        f"{weighted_accuracy * 100:.2f}%"
    )

    print(
        "Weighted precision:",
        f"{weighted_precision:.4f}"
    )

    print(
        "Weighted recall:",
        f"{weighted_recall:.4f}"
    )

    print(
        "Weighted F1:",
        f"{weighted_f1:.4f}"
    )


# ============================================================
# MISSING SONGS
# ============================================================

print("\n" + "=" * 70)
print("MISSING PREDICTION FILES")
print("=" * 70)

if len(missing_songs) == 0:

    print(
        "All 9 songs have prediction files."
    )

else:

    for song in missing_songs:

        print(
            "-",
            song
        )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FILE 33 COMPLETE")
print("=" * 70)

print(
    "Saved:",
    results_file
)