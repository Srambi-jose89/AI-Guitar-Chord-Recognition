import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# SETTINGS
# ============================================================

PREDICTION_FILE = Path(
    "predictions/31_refined_chord_timeline.csv"
)

ANNOTATION_FILE = Path(
    "combined_chord_annotations_9_songs_corrected_umbrella_ibiza.csv"
)

SONG_NAME = (
    "014_Evansence_-_My_inmortal"
)

OUTPUT_FOLDER = Path(
    "predictions"
)

OUTPUT_FILE = (
    OUTPUT_FOLDER /
    "32_audio_evaluation.csv"
)

SAMPLE_INTERVAL = 0.10


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

OUTPUT_FOLDER.mkdir(
    exist_ok=True
)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print("=" * 70)
print("LOADING REFINED PREDICTIONS")
print("=" * 70)

prediction_df = pd.read_csv(
    PREDICTION_FILE
)

print(
    "Prediction segments:",
    len(prediction_df)
)


# ============================================================
# LOAD ACTUAL ANNOTATIONS
# ============================================================

print("\n" + "=" * 70)
print("LOADING ACTUAL ANNOTATIONS")
print("=" * 70)

annotation_df = pd.read_csv(
    ANNOTATION_FILE
)

annotation_df = annotation_df[
    annotation_df["Song"] == SONG_NAME
].copy()

annotation_df = annotation_df.sort_values(
    "Start_Time"
).reset_index(
    drop=True
)

print(
    "Actual annotations:",
    len(annotation_df)
)


# ============================================================
# CHECK COLUMNS
# ============================================================

prediction_columns = [
    "Start_Time",
    "End_Time",
    "Chord"
]

annotation_columns = [
    "Start_Time",
    "End_Time",
    "Sounding_Chord"
]

for column in prediction_columns:

    if column not in prediction_df.columns:

        raise ValueError(
            f"Prediction file missing column: {column}"
        )


for column in annotation_columns:

    if column not in annotation_df.columns:

        raise ValueError(
            f"Annotation file missing column: {column}"
        )


# ============================================================
# DISPLAY TIME RANGES
# ============================================================

prediction_end = (
    prediction_df["End_Time"].max()
)

annotation_end = (
    annotation_df["End_Time"].max()
)

print("\n" + "=" * 70)
print("TIME RANGE CHECK")
print("=" * 70)

print(
    "Prediction timeline ends:",
    round(prediction_end, 3),
    "seconds"
)

print(
    "Annotation timeline ends:",
    round(annotation_end, 3),
    "seconds"
)

print(
    "Prediction coverage:",
    round(prediction_end, 3),
    "seconds"
)

print(
    "Actual annotation coverage:",
    round(annotation_end, 3),
    "seconds"
)


# ============================================================
# CREATE EVALUATION TIME POINTS
# ============================================================

evaluation_end = min(
    prediction_end,
    annotation_end
)

times = np.arange(
    0,
    evaluation_end,
    SAMPLE_INTERVAL
)

print("\n" + "=" * 70)
print("CREATING EVALUATION TIME POINTS")
print("=" * 70)

print(
    "Evaluation interval:",
    SAMPLE_INTERVAL,
    "seconds"
)

print(
    "Evaluation points:",
    len(times)
)


# ============================================================
# HELPER FUNCTION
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
# MATCH PREDICTIONS WITH GROUND TRUTH
# ============================================================

print("\n" + "=" * 70)
print("COMPARING PREDICTIONS WITH GROUND TRUTH")
print("=" * 70)

evaluation_rows = []

for time in times:

    actual = get_chord_at_time(
        annotation_df,
        time,
        "Sounding_Chord"
    )

    predicted = get_chord_at_time(
        prediction_df,
        time,
        "Chord"
    )

    # Only evaluate where both exist.

    if (
        actual is None
        or
        predicted is None
    ):

        continue

    evaluation_rows.append({

        "Time":
            round(time, 3),

        "Actual_Chord":
            actual,

        "Predicted_Chord":
            predicted,

        "Correct":
            actual == predicted
    })


evaluation_df = pd.DataFrame(
    evaluation_rows
)


# ============================================================
# CHECK EVALUATION DATA
# ============================================================

print(
    "Evaluation samples:",
    len(evaluation_df)
)

if len(evaluation_df) == 0:

    raise ValueError(
        "No overlapping prediction/annotation "
        "time points were found."
    )


# ============================================================
# OVERALL ACCURACY
# ============================================================

y_true = (
    evaluation_df[
        "Actual_Chord"
    ]
)

y_pred = (
    evaluation_df[
        "Predicted_Chord"
    ]
)

accuracy = accuracy_score(
    y_true,
    y_pred
)

correct = int(
    np.sum(
        y_true.values ==
        y_pred.values
    )
)

incorrect = (
    len(evaluation_df)
    -
    correct
)


print("\n" + "=" * 70)
print("OVERALL AUDIO EVALUATION")
print("=" * 70)

print(
    "Evaluation samples:",
    len(evaluation_df)
)

print(
    "Correct:",
    correct
)

print(
    "Incorrect:",
    incorrect
)

print(
    "Accuracy:",
    round(accuracy, 4)
)

print(
    "Accuracy (%):",
    f"{accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

labels = sorted(
    set(y_true)
    |
    set(y_pred)
)

report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    zero_division=0
)

print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

print(
    cm_df.to_string()
)


# ============================================================
# MOST COMMON ERRORS
# ============================================================

print("\n" + "=" * 70)
print("MOST COMMON MISCLASSIFICATIONS")
print("=" * 70)

errors = evaluation_df[
    evaluation_df["Correct"] == False
].copy()

if len(errors) > 0:

    error_summary = (
        errors
        .groupby(
            [
                "Actual_Chord",
                "Predicted_Chord"
            ]
        )
        .size()
        .reset_index(
            name="Count"
        )
        .sort_values(
            "Count",
            ascending=False
        )
    )

    print(
        error_summary.head(20)
        .to_string(index=False)
    )

else:

    print(
        "No incorrect predictions."
    )


# ============================================================
# CHORD-BY-CHORD ACCURACY
# ============================================================

print("\n" + "=" * 70)
print("CHORD-BY-CHORD ACCURACY")
print("=" * 70)

chord_results = []

for chord in sorted(
    y_true.unique()
):

    actual_mask = (
        y_true == chord
    )

    actual_count = int(
        actual_mask.sum()
    )

    correct_count = int(
        (
            actual_mask
            &
            (y_pred == chord)
        ).sum()
    )

    chord_accuracy = (
        correct_count
        /
        actual_count
        if actual_count > 0
        else 0
    )

    chord_results.append({

        "Chord":
            chord,

        "Actual_Samples":
            actual_count,

        "Correct":
            correct_count,

        "Accuracy":
            round(
                chord_accuracy,
                4
            ),

        "Accuracy_Percent":
            round(
                chord_accuracy * 100,
                2
            )
    })


chord_accuracy_df = pd.DataFrame(
    chord_results
)

print(
    chord_accuracy_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE DETAILED EVALUATION
# ============================================================

evaluation_df.to_csv(
    OUTPUT_FILE,
    index=False
)

cm_df.to_csv(
    OUTPUT_FOLDER /
    "32_confusion_matrix.csv"
)

chord_accuracy_df.to_csv(
    OUTPUT_FOLDER /
    "32_chord_accuracy.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FILE 32 COMPLETE")
print("=" * 70)

print(
    "Song:",
    SONG_NAME
)

print(
    "Evaluation samples:",
    len(evaluation_df)
)

print(
    "Correct:",
    correct
)

print(
    "Incorrect:",
    incorrect
)

print(
    "Accuracy:",
    f"{accuracy * 100:.2f}%"
)

print(
    "\nSaved:"
)

print(
    OUTPUT_FILE
)

print(
    OUTPUT_FOLDER /
    "32_confusion_matrix.csv"
)

print(
    OUTPUT_FOLDER /
    "32_chord_accuracy.csv"
)