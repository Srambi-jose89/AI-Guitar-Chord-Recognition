import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. PATHS
# ============================================================

ANNOTATION_PATH = Path(
    r"C:\PyCharmMiscProject\Chord Annotation Tool\combined_chord_annotations_9_songs_corrected_umbrella_ibiza.csv"
)

PREDICTION_FOLDER = Path(
    "predictions/all_songs"
)

OUTPUT_FOLDER = Path(
    "predictions/final_evaluation"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. SONG LIST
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
# 3. LOAD GROUND TRUTH
# ============================================================

print("=" * 70)
print("LOADING GROUND-TRUTH ANNOTATIONS")
print("=" * 70)

annotations_df = pd.read_csv(
    ANNOTATION_PATH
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
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_annotation_columns = [
    "Song",
    "Start_Time",
    "End_Time",
    "Sounding_Chord"
]

for column in required_annotation_columns:

    if column not in annotations_df.columns:

        raise ValueError(
            f"Missing annotation column: {column}"
        )


# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

def evaluate_song(
    song_name
):

    print("\n" + "=" * 70)
    print("EVALUATING:")
    print(song_name)
    print("=" * 70)


    # --------------------------------------------------------
    # Find prediction file
    # --------------------------------------------------------

    prediction_path = (
        PREDICTION_FOLDER /
        f"{song_name}_predictions.csv"
    )


    if not prediction_path.exists():

        print(
            "Prediction file not found:"
        )

        print(
            prediction_path
        )

        return None


    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    predictions = pd.read_csv(
        prediction_path
    )


    print(
        "Prediction rows:",
        len(predictions)
    )


    required_prediction_columns = [
        "Start_Time",
        "Predicted_Chord"
    ]


    for column in required_prediction_columns:

        if column not in predictions.columns:

            raise ValueError(
                f"Missing prediction column: {column}"
            )


    # --------------------------------------------------------
    # Load annotations for this song
    # --------------------------------------------------------

    actual = annotations_df[
        annotations_df["Song"] == song_name
    ].copy()


    actual = actual.sort_values(
        "Start_Time"
    )


    print(
        "Actual annotations:",
        len(actual)
    )


    if len(actual) == 0:

        print(
            "No annotations found."
        )

        return None


    # --------------------------------------------------------
    # Create evaluation points
    #
    # We use the prediction timestamps and determine
    # the ground-truth chord at each timestamp.
    # --------------------------------------------------------

    evaluation_rows = []


    for _, prediction in predictions.iterrows():

        time = prediction[
            "Start_Time"
        ]


        matching = actual[
            (actual["Start_Time"] <= time)
            &
            (time < actual["End_Time"])
        ]


        if len(matching) == 0:

            continue


        true_chord = matching.iloc[0][
            "Sounding_Chord"
        ]

        predicted_chord = prediction[
            "Predicted_Chord"
        ]


        evaluation_rows.append({

            "Song":
                song_name,

            "Time":
                time,

            "Actual_Chord":
                true_chord,

            "Predicted_Chord":
                predicted_chord,

            "Correct":
                true_chord == predicted_chord
        })


    evaluation_df = pd.DataFrame(
        evaluation_rows
    )


    if len(evaluation_df) == 0:

        print(
            "No overlapping evaluation points."
        )

        return None


    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    y_true = evaluation_df[
        "Actual_Chord"
    ]

    y_pred = evaluation_df[
        "Predicted_Chord"
    ]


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


    # --------------------------------------------------------
    # Print song results
    # --------------------------------------------------------

    print("\n" + "-" * 70)

    print(
        "Evaluation samples:",
        len(evaluation_df)
    )

    print(
        "Correct:",
        evaluation_df["Correct"].sum()
    )

    print(
        "Incorrect:",
        (~evaluation_df["Correct"]).sum()
    )

    print(
        "Accuracy:",
        f"{accuracy:.4f}"
    )

    print(
        "Accuracy (%):",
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


    # --------------------------------------------------------
    # Save detailed evaluation
    # --------------------------------------------------------

    evaluation_path = (
        OUTPUT_FOLDER /
        f"{song_name}_evaluation.csv"
    )


    evaluation_df.to_csv(
        evaluation_path,
        index=False
    )


    # --------------------------------------------------------
    # Return metrics
    # --------------------------------------------------------

    return {

        "Song":
            song_name,

        "Evaluation_Samples":
            len(evaluation_df),

        "Correct":
            int(
                evaluation_df["Correct"].sum()
            ),

        "Incorrect":
            int(
                (~evaluation_df["Correct"]).sum()
            ),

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
# 6. EVALUATE ALL SONGS
# ============================================================

results = []

all_evaluation_data = []


for song in SONGS:

    result = evaluate_song(
        song
    )

    if result is not None:

        results.append(
            result
        )


# ============================================================
# 7. RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n" + "=" * 70)
print("INDIVIDUAL SONG RESULTS")
print("=" * 70)


if len(results_df) > 0:

    print(
        results_df[
            [
                "Song",
                "Evaluation_Samples",
                "Accuracy_Percent",
                "Weighted_Precision",
                "Weighted_Recall",
                "Weighted_F1"
            ]
        ].to_string(
            index=False
        )
    )

else:

    print(
        "No songs were successfully evaluated."
    )


# ============================================================
# 8. SAVE SONG RESULTS
# ============================================================

results_path = (
    OUTPUT_FOLDER /
    "35_song_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# 9. CREATE COMBINED EVALUATION DATA
# ============================================================

combined_files = list(
    OUTPUT_FOLDER.glob(
        "*_evaluation.csv"
    )
)


combined_frames = []


for file in combined_files:

    if file.name == "35_song_results.csv":
        continue

    try:

        temp = pd.read_csv(
            file
        )

        combined_frames.append(
            temp
        )

    except Exception:

        pass


if combined_frames:

    combined_df = pd.concat(
        combined_frames,
        ignore_index=True
    )

else:

    combined_df = pd.DataFrame()


# ============================================================
# 10. OVERALL PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("OVERALL 9-SONG PERFORMANCE")
print("=" * 70)


if len(combined_df) > 0:

    y_true_all = combined_df[
        "Actual_Chord"
    ]

    y_pred_all = combined_df[
        "Predicted_Chord"
    ]


    overall_accuracy = (
        accuracy_score(
            y_true_all,
            y_pred_all
        )
    )


    overall_precision, overall_recall, overall_f1, _ = (
        precision_recall_fscore_support(
            y_true_all,
            y_pred_all,
            average="weighted",
            zero_division=0
        )
    )


    correct_total = (
        combined_df["Correct"].sum()
    )

    total_samples = (
        len(combined_df)
    )

    incorrect_total = (
        total_samples -
        correct_total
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
        "Correct predictions:",
        correct_total
    )

    print(
        "Incorrect predictions:",
        incorrect_total
    )

    print(
        "Overall accuracy:",
        f"{overall_accuracy * 100:.2f}%"
    )

    print(
        "Weighted precision:",
        f"{overall_precision:.4f}"
    )

    print(
        "Weighted recall:",
        f"{overall_recall:.4f}"
    )

    print(
        "Weighted F1:",
        f"{overall_f1:.4f}"
    )


else:

    print(
        "No combined evaluation data available."
    )


# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

if len(combined_df) > 0:

    print("\n" + "=" * 70)
    print("OVERALL CLASSIFICATION REPORT")
    print("=" * 70)


    report = classification_report(
        y_true_all,
        y_pred_all,
        zero_division=0
    )


    print(
        report
    )


    report_path = (
        OUTPUT_FOLDER /
        "35_classification_report.txt"
    )


    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            report
        )


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

if len(combined_df) > 0:

    print("\n" + "=" * 70)
    print("CREATING CONFUSION MATRIX")
    print("=" * 70)


    labels = sorted(
        set(y_true_all)
        |
        set(y_pred_all)
    )


    matrix = confusion_matrix(
        y_true_all,
        y_pred_all,
        labels=labels
    )


    confusion_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )


    print(
        confusion_df.to_string()
    )


    confusion_path = (
        OUTPUT_FOLDER /
        "35_confusion_matrix.csv"
    )


    confusion_df.to_csv(
        confusion_path
    )


# ============================================================
# 13. CHORD-BY-CHORD ACCURACY
# ============================================================

if len(combined_df) > 0:

    chord_rows = []


    for chord in sorted(
        y_true_all.unique()
    ):

        chord_mask = (
            y_true_all == chord
        )


        total = (
            chord_mask.sum()
        )


        correct = (
            (
                chord_mask
                &
                (
                    y_pred_all == chord
                )
            ).sum()
        )


        chord_accuracy = (
            correct / total
            if total > 0
            else 0
        )


        chord_rows.append({

            "Chord":
                chord,

            "Actual_Samples":
                int(total),

            "Correct":
                int(correct),

            "Accuracy":
                chord_accuracy,

            "Accuracy_Percent":
                chord_accuracy * 100
        })


    chord_accuracy_df = pd.DataFrame(
        chord_rows
    )


    print("\n" + "=" * 70)
    print("CHORD-BY-CHORD ACCURACY")
    print("=" * 70)


    print(
        chord_accuracy_df.to_string(
            index=False
        )
    )


    chord_path = (
        OUTPUT_FOLDER /
        "35_chord_accuracy.csv"
    )


    chord_accuracy_df.to_csv(
        chord_path,
        index=False
    )


# ============================================================
# 14. MOST COMMON MISCLASSIFICATIONS
# ============================================================

if len(combined_df) > 0:

    incorrect_df = combined_df[
        combined_df["Correct"] == False
    ].copy()


    if len(incorrect_df) > 0:

        errors = (
            incorrect_df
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


        print("\n" + "=" * 70)
        print("MOST COMMON MISCLASSIFICATIONS")
        print("=" * 70)


        print(
            errors.head(20).to_string(
                index=False
            )
        )


        errors_path = (
            OUTPUT_FOLDER /
            "35_misclassifications.csv"
        )


        errors.to_csv(
            errors_path,
            index=False
        )


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FILE 35 COMPLETE")
print("=" * 70)


print(
    "Results folder:"
)

print(
    OUTPUT_FOLDER.resolve()
)


print("\nSaved files:")

print(
    "35_song_results.csv"
)

print(
    "35_classification_report.txt"
)

print(
    "35_confusion_matrix.csv"
)

print(
    "35_chord_accuracy.csv"
)

print(
    "35_misclassifications.csv"
)

print("\nDONE!")