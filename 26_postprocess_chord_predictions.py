import os
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "predictions/25_test_predictions.csv"

OUTPUT_FOLDER = "predictions"

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "26_chord_segments.csv"
)

# Minimum number of consecutive frames required
# for a chord to be considered a stable segment.
MIN_FRAMES = 3


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print("=" * 70)
print("LOADING CHORD PREDICTIONS")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE
)

print(
    "Prediction rows:",
    len(df)
)

print("\nFirst predictions:")

print(
    df.head(10)
)


# ============================================================
# CREATE FRAME NUMBERS
# ============================================================

# File 25 saved predictions sequentially.
# The first prediction corresponds to the first
# temporal sequence.

df["Frame"] = range(
    len(df)
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Predicted_Chord",
    "Confidence"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

# ============================================================
# GROUP CONSECUTIVE CHORDS
# ============================================================

print("\n" + "=" * 70)
print("GROUPING CONSECUTIVE CHORD PREDICTIONS")
print("=" * 70)

segments = []

start_frame = int(
    df.iloc[0]["Frame"]
)

previous_chord = str(
    df.iloc[0]["Predicted_Chord"]
)

current_confidences = [
    float(df.iloc[0]["Confidence"])
]


for i in range(
    1,
    len(df)
):

    current_frame = int(
        df.iloc[i]["Frame"]
    )

    current_chord = str(
        df.iloc[i]["Predicted_Chord"]
    )

    current_confidence = float(
        df.iloc[i]["Confidence"]
    )


    # --------------------------------------------------------
    # Same chord → continue current segment
    # --------------------------------------------------------

    if current_chord == previous_chord:

        current_confidences.append(
            current_confidence
        )

    # --------------------------------------------------------
    # Chord changed → close previous segment
    # --------------------------------------------------------

    else:

        end_frame = int(
            df.iloc[i - 1]["Frame"]
        )

        segments.append({

            "Start_Frame":
                start_frame,

            "End_Frame":
                end_frame,

            "Chord":
                previous_chord,

            "Frames":
                end_frame - start_frame + 1,

            "Average_Confidence":
                sum(current_confidences)
                /
                len(current_confidences)

        })


        # Start new segment

        start_frame = current_frame

        previous_chord = current_chord

        current_confidences = [
            current_confidence
        ]


# ============================================================
# CLOSE FINAL SEGMENT
# ============================================================

end_frame = int(
    df.iloc[-1]["Frame"]
)

segments.append({

    "Start_Frame":
        start_frame,

    "End_Frame":
        end_frame,

    "Chord":
        previous_chord,

    "Frames":
        end_frame - start_frame + 1,

    "Average_Confidence":
        sum(current_confidences)
        /
        len(current_confidences)

})


segments_df = pd.DataFrame(
    segments
)


# ============================================================
# DISPLAY RAW SEGMENTS
# ============================================================

print(
    "Initial segments:",
    len(segments_df)
)

print("\nFirst segments:")

print(
    segments_df.head(20).to_string(
        index=False
    )
)


# ============================================================
# REMOVE VERY SHORT SEGMENTS
# ============================================================

print("\n" + "=" * 70)
print("FILTERING SHORT PREDICTION SEGMENTS")
print("=" * 70)

filtered_segments = []

i = 0


while i < len(segments_df):

    current = segments_df.iloc[i]

    frames = int(
        current["Frames"]
    )


    # --------------------------------------------------------
    # Stable segment
    # --------------------------------------------------------

    if frames >= MIN_FRAMES:

        filtered_segments.append(
            current.to_dict()
        )

        i += 1

        continue


    # --------------------------------------------------------
    # Very short segment
    # --------------------------------------------------------

    if len(filtered_segments) > 0 and i + 1 < len(segments_df):

        previous = filtered_segments[-1]

        next_segment = segments_df.iloc[
            i + 1
        ]

        # If previous and next chord are identical,
        # merge the short segment into them.

        if (
            previous["Chord"]
            ==
            next_segment["Chord"]
        ):

            previous["End_Frame"] = (
                next_segment["End_Frame"]
            )

            previous["Frames"] = (
                previous["End_Frame"]
                -
                previous["Start_Frame"]
                +
                1
            )

            previous["Average_Confidence"] = (
                previous["Average_Confidence"]
                +
                next_segment["Average_Confidence"]
            ) / 2

            i += 2

            continue


    # --------------------------------------------------------
    # Otherwise keep the short segment
    # --------------------------------------------------------

    filtered_segments.append(
        current.to_dict()
    )

    i += 1


final_df = pd.DataFrame(
    filtered_segments
)


# ============================================================
# SAVE
# ============================================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("FINAL CHORD SEGMENTS")
print("=" * 70)

print(
    "Segments before filtering:",
    len(segments_df)
)

print(
    "Segments after filtering:",
    len(final_df)
)

print()

print(
    final_df.to_string(
        index=False
    )
)


# ============================================================
# CHORD SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CHORD SUMMARY")
print("=" * 70)

chord_summary = (
    final_df
    .groupby("Chord")
    .agg(
        Segments=("Chord", "count"),
        Total_Frames=("Frames", "sum"),
        Average_Confidence=(
            "Average_Confidence",
            "mean"
        )
    )
    .sort_values(
        "Total_Frames",
        ascending=False
    )
)

print(
    chord_summary.to_string()
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FILE 26 COMPLETE")
print("=" * 70)

print(
    "Saved:",
    OUTPUT_FILE
)