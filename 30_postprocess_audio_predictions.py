import os
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = (
    "predictions/28_audio_chord_predictions.csv"
)

OUTPUT_FOLDER = "predictions"

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "30_final_chord_timeline.csv"
)

# Minimum duration for a stable chord segment.
# Very short segments are treated as possible noise.
MIN_DURATION = 0.30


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
print("LOADING AUDIO CHORD PREDICTIONS")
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
    df.head(10).to_string(
        index=False
    )
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Start_Time",
    "Predicted_Chord",
    "Confidence"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


# ============================================================
# SORT BY TIME
# ============================================================

df = df.sort_values(
    "Start_Time"
).reset_index(
    drop=True
)


# ============================================================
# GROUP CONSECUTIVE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GROUPING CONSECUTIVE CHORD PREDICTIONS")
print("=" * 70)

segments = []

start_time = float(
    df.loc[0, "Start_Time"]
)

previous_chord = str(
    df.loc[0, "Predicted_Chord"]
)

confidences = [
    float(df.loc[0, "Confidence"])
]


for i in range(
    1,
    len(df)
):

    current_time = float(
        df.loc[i, "Start_Time"]
    )

    current_chord = str(
        df.loc[i, "Predicted_Chord"]
    )

    current_confidence = float(
        df.loc[i, "Confidence"]
    )


    # --------------------------------------------------------
    # Same chord
    # --------------------------------------------------------

    if current_chord == previous_chord:

        confidences.append(
            current_confidence
        )

    else:

        # End time is the current prediction time.
        end_time = current_time

        segments.append({

            "Start_Time":
                start_time,

            "End_Time":
                end_time,

            "Chord":
                previous_chord,

            "Duration":
                end_time - start_time,

            "Frames":
                len(confidences),

            "Average_Confidence":
                sum(confidences)
                /
                len(confidences)

        })


        # Start new segment

        start_time = current_time

        previous_chord = current_chord

        confidences = [
            current_confidence
        ]


# ============================================================
# CLOSE FINAL SEGMENT
# ============================================================

last_time = float(
    df.loc[
        len(df) - 1,
        "Start_Time"
    ]
)

# Approximate final prediction interval using
# the median prediction interval.

if len(df) > 1:

    frame_interval = (
        df["Start_Time"]
        .diff()
        .median()
    )

else:

    frame_interval = 0.0


end_time = (
    last_time
    +
    frame_interval
)

segments.append({

    "Start_Time":
        start_time,

    "End_Time":
        end_time,

    "Chord":
        previous_chord,

    "Duration":
        end_time - start_time,

    "Frames":
        len(confidences),

    "Average_Confidence":
        sum(confidences)
        /
        len(confidences)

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

print("\nFirst 20 segments:")

print(
    segments_df.head(20).to_string(
        index=False
    )
)


# ============================================================
# MERGE VERY SHORT SEGMENTS
# ============================================================

print("\n" + "=" * 70)
print("SMOOTHING SHORT CHORD SEGMENTS")
print("=" * 70)

smoothed = []

i = 0

while i < len(segments_df):

    current = segments_df.iloc[i]

    duration = float(
        current["Duration"]
    )


    # --------------------------------------------------------
    # Stable segment
    # --------------------------------------------------------

    if duration >= MIN_DURATION:

        smoothed.append(
            current.to_dict()
        )

        i += 1

        continue


    # --------------------------------------------------------
    # Short segment between two identical chords
    # --------------------------------------------------------

    if (
        i > 0
        and
        i + 1 < len(segments_df)
    ):

        previous = smoothed[-1]

        next_segment = segments_df.iloc[
            i + 1
        ]

        if (
            previous["Chord"]
            ==
            next_segment["Chord"]
        ):

            previous["End_Time"] = (
                next_segment["End_Time"]
            )

            previous["Duration"] = (
                previous["End_Time"]
                -
                previous["Start_Time"]
            )

            previous["Frames"] += (
                int(next_segment["Frames"])
            )

            previous["Average_Confidence"] = (
                previous["Average_Confidence"]
                +
                next_segment[
                    "Average_Confidence"
                ]
            ) / 2

            i += 2

            continue


    # --------------------------------------------------------
    # Keep short segment for now
    # --------------------------------------------------------

    smoothed.append(
        current.to_dict()
    )

    i += 1


final_df = pd.DataFrame(
    smoothed
)


# ============================================================
# ROUND VALUES
# ============================================================

final_df["Start_Time"] = (
    final_df["Start_Time"]
    .round(3)
)

final_df["End_Time"] = (
    final_df["End_Time"]
    .round(3)
)

final_df["Duration"] = (
    final_df["Duration"]
    .round(3)
)

final_df["Average_Confidence"] = (
    final_df["Average_Confidence"]
    .round(4)
)


# ============================================================
# SAVE FINAL TIMELINE
# ============================================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY FINAL TIMELINE
# ============================================================

print("\n" + "=" * 70)
print("FINAL CHORD TIMELINE")
print("=" * 70)

print(
    "Segments before smoothing:",
    len(segments_df)
)

print(
    "Segments after smoothing:",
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
print("CHORD TIMELINE SUMMARY")
print("=" * 70)

summary = (
    final_df
    .groupby("Chord")
    .agg(
        Segments=("Chord", "count"),
        Total_Duration=("Duration", "sum"),
        Average_Confidence=(
            "Average_Confidence",
            "mean"
        )
    )
    .sort_values(
        "Total_Duration",
        ascending=False
    )
)

print(
    summary.to_string()
)


# ============================================================
# FINAL STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("FINAL STATISTICS")
print("=" * 70)

print(
    "Total prediction frames:",
    len(df)
)

print(
    "Initial chord segments:",
    len(segments_df)
)

print(
    "Final chord segments:",
    len(final_df)
)

print(
    "Audio start:",
    final_df["Start_Time"].min(),
    "seconds"
)

print(
    "Audio end:",
    final_df["End_Time"].max(),
    "seconds"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FILE 30 COMPLETE")
print("=" * 70)

print(
    "Saved:",
    OUTPUT_FILE
)