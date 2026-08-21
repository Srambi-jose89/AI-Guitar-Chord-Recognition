import pandas as pd
import numpy as np
import os


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = (
    "predictions/30_final_chord_timeline.csv"
)

OUTPUT_FILE = (
    "predictions/31_refined_chord_timeline.csv"
)

# Minimum segment duration to keep automatically
MIN_DURATION = 0.50

# Confidence below this is considered weak
LOW_CONFIDENCE = 0.40


# ============================================================
# LOAD TIMELINE
# ============================================================

print("=" * 70)
print("REFINING CHORD TIMELINE")
print("=" * 70)

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE
)

print(
    "Input segments:",
    len(df)
)


# ============================================================
# CHECK COLUMNS
# ============================================================

required_columns = [
    "Start_Time",
    "End_Time",
    "Chord",
    "Duration",
    "Frames",
    "Average_Confidence"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    "Start_Time"
).reset_index(
    drop=True
)


# ============================================================
# REMOVE INVALID SEGMENTS
# ============================================================

df = df[
    df["Duration"] > 0
].copy()

df = df.reset_index(
    drop=True
)


print(
    "Valid segments:",
    len(df)
)


# ============================================================
# ITERATIVE REFINEMENT
# ============================================================

segments = [
    row.to_dict()
    for _, row in df.iterrows()
]


changed = True

while changed:

    changed = False

    new_segments = []

    i = 0

    while i < len(segments):

        current = segments[i]

        duration = float(
            current["Duration"]
        )

        confidence = float(
            current["Average_Confidence"]
        )


        # ----------------------------------------------------
        # SHORT + LOW CONFIDENCE SEGMENT
        # ----------------------------------------------------

        if (
            duration < MIN_DURATION
            and
            confidence < LOW_CONFIDENCE
        ):

            # ----------------------------------------------
            # Between two segments
            # ----------------------------------------------

            if (
                len(new_segments) > 0
                and
                i + 1 < len(segments)
            ):

                previous = new_segments[-1]

                next_segment = segments[
                    i + 1
                ]


                # If both neighbors have the
                # same chord, merge all three.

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

                    previous["Frames"] = (
                        int(previous["Frames"])
                        +
                        int(current["Frames"])
                        +
                        int(next_segment["Frames"])
                    )

                    previous["Average_Confidence"] = (
                        previous[
                            "Average_Confidence"
                        ]
                        +
                        current[
                            "Average_Confidence"
                        ]
                        +
                        next_segment[
                            "Average_Confidence"
                        ]
                    ) / 3

                    i += 2

                    changed = True

                    continue


                # ------------------------------------------
                # Otherwise attach short segment to the
                # stronger neighboring chord.
                # ------------------------------------------

                previous_confidence = float(
                    previous[
                        "Average_Confidence"
                    ]
                )

                next_confidence = float(
                    next_segment[
                        "Average_Confidence"
                    ]
                )

                if (
                    previous_confidence
                    >=
                    next_confidence
                ):

                    previous["End_Time"] = (
                        current["End_Time"]
                    )

                    previous["Duration"] = (
                        previous["End_Time"]
                        -
                        previous["Start_Time"]
                    )

                    previous["Frames"] = (
                        int(previous["Frames"])
                        +
                        int(current["Frames"])
                    )

                    changed = True

                    i += 1

                    continue


                else:

                    next_segment["Start_Time"] = (
                        current["Start_Time"]
                    )

                    next_segment["Duration"] = (
                        next_segment["End_Time"]
                        -
                        next_segment["Start_Time"]
                    )

                    next_segment["Frames"] = (
                        int(next_segment["Frames"])
                        +
                        int(current["Frames"])
                    )

                    changed = True

                    i += 2

                    continue


        # ----------------------------------------------------
        # NORMAL SEGMENT
        # ----------------------------------------------------

        new_segments.append(
            current
        )

        i += 1


    segments = new_segments


# ============================================================
# CREATE DATAFRAME
# ============================================================

refined_df = pd.DataFrame(
    segments
)


# ============================================================
# MERGE ADJACENT IDENTICAL CHORDS
# ============================================================

print("\n" + "=" * 70)
print("MERGING ADJACENT IDENTICAL CHORDS")
print("=" * 70)

merged = []

for _, row in refined_df.iterrows():

    row = row.to_dict()

    if len(merged) == 0:

        merged.append(row)

        continue

    previous = merged[-1]

    if previous["Chord"] == row["Chord"]:

        previous["End_Time"] = (
            row["End_Time"]
        )

        previous["Duration"] = (
            previous["End_Time"]
            -
            previous["Start_Time"]
        )

        previous["Frames"] = (
            int(previous["Frames"])
            +
            int(row["Frames"])
        )

        previous["Average_Confidence"] = (
            previous[
                "Average_Confidence"
            ]
            +
            row[
                "Average_Confidence"
            ]
        ) / 2

    else:

        merged.append(row)


refined_df = pd.DataFrame(
    merged
)


# ============================================================
# ROUND VALUES
# ============================================================

refined_df["Start_Time"] = (
    refined_df["Start_Time"]
    .round(3)
)

refined_df["End_Time"] = (
    refined_df["End_Time"]
    .round(3)
)

refined_df["Duration"] = (
    refined_df["Duration"]
    .round(3)
)

refined_df["Average_Confidence"] = (
    refined_df["Average_Confidence"]
    .round(4)
)


# ============================================================
# SAVE
# ============================================================

refined_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 70)
print("REFINED CHORD TIMELINE")
print("=" * 70)

print(
    "Original segments:",
    len(df)
)

print(
    "Refined segments:",
    len(refined_df)
)

print(
    "\nFirst 30 refined segments:"
)

print(
    refined_df.head(30).to_string(
        index=False
    )
)


# ============================================================
# CHORD SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("REFINED CHORD SUMMARY")
print("=" * 70)

summary = (
    refined_df
    .groupby("Chord")
    .agg(
        Segments=("Chord", "count"),
        Total_Duration=(
            "Duration",
            "sum"
        ),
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
print("FINAL REFINEMENT STATISTICS")
print("=" * 70)

print(
    "Original segments:",
    len(df)
)

print(
    "Refined segments:",
    len(refined_df)
)

print(
    "Segments removed/merged:",
    len(df) - len(refined_df)
)

print(
    "Total duration:",
    round(
        refined_df["Duration"].sum(),
        2
    ),
    "seconds"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FILE 31 COMPLETE")
print("=" * 70)

print(
    "Saved:",
    OUTPUT_FILE
)