import pandas as pd
import numpy as np
import librosa

# ============================================================
# 1. FILE PATHS
# ============================================================

audio_path = r"C:\PyCharmMiscProject\Chord Annotation Tool\songs\004_Backstreet_Boys_-_Imcomplete.mp3"

csv_path = r"C:\PyCharmMiscProject\Chord Annotation Tool\combined_chord_annotations_9_songs_corrected_umbrella_ibiza.csv"


# ============================================================
# 2. SETTINGS
# ============================================================

SAMPLE_RATE = 22050
HOP_LENGTH = 512

N_BINS = 84
BINS_PER_OCTAVE = 12


# ============================================================
# 3. LOAD AUDIO
# ============================================================

print("=" * 60)
print("LOADING AUDIO")
print("=" * 60)

y, sr = librosa.load(
    audio_path,
    sr=SAMPLE_RATE,
    mono=True
)

print("Sample rate:", sr)
print("Audio samples:", len(y))
print("Audio duration:", round(len(y) / sr, 2), "seconds")


# ============================================================
# 4. EXTRACT CQT
# ============================================================

print("\n" + "=" * 60)
print("EXTRACTING CQT")
print("=" * 60)

cqt = librosa.cqt(
    y,
    sr=sr,
    hop_length=HOP_LENGTH,
    n_bins=N_BINS,
    bins_per_octave=BINS_PER_OCTAVE
)

cqt_magnitude = np.abs(cqt)

print("CQT shape:", cqt_magnitude.shape)


# ============================================================
# 5. EXTRACT CHROMA FROM CQT
# ============================================================

print("\n" + "=" * 60)
print("EXTRACTING CHROMA")
print("=" * 60)

chroma = librosa.feature.chroma_cqt(
    y=y,
    sr=sr,
    hop_length=HOP_LENGTH,
    n_chroma=12
)

print("Chroma shape:", chroma.shape)


# ============================================================
# 6. CREATE TIME AXIS
# ============================================================

times = librosa.frames_to_time(
    np.arange(chroma.shape[1]),
    sr=sr,
    hop_length=HOP_LENGTH
)

print("Number of frames:", len(times))
print("First frame:", times[0])
print("Last frame:", times[-1])


# ============================================================
# 7. LOAD ANNOTATIONS
# ============================================================

print("\n" + "=" * 60)
print("LOADING ANNOTATIONS")
print("=" * 60)

df = pd.read_csv(csv_path)

song_name = "004_Backstreet_Boys_-_Imcomplete"

annotations = df[df["Song"] == song_name].copy()

annotations = annotations.sort_values("Start_Time")

print("Number of annotations:", len(annotations))

print("\nFirst 10 annotations:")
print(
    annotations[
        [
            "Start_Time",
            "End_Time",
            "Chord_Shape",
            "Sounding_Chord",
            "Capo"
        ]
    ].head(10)
)


# ============================================================
# 8. ALIGN AUDIO FRAMES WITH CHORD LABELS
# ============================================================

print("\n" + "=" * 60)
print("ALIGNING FRAMES WITH CHORDS")
print("=" * 60)

feature_rows = []

for frame_index, time in enumerate(times):

    matching = annotations[
        (annotations["Start_Time"] <= time) &
        (time < annotations["End_Time"])
    ]

    # Skip frames outside annotated regions
    if len(matching) == 0:
        continue

    chord = matching.iloc[0]["Sounding_Chord"]

    row = {
        "song": song_name,
        "time": time,
        "chord": chord
    }

    # --------------------------------------------------------
    # Add 84 CQT features
    # --------------------------------------------------------

    for i in range(cqt_magnitude.shape[0]):
        row[f"cqt_{i}"] = cqt_magnitude[i, frame_index]

    # --------------------------------------------------------
    # Add 12 Chroma features
    # --------------------------------------------------------

    for i in range(chroma.shape[0]):
        row[f"chroma_{i}"] = chroma[i, frame_index]

    feature_rows.append(row)


# ============================================================
# 9. CREATE FEATURE DATAFRAME
# ============================================================

feature_df = pd.DataFrame(feature_rows)

print("\n" + "=" * 60)
print("FEATURE DATASET")
print("=" * 60)

print("Shape:", feature_df.shape)

print("\nFirst 5 rows:")
print(feature_df.head())

print("\nColumn count:", len(feature_df.columns))

print("\nChord distribution:")
print(feature_df["chord"].value_counts())

# ============================================================
# 10. CHECK FOR MISSING VALUES
# ============================================================

print("\n" + "=" * 60)
print("QUALITY CHECK")
print("=" * 60)

print("Missing values:")
print(feature_df.isna().sum())

print("\nNumber of unique chords:",
      feature_df["chord"].nunique())

print("\nUnique chords:")
print(sorted(feature_df["chord"].unique()))


# ============================================================
# 11. SAVE PILOT DATASET
# ============================================================

output_path = "incomplete_cqt_chroma_features.csv"

feature_df.to_csv(
    output_path,
    index=False
)

print("\nSaved feature dataset:")
print(output_path)

