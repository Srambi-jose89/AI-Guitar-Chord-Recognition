import pandas as pd
import numpy as np
import librosa
from pathlib import Path

# ============================================================
# 1. PATHS
# ============================================================

# CHANGE THESE TWO PATHS
AUDIO_FOLDER = Path(r"C:\PyCharmMiscProject\Chord Annotation Tool\songs")
CSV_PATH = Path(
    r"C:\PyCharmMiscProject\Chord Annotation Tool\combined_chord_annotations_9_songs_corrected_umbrella_ibiza.csv"
)

OUTPUT_PATH = Path("all_9_songs_cqt_chroma_features.csv")


# ============================================================
# 2. SETTINGS
# ============================================================

SAMPLE_RATE = 22050
HOP_LENGTH = 512

N_BINS = 84
BINS_PER_OCTAVE = 12


# ============================================================
# 3. LOAD ANNOTATIONS
# ============================================================

print("=" * 70)
print("LOADING ANNOTATIONS")
print("=" * 70)

annotations_df = pd.read_csv(CSV_PATH)

print("Total annotations:", len(annotations_df))
print("Number of songs:", annotations_df["Song"].nunique())


# ============================================================
# 4. SONG / AUDIO FILE MAPPING
# ============================================================

song_audio = {
    "003_Avril_Lavigne_-_Wish_You_Were_Here_Acoustic":
        "003_Avril_Lavigne_-_Wish_You_Were_Here_Acoustic.mp3",

    "004_Backstreet_Boys_-_Imcomplete":
        "004_Backstreet_Boys_-_Imcomplete.mp3",

    "005_Boyce_Avenue_-_Umbrella_Rihanna_acoustic_cover":
        "005_Boyce_Avenue_-_Umbrella_Rihanna_acoustic_cover.mp3",

    "006_Corey_Gray_-_I_Took_a_Pill_in_Ibiza_Acoustic_Version":
        "006_Corey_Gray_-_I_Took_a_Pill_in_Ibiza_Acoustic_Version.mp3",

    "012_Elvis_Presley_-_I_Cant_Help_Falling_In_Love_With_You":
        "012_Elvis_Presley_-_I_Cant_Help_Falling_In_Love_With_You.mp3",

    "014_Evansence_-_My_inmortal":
        "014_Evansence_-_My_inmortal.mp3",

    "018_Guns_And_Roses_-_Don_t_You_Cry":
        "018_Guns_And_Roses_-_Don_t_You_Cry.mp3",

    "022_Johm_Denver_-_Leaving_On_A_Jet_Plane":
        "022_Johm_Denver_-_Leaving_On_A_Jet_Plane.mp3",

    "023_Keane_-_Somewhere_Only_We_Know":
        "023_Keane_-_Somewhere_Only_We_Know.mp3",
}


# ============================================================
# 5. PROCESS EACH SONG
# ============================================================

all_feature_rows = []

song_summaries = []


for song_name, audio_filename in song_audio.items():

    print("\n")
    print("=" * 70)
    print("PROCESSING:", song_name)
    print("=" * 70)

    audio_path = AUDIO_FOLDER / audio_filename

    # --------------------------------------------------------
    # Check audio file
    # --------------------------------------------------------

    if not audio_path.exists():

        print("ERROR: Audio file not found:")
        print(audio_path)

        continue

    # --------------------------------------------------------
    # Get annotations for this song
    # --------------------------------------------------------

    annotations = annotations_df[
        annotations_df["Song"] == song_name
    ].copy()

    annotations = annotations.sort_values("Start_Time")

    print("Annotations:", len(annotations))

    # --------------------------------------------------------
    # Load audio
    # --------------------------------------------------------

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    duration = len(y) / sr

    print("Audio duration:", round(duration, 2), "seconds")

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

    cqt_magnitude = np.abs(cqt)

    print("CQT shape:", cqt_magnitude.shape)

    # --------------------------------------------------------
    # Chroma
    # --------------------------------------------------------

    chroma = librosa.feature.chroma_cqt(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH,
        n_chroma=12
    )

    print("Chroma shape:", chroma.shape)

    # --------------------------------------------------------
    # Time axis
    # --------------------------------------------------------

    times = librosa.frames_to_time(
        np.arange(chroma.shape[1]),
        sr=sr,
        hop_length=HOP_LENGTH
    )

    # --------------------------------------------------------
    # Align features with annotations
    # --------------------------------------------------------

    song_rows = []

    for frame_index, time in enumerate(times):

        matching = annotations[
            (annotations["Start_Time"] <= time) &
            (time < annotations["End_Time"])
        ]

        # Ignore unannotated audio
        if len(matching) == 0:
            continue

        chord = matching.iloc[0]["Sounding_Chord"]

        row = {
            "song": song_name,
            "time": time,
            "chord": chord
        }

        # CQT features
        for i in range(cqt_magnitude.shape[0]):
            row[f"cqt_{i}"] = cqt_magnitude[i, frame_index]

        # Chroma features
        for i in range(chroma.shape[0]):
            row[f"chroma_{i}"] = chroma[i, frame_index]

        song_rows.append(row)

    # --------------------------------------------------------
    # Add song data
    # --------------------------------------------------------

    all_feature_rows.extend(song_rows)

    song_summaries.append({
        "song": song_name,
        "annotations": len(annotations),
        "audio_duration": duration,
        "labeled_frames": len(song_rows)
    })

    print("Labeled frames:", len(song_rows))


# ============================================================
# 6. COMBINE ALL SONGS
# ============================================================

print("\n")
print("=" * 70)
print("COMBINING ALL SONGS")
print("=" * 70)

feature_df = pd.DataFrame(all_feature_rows)

print("Final shape:", feature_df.shape)


# ============================================================
# 7. QUALITY CHECKS
# ============================================================

print("\n")
print("=" * 70)
print("QUALITY CHECK")
print("=" * 70)

print("Missing values:",
      feature_df.isna().sum().sum())

print("Number of songs:",
      feature_df["song"].nunique())

print("Number of chord classes:",
      feature_df["chord"].nunique())

print("\nChord distribution:")
print(
    feature_df["chord"]
    .value_counts()
)


# ============================================================
# 8. SONG SUMMARY
# ============================================================

summary_df = pd.DataFrame(song_summaries)

print("\n")
print("=" * 70)
print("SONG SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))


# ============================================================
# 9. SAVE FINAL FEATURE DATASET
# ============================================================

feature_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n")
print("=" * 70)
print("DONE")
print("=" * 70)

print("Saved:")
print("Saved full path:")
print(OUTPUT_PATH.resolve())