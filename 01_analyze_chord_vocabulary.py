import pandas as pd

# Load the corrected 9-song dataset
df = pd.read_csv(
    r"C:\PyCharmMiscProject\Chord Annotation Tool\combined_chord_annotations_9_songs_corrected_umbrella.csv"
)


# Basic information
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print("Number of songs:", df["Song"].nunique())
print("Number of annotations:", len(df))

# Unique sounding chords
chords = sorted(df["Sounding_Chord"].dropna().unique())

print("\nNumber of unique sounding chords:", len(chords))

print("\nChord vocabulary:")
for i, chord in enumerate(chords):
    print(f"{i:2d}: {chord}")

# Count each chord
chord_counts = (
    df["Sounding_Chord"]
    .value_counts()
    .sort_values(ascending=False)
)

print("\n" + "=" * 60)
print("CHORD FREQUENCY")
print("=" * 60)

print(chord_counts)

# Chords occurring only once or twice
rare_chords = chord_counts[chord_counts <= 2]

print("\n" + "=" * 60)
print("RARE CHORDS")
print("=" * 60)

print(rare_chords)

# Chords per song
print("\n" + "=" * 60)
print("CHORDS PER SONG")
print("=" * 60)

for song, group in df.groupby("Song"):
    unique = sorted(group["Sounding_Chord"].unique())

    print(f"\n{song}")
    print("Number of annotations:", len(group))
    print("Unique chords:", len(unique))
    print("Chords:", ", ".join(unique))