import pandas as pd
from pathlib import Path


# ============================================================
# 1. LOAD FEATURE DATASET
# ============================================================

csv_path = Path(
    r"C:\PyCharmMiscProject\Chord Annotation Tool\all_9_songs_cqt_chroma_features.csv"
)

df = pd.read_csv(csv_path)

print("=" * 70)
print("LOADED FEATURE DATASET")
print("=" * 70)

print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Songs:", df["song"].nunique())
print("Chord classes:", df["chord"].nunique())


# ============================================================
# 2. DEFINE SONG-LEVEL SPLIT
# ============================================================

train_songs = [
    "004_Backstreet_Boys_-_Imcomplete",

    "005_Boyce_Avenue_-_Umbrella_Rihanna_acoustic_cover",

    "006_Corey_Gray_-_I_Took_a_Pill_in_Ibiza_Acoustic_Version",

    "012_Elvis_Presley_-_I_Cant_Help_Falling_In_Love_With_You",

    "018_Guns_And_Roses_-_Don_t_You_Cry",

    "022_Johm_Denver_-_Leaving_On_A_Jet_Plane",

    "023_Keane_-_Somewhere_Only_We_Know"
]


validation_songs = [
    "003_Avril_Lavigne_-_Wish_You_Were_Here_Acoustic"
]


test_songs = [
    "014_Evansence_-_My_inmortal"
]


# ============================================================
# 3. CREATE SPLITS
# ============================================================

train_df = df[
    df["song"].isin(train_songs)
].copy()

validation_df = df[
    df["song"].isin(validation_songs)
].copy()

test_df = df[
    df["song"].isin(test_songs)
].copy()


# ============================================================
# 4. DISPLAY SPLIT SIZES
# ============================================================

print("\n" + "=" * 70)
print("SPLIT SIZES")
print("=" * 70)

print("Training frames:", len(train_df))
print("Validation frames:", len(validation_df))
print("Test frames:", len(test_df))

print(
    "\nTotal:",
    len(train_df) +
    len(validation_df) +
    len(test_df)
)


# ============================================================
# 5. FEATURE COLUMNS
# ============================================================

feature_columns = [
    column
    for column in df.columns
    if column.startswith("cqt_")
    or column.startswith("chroma_")
]

print("\nNumber of feature columns:", len(feature_columns))

print("\nFirst 10 feature columns:")
print(feature_columns[:10])

print("\nLast 10 feature columns:")
print(feature_columns[-10:])


# ============================================================
# 6. CREATE X AND y
# ============================================================

X_train = train_df[feature_columns]
y_train = train_df["chord"]

X_validation = validation_df[feature_columns]
y_validation = validation_df["chord"]

X_test = test_df[feature_columns]
y_test = test_df["chord"]


# ============================================================
# 7. CHECK FEATURE DATA
# ============================================================

print("\n" + "=" * 70)
print("FEATURE MATRICES")
print("=" * 70)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_validation:", X_validation.shape)
print("y_validation:", y_validation.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ============================================================
# 8. CHECK CHORD CLASSES
# ============================================================

train_chords = set(y_train.unique())
validation_chords = set(y_validation.unique())
test_chords = set(y_test.unique())

print("\n" + "=" * 70)
print("CHORD CLASS CHECK")
print("=" * 70)

print("Training chord classes:",
      len(train_chords))

print("Validation chord classes:",
      len(validation_chords))

print("Test chord classes:",
      len(test_chords))


validation_unseen = validation_chords - train_chords
test_unseen = test_chords - train_chords

print("\nValidation chords unseen during training:")
print(sorted(validation_unseen))

print("\nTest chords unseen during training:")
print(sorted(test_unseen))


# ============================================================
# 9. SAVE SPLIT FILES
# ============================================================

output_folder = Path("ml_splits")

output_folder.mkdir(
    exist_ok=True
)


train_df.to_csv(
    output_folder / "train.csv",
    index=False
)

validation_df.to_csv(
    output_folder / "validation.csv",
    index=False
)

test_df.to_csv(
    output_folder / "test.csv",
    index=False
)


print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print(
    output_folder / "train.csv"
)

print(
    output_folder / "validation.csv"
)

print(
    output_folder / "test.csv"
)


print("\nDONE!")
