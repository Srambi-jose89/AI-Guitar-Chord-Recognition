import pandas as pd
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

FEATURE_FILE = "all_9_songs_cqt_chroma_features.csv"


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING FEATURE DATASET")
print("=" * 70)

df = pd.read_csv(FEATURE_FILE)

print("Shape:", df.shape)
print("Songs:", df["song"].nunique())
print("Chord classes:", df["chord"].nunique())


# ============================================================
# 2. IDENTIFY FEATURES
# ============================================================

cqt_columns = [
    col for col in df.columns
    if col.startswith("cqt_")
]

chroma_columns = [
    col for col in df.columns
    if col.startswith("chroma_")
]

print("\n" + "=" * 70)
print("FEATURE STRUCTURE")
print("=" * 70)

print("CQT features:", len(cqt_columns))
print("Chroma features:", len(chroma_columns))
print("Total acoustic features:",
      len(cqt_columns) + len(chroma_columns))

print("\nCQT range:")
print(cqt_columns[0], "->", cqt_columns[-1])

print("\nChroma range:")
print(chroma_columns[0], "->", chroma_columns[-1])


# ============================================================
# 3. BASIC STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("CQT STATISTICS")
print("=" * 70)

cqt_data = df[cqt_columns]

print(
    cqt_data.describe().loc[
        ["mean", "std", "min", "max"]
    ]
)


print("\n" + "=" * 70)
print("CHROMA STATISTICS")
print("=" * 70)

chroma_data = df[chroma_columns]

print(
    chroma_data.describe().loc[
        ["mean", "std", "min", "max"]
    ]
)


# ============================================================
# 4. CHECK NORMALIZATION
# ============================================================

print("\n" + "=" * 70)
print("NORMALIZATION CHECK")
print("=" * 70)

print(
    "CQT overall mean:",
    cqt_data.values.mean()
)

print(
    "CQT overall std:",
    cqt_data.values.std()
)

print(
    "Chroma overall mean:",
    chroma_data.values.mean()
)

print(
    "Chroma overall std:",
    chroma_data.values.std()
)


# ============================================================
# 5. CHROMA RANGE
# ============================================================

print("\n" + "=" * 70)
print("CHROMA RANGE CHECK")
print("=" * 70)

for column in chroma_columns:

    print(
        f"{column:12s}",
        f"min={df[column].min():.4f}",
        f"max={df[column].max():.4f}",
        f"mean={df[column].mean():.4f}",
        f"std={df[column].std():.4f}"
    )


# ============================================================
# 6. CQT VARIANCE
# ============================================================

print("\n" + "=" * 70)
print("CQT VARIANCE CHECK")
print("=" * 70)

cqt_variance = (
    cqt_data.var()
    .sort_values()
)

print(
    "Lowest variance CQT features:"
)

print(
    cqt_variance.head(10)
)

print(
    "\nHighest variance CQT features:"
)

print(
    cqt_variance.tail(10)
)


# ============================================================
# 7. CHROMA VARIANCE
# ============================================================

print("\n" + "=" * 70)
print("CHROMA VARIANCE")
print("=" * 70)

chroma_variance = (
    chroma_data.var()
    .sort_values()
)

print(chroma_variance)


# ============================================================
# 8. CORRELATION BETWEEN CHROMA FEATURES
# ============================================================

print("\n" + "=" * 70)
print("CHROMA CORRELATION")
print("=" * 70)

chroma_corr = chroma_data.corr()

print(
    chroma_corr.round(2)
)


# ============================================================
# 9. CHORD-WISE CHROMA MEANS
# ============================================================

print("\n" + "=" * 70)
print("CHORD-WISE CHROMA MEANS")
print("=" * 70)

chord_chroma_means = (
    df.groupby("chord")[chroma_columns]
    .mean()
)

print(
    chord_chroma_means.round(3)
)


# ============================================================
# 10. TEST SONG FEATURE SUMMARY
# ============================================================

TEST_SONG = (
    "014_Evansence_-_My_inmortal"
)

print("\n" + "=" * 70)
print("TEST SONG FEATURE SUMMARY")
print("=" * 70)

test_df = df[
    df["song"] == TEST_SONG
]

print(
    "Test song:",
    TEST_SONG
)

print(
    "Rows:",
    len(test_df)
)

print(
    "Chords:",
    sorted(
        test_df["chord"].unique()
    )
)

print("\nTest song chroma means:")

print(
    test_df[chroma_columns]
    .mean()
    .round(3)
)


# ============================================================
# 11. TRAIN VS TEST FEATURE DISTRIBUTION
# ============================================================

TRAIN_SONGS = [
    "004_Backstreet_Boys_-_Imcomplete",
    "005_Boyce_Avenue_-_Umbrella_Rihanna_acoustic_cover",
    "006_Corey_Gray_-_I_Took_a_Pill_in_Ibiza_Acoustic_Version",
    "012_Elvis_Presley_-_I_Cant_Help_Falling_In_Love_With_You",
    "018_Guns_And_Roses_-_Don_t_You_Cry",
    "022_Johm_Denver_-_Leaving_On_A_Jet_Plane",
    "023_Keane_-_Somewhere_Only_We_Know"
]

train_df = df[
    df["song"].isin(TRAIN_SONGS)
]

print("\n" + "=" * 70)
print("TRAIN VS TEST FEATURE SHIFT")
print("=" * 70)

comparison = []

for column in (
    cqt_columns +
    chroma_columns
):

    train_mean = train_df[column].mean()
    test_mean = test_df[column].mean()

    train_std = train_df[column].std()

    if train_std != 0:

        standardized_difference = (
            test_mean - train_mean
        ) / train_std

    else:

        standardized_difference = np.nan

    comparison.append(
        (
            column,
            train_mean,
            test_mean,
            standardized_difference
        )
    )


comparison_df = pd.DataFrame(
    comparison,
    columns=[
        "feature",
        "train_mean",
        "test_mean",
        "standardized_difference"
    ]
)

comparison_df[
    "absolute_difference"
] = comparison_df[
    "standardized_difference"
].abs()

comparison_df = comparison_df.sort_values(
    "absolute_difference",
    ascending=False
)

print(
    comparison_df.head(20).round(4)
)


# ============================================================
# 12. SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FEATURE AUDIT COMPLETE")
print("=" * 70)

print(
    "CQT features:",
    len(cqt_columns)
)

print(
    "Chroma features:",
    len(chroma_columns)
)

print(
    "Total features:",
    len(cqt_columns) +
    len(chroma_columns)
)

print("\nDONE!")