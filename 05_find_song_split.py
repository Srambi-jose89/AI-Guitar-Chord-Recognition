import pandas as pd
from itertools import combinations


# ============================================================
# 1. LOAD DATA
# ============================================================

csv_path = r"C:\PyCharmMiscProject\Chord Annotation Tool\all_9_songs_cqt_chroma_features.csv"

df = pd.read_csv(csv_path)


# ============================================================
# 2. SONGS AND CHORDS
# ============================================================

songs = sorted(df["song"].unique())

all_chords = set(df["chord"].unique())

print("=" * 70)
print("DATASET")
print("=" * 70)

print("Songs:", len(songs))
print("Chord classes:", len(all_chords))


# ============================================================
# 3. FIND BEST 7/1/1 SPLITS
# ============================================================

results = []


for test_song in songs:

    remaining_after_test = [
        s for s in songs
        if s != test_song
    ]

    for validation_song in remaining_after_test:

        train_songs = [
            s for s in songs
            if s != test_song and s != validation_song
        ]

        train_chords = set(
            df.loc[
                df["song"].isin(train_songs),
                "chord"
            ]
        )

        validation_chords = set(
            df.loc[
                df["song"] == validation_song,
                "chord"
            ]
        )

        test_chords = set(
            df.loc[
                df["song"] == test_song,
                "chord"
            ]
        )

        validation_unseen = validation_chords - train_chords
        test_unseen = test_chords - train_chords

        # Chords shared with training
        validation_seen = validation_chords & train_chords
        test_seen = test_chords & train_chords

        results.append({
            "test_song": test_song,
            "validation_song": validation_song,
            "train_songs": train_songs,

            "train_chords": len(train_chords),

            "validation_chords": len(validation_chords),
            "validation_seen": len(validation_seen),
            "validation_unseen": len(validation_unseen),

            "test_chords": len(test_chords),
            "test_seen": len(test_seen),
            "test_unseen": len(test_unseen),

            "unseen_total": (
                len(validation_unseen)
                + len(test_unseen)
            )
        })


# ============================================================
# 4. SORT SPLITS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=[
        "unseen_total",
        "test_unseen",
        "validation_unseen"
    ]
)


# ============================================================
# 5. DISPLAY BEST SPLITS
# ============================================================

print("\n" + "=" * 70)
print("BEST SONG-LEVEL SPLITS")
print("=" * 70)

print(
    results_df[
        [
            "test_song",
            "validation_song",
            "train_chords",
            "validation_seen",
            "validation_unseen",
            "test_seen",
            "test_unseen",
            "unseen_total"
        ]
    ].head(15).to_string(index=False)
)


# ============================================================
# 6. BEST SPLIT
# ============================================================

best = results_df.iloc[0]

print("\n" + "=" * 70)
print("RECOMMENDED SPLIT")
print("=" * 70)

print("\nTRAIN SONGS:")

for song in best["train_songs"]:
    print("  ", song)

print("\nVALIDATION SONG:")
print("  ", best["validation_song"])

print("\nTEST SONG:")
print("  ", best["test_song"])

print("\nTraining chord classes:",
      best["train_chords"])

print("Validation chords seen in training:",
      best["validation_seen"])

print("Validation chords NOT seen:",
      best["validation_unseen"])

print("Test chords seen in training:",
      best["test_seen"])

print("Test chords NOT seen:",
      best["test_unseen"])