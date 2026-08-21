import os
import numpy as np
import pandas as pd




# ============================================================
# SETTINGS
# ============================================================


PREPARED_FOLDER = "prepared_ml_data"
SEQUENCE_FOLDER = "temporal_chroma_delta_11"


LABEL_CLASSES_PATH = os.path.join(
    PREPARED_FOLDER,
    "label_classes.npy"
)




# ============================================================
# HELPER FUNCTION
# ============================================================


def load_labels(path):
    labels = np.load(path, allow_pickle=True)
    return labels




def print_label_distribution(name, labels, label_classes):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)


    unique, counts = np.unique(
        labels,
        return_counts=True
    )


    print("Number of samples:", len(labels))
    print("Number of unique labels:", len(unique))


    print("\nLabel distribution:")


    for label_id, count in zip(unique, counts):


        if 0 <= label_id < len(label_classes):
            chord = label_classes[label_id]
        else:
            chord = "UNKNOWN"


        print(
            f"{label_id:>3}: "
            f"{str(chord):<12} "
            f"{count:>6}"
        )




# ============================================================
# LOAD LABEL CLASSES
# ============================================================


print("=" * 70)
print("LABEL CONSISTENCY AUDIT")
print("=" * 70)


if not os.path.exists(LABEL_CLASSES_PATH):


    print(
        f"\nERROR: File not found:\n"
        f"{LABEL_CLASSES_PATH}"
    )


    raise SystemExit

label_classes = load_labels(
    LABEL_CLASSES_PATH
)


print("\nLabel classes loaded:")
print("Number of classes:", len(label_classes))

for i, chord in enumerate(label_classes):

    print(
        f"{i:>3}: {chord}"
    )


# ============================================================
# LOAD TRAIN / VALIDATION / TEST LABELS
# ============================================================

paths = {

    "TRAIN": os.path.join(
        SEQUENCE_FOLDER,
        "y_train_seq.npy"
    ),

    "VALIDATION": os.path.join(
        SEQUENCE_FOLDER,
        "y_validation_seq.npy"
    ),

    "TEST": os.path.join(
        SEQUENCE_FOLDER,
        "y_test_seq.npy"
    )
}


loaded_labels = {}


for name, path in paths.items():

    if not os.path.exists(path):

        print(
            f"\nWARNING: Missing file:\n{path}"
        )

        continue

    loaded_labels[name] = load_labels(path)


# ============================================================
# BASIC SHAPES
# ============================================================

print("\n" + "=" * 70)
print("DATASET SHAPES")
print("=" * 70)

for name, labels in loaded_labels.items():

    print(
        f"{name:<12}: "
        f"{labels.shape}"
    )


# ============================================================
# DISTRIBUTIONS
# ============================================================

for name, labels in loaded_labels.items():

    print_label_distribution(
        name,
        labels,
        label_classes
    )


# ============================================================
# CLASSES PRESENT IN EACH SPLIT
# ============================================================

print("\n" + "=" * 70)
print("CLASSES PRESENT IN EACH SPLIT")
print("=" * 70)

split_class_sets = {}

for name, labels in loaded_labels.items():

    unique_labels = set(
        np.unique(labels).tolist()
    )

    split_class_sets[name] = unique_labels

    print(
        f"\n{name}:"
    )

    for label_id in sorted(unique_labels):

        if 0 <= label_id < len(label_classes):

            print(
                f"  {label_id:>3}: "
                f"{label_classes[label_id]}"
            )

        else:

            print(
                f"  {label_id:>3}: UNKNOWN"
            )


# ============================================================
# MISSING CLASSES
# ============================================================

print("\n" + "=" * 70)
print("MISSING CLASSES")
print("=" * 70)

all_class_ids = set(
    range(len(label_classes))
)

for name, class_set in split_class_sets.items():

    missing = (
        all_class_ids - class_set
    )

    print(
        f"\n{name}: "
        f"{len(missing)} classes missing"
    )

    for label_id in sorted(missing):

        print(
            f"  {label_id:>3}: "
            f"{label_classes[label_id]}"
        )


# ============================================================
# CLASSES COMMON TO ALL SPLITS
# ============================================================

print("\n" + "=" * 70)
print("CLASSES COMMON TO ALL SPLITS")
print("=" * 70)

if len(split_class_sets) == 3:

    common_classes = (
        split_class_sets["TRAIN"]
        & split_class_sets["VALIDATION"]
        & split_class_sets["TEST"]
    )

    print(
        "Number of classes present in "
        "train + validation + test:",
        len(common_classes)
    )

    for label_id in sorted(common_classes):

        print(
            f"{label_id:>3}: "
            f"{label_classes[label_id]}"
        )


# ============================================================
# TRAIN-ONLY CLASSES
# ============================================================

if len(split_class_sets) == 3:

    train_only = (
        split_class_sets["TRAIN"]
        - split_class_sets["VALIDATION"]
        - split_class_sets["TEST"]
    )

    print("\n" + "=" * 70)
    print("TRAIN-ONLY CLASSES")
    print("=" * 70)

    print(
        "Number:",
        len(train_only)
    )

    for label_id in sorted(train_only):

        print(
            f"{label_id:>3}: "
            f"{label_classes[label_id]}"
        )


# ============================================================
# VALIDATION-ONLY CLASSES
# ============================================================

if len(split_class_sets) == 3:

    validation_only = (
        split_class_sets["VALIDATION"]
        - split_class_sets["TRAIN"]
        - split_class_sets["TEST"]
    )

    print("\n" + "=" * 70)
    print("VALIDATION-ONLY CLASSES")
    print("=" * 70)

    print(
        "Number:",
        len(validation_only)
    )

    for label_id in sorted(validation_only):

        print(
            f"{label_id:>3}: "
            f"{label_classes[label_id]}"
        )


# ============================================================
# TEST-ONLY CLASSES
# ============================================================

if len(split_class_sets) == 3:

    test_only = (
        split_class_sets["TEST"]
        - split_class_sets["TRAIN"]
        - split_class_sets["VALIDATION"]
    )

    print("\n" + "=" * 70)
    print("TEST-ONLY CLASSES")
    print("=" * 70)

    print(
        "Number:",
        len(test_only)
    )

    for label_id in sorted(test_only):

        print(
            f"{label_id:>3}: "
            f"{label_classes[label_id]}"
        )


# ============================================================
# LABEL RANGE CHECK
# ============================================================

print("\n" + "=" * 70)
print("LABEL RANGE CHECK")
print("=" * 70)

for name, labels in loaded_labels.items():

    minimum = labels.min()
    maximum = labels.max()

    valid = (
        minimum >= 0
        and maximum < len(label_classes)
    )

    print(
        f"{name:<12}: "
        f"min={minimum}, "
        f"max={maximum}, "
        f"valid={valid}"
    )


# ============================================================
# CHECK FOR EMPTY CLASSES
# ============================================================

print("\n" + "=" * 70)
print("CLASS SAMPLE COUNTS ACROSS ALL SPLITS")
print("=" * 70)

total_counts = np.zeros(
    len(label_classes),
    dtype=int
)

for labels in loaded_labels.values():

    unique, counts = np.unique(
        labels,
        return_counts=True
    )

    for label_id, count in zip(
        unique,
        counts
    ):

        if 0 <= label_id < len(label_classes):

            total_counts[label_id] += count


for label_id, count in enumerate(total_counts):

    print(
        f"{label_id:>3}: "
        f"{str(label_classes[label_id]):<12} "
        f"{count:>6}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL AUDIT SUMMARY")
print("=" * 70)

print(
    "Label classes:",
    len(label_classes)
)

for name, labels in loaded_labels.items():

    print(
        f"{name:<12} samples: {len(labels):>6} | "
        f"unique classes: {len(np.unique(labels)):>3}"
    )

