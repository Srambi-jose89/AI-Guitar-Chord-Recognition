import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


# ============================================================
# SETTINGS
# ============================================================

DATA_FOLDER = "temporal_chroma_11"
MODEL_PATH = "models/chroma_cnn_lstm.keras"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING TEST DATA")
print("=" * 70)

X_test = np.load(
    f"{DATA_FOLDER}/X_test_seq.npy"
)

y_test = np.load(
    f"{DATA_FOLDER}/y_test_seq.npy"
)

label_classes = np.load(
    "prepared_ml_data/label_classes.npy",
    allow_pickle=True
)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)
print("Training classes:", len(label_classes))


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING MODEL")
print("=" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ============================================================
# PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

probabilities = model.predict(
    X_test,
    batch_size=64,
    verbose=1
)

y_pred = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# BASIC ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("OVERALL ACCURACY")
print("=" * 70)

print(
    f"Accuracy: {accuracy:.4f}"
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# TEST CHORDS
# ============================================================

test_classes = np.unique(y_test)

print("\n" + "=" * 70)
print("ACTUAL CHORDS IN TEST SONG")
print("=" * 70)

for class_id in test_classes:

    print(
        f"{class_id} -> "
        f"{label_classes[class_id]}"
    )


# ============================================================
# PREDICTIONS OUTSIDE TEST VOCABULARY
# ============================================================

test_class_set = set(
    test_classes.tolist()
)

other_mask = np.array([
    prediction not in test_class_set
    for prediction in y_pred
])

other_count = other_mask.sum()

print("\n" + "=" * 70)
print("PREDICTIONS OUTSIDE TEST SONG VOCABULARY")
print("=" * 70)

print(
    "Predictions outside the 5 actual test chords:",
    other_count
)

print(
    "Percentage:",
    f"{other_count / len(y_test) * 100:.2f}%"
)


# ============================================================
# WHAT ARE THOSE OTHER PREDICTIONS?
# ============================================================

other_predictions = y_pred[
    other_mask
]

unique_other, counts_other = np.unique(
    other_predictions,
    return_counts=True
)

other_results = sorted(
    zip(
        counts_other,
        unique_other
    ),
    reverse=True
)

print("\nOther predicted chords:")

for count, class_id in other_results:

    print(
        f"{label_classes[class_id]:6s}: "
        f"{count} frames"
    )


# ============================================================
# CORRECT PER-CHORD METRICS
# ============================================================

print("\n" + "=" * 70)
print("CORRECT PER-CHORD METRICS")
print("=" * 70)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=test_classes,
        average=None,
        zero_division=0
    )
)

for i, class_id in enumerate(
    test_classes
):

    print(
        f"{label_classes[class_id]:6s} | "
        f"Support: {support[i]:4d} | "
        f"Precision: {precision[i]:.4f} | "
        f"Recall: {recall[i]:.4f} | "
        f"F1: {f1[i]:.4f}"
    )


# ============================================================
# MACRO / WEIGHTED F1
# ============================================================

macro_f1 = f1_score_values = np.mean(f1)

weighted_f1 = np.average(
    f1,
    weights=support
)

print("\n" + "=" * 70)
print("F1 SCORES")
print("=" * 70)

print(
    f"Macro F1:    {macro_f1:.4f}"
)

print(
    f"Weighted F1: {weighted_f1:.4f}"
)


# ============================================================
# FULL 30-CLASS CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("FULL 30-CLASS CONFUSION MATRIX")
print("=" * 70)

all_classes = np.arange(
    len(label_classes)
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=all_classes
)

print(
    "Matrix shape:",
    cm.shape
)

print(
    "Matrix total:",
    cm.sum()
)

print(
    "Test samples:",
    len(y_test)
)


# ============================================================
# ACTUAL TEST CHORD → ALL PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("ACTUAL TEST CHORD → ALL MODEL PREDICTIONS")
print("=" * 70)

for row_position, actual_class in enumerate(
    test_classes
):

    row = cm[actual_class]

    ranked_predictions = np.argsort(
        row
    )[::-1]

    print(
        f"\nActual chord: "
        f"{label_classes[actual_class]}"
    )

    shown = 0

    for predicted_class in ranked_predictions:

        count = row[predicted_class]

        if count == 0:
            continue

        print(
            f"   -> "
            f"{label_classes[predicted_class]:6s}: "
            f"{count}"
        )

        shown += 1

        if shown >= 10:
            break


# ============================================================
# SAVE
# ============================================================

np.save(
    "models/chroma_cnn_lstm_correct_predictions.npy",
    y_pred
)

np.save(
    "models/chroma_cnn_lstm_full_confusion_matrix.npy",
    cm
)


print("\n" + "=" * 70)
print("CORRECTED EVALUATION COMPLETE")
print("=" * 70)