import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ============================================================
# SETTINGS
# ============================================================

DATA_FOLDER = "temporal_chroma_11"
MODEL_PATH = "models/chroma_cnn_lstm.keras"


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("LOADING CHROMA TEST DATA")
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


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING CHROMA CNN + LSTM")
print("=" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Loaded:", MODEL_PATH)


# ============================================================
# PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

probabilities = model.predict(
    X_test,
    batch_size=64,
    verbose=1
)

predictions = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# TEST CLASSES
# ============================================================

test_classes = np.unique(y_test)

test_class_names = [
    str(label_classes[index])
    for index in test_classes
]


print("\nTest chord classes:")

for index, name in zip(
    test_classes,
    test_class_names
):
    print(
        f"{index} -> {name}"
    )


# ============================================================
# OVERALL PERFORMANCE
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=test_classes,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=test_classes,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 70)
print("OVERALL TEST PERFORMANCE")
print("=" * 70)

print(
    f"Accuracy:    {accuracy:.4f}"
)

print(
    f"Accuracy %:  {accuracy * 100:.2f}%"
)

print(
    f"Macro F1:    {macro_f1:.4f}"
)

print(
    f"Weighted F1: {weighted_f1:.4f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_test,
        predictions,
        labels=test_classes,
        target_names=test_class_names,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=test_classes
)

print("\nLabels:")

for position, chord in enumerate(
    test_class_names
):

    print(
        f"{position} -> {chord}"
    )

print("\nMatrix:")
print(cm)

print(
    "\nConfusion matrix total:",
    cm.sum()
)

print(
    "Test samples:",
    len(y_test)
)


# ============================================================
# VERIFY MATRIX
# ============================================================

if cm.sum() != len(y_test):

    print(
        "\nWARNING:"
        " confusion matrix total does not "
        "match test samples."
    )

else:

    print(
        "\nCONFUSION MATRIX CHECK: PASSED"
    )


# ============================================================
# PER-CHORD SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PER-CHORD SUMMARY")
print("=" * 70)

for position, chord in enumerate(
    test_class_names
):

    support = cm[position].sum()

    correct = cm[position, position]

    recall = (
        correct / support
        if support > 0
        else 0
    )

    predicted_total = cm[:, position].sum()

    precision = (
        correct / predicted_total
        if predicted_total > 0
        else 0
    )

    if precision + recall > 0:

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    else:

        f1 = 0

    print(
        f"{chord:6s} | "
        f"Support: {support:4d} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )


# ============================================================
# MOST COMMON CONFUSIONS
# ============================================================

print("\n" + "=" * 70)
print("MOST COMMON CHORD CONFUSIONS")
print("=" * 70)

confusions = []

for i in range(
    len(test_class_names)
):

    for j in range(
        len(test_class_names)
    ):

        if i != j:

            count = cm[i, j]

            if count > 0:

                confusions.append(
                    (
                        count,
                        test_class_names[i],
                        test_class_names[j]
                    )
                )


confusions.sort(
    reverse=True
)


for count, actual, predicted in confusions:

    print(
        f"{actual:6s} -> "
        f"{predicted:6s}: "
        f"{count} frames"
    )


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

np.savetxt(
    "models/chroma_cnn_lstm_confusion_matrix.csv",
    cm,
    delimiter=",",
    fmt="%d"
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

np.save(
    "models/chroma_cnn_lstm_evaluation_predictions.npy",
    predictions
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print(
    f"Final accuracy: "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Final macro F1: "
    f"{macro_f1:.4f}"
)

print(
    f"Final weighted F1: "
    f"{weighted_f1:.4f}"
)