import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/chroma_delta_cnn_lstm.keras"

LABEL_PATH = (
    "prepared_ml_data/label_classes.npy"
)

DATA_FOLDER = "temporal_chroma_delta_11"

OUTPUT_FOLDER = "predictions"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("LOADING FINAL CHROMA + DELTA CNN-LSTM MODEL")
print("=" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# LOAD LABEL CLASSES
# ============================================================

label_classes = np.load(
    LABEL_PATH,
    allow_pickle=True
)

print(
    "Number of classes:",
    len(label_classes)
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING TEST DATA")
print("=" * 70)

X_test = np.load(
    f"{DATA_FOLDER}/X_test_seq.npy"
)

y_test = np.load(
    f"{DATA_FOLDER}/y_test_seq.npy"
)

print(
    "X_test:",
    X_test.shape
)

print(
    "y_test:",
    y_test.shape
)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

probabilities = model.predict(
    X_test,
    verbose=1
)

y_pred = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# OVERALL ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("OVERALL TEST ACCURACY")
print("=" * 70)

print(
    f"Accuracy: {accuracy:.4f}"
)

print(
    f"Accuracy (%): {accuracy * 100:.2f}%"
)


# ============================================================
# ACTUAL CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("ACTUAL TEST CLASS DISTRIBUTION")
print("=" * 70)

actual_labels, actual_counts = np.unique(
    y_test,
    return_counts=True
)

for label, count in zip(
    actual_labels,
    actual_counts
):

    print(
        f"{label:>3}: "
        f"{str(label_classes[label]):<10} "
        f"{count}"
    )


# ============================================================
# PREDICTED CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("PREDICTED CLASS DISTRIBUTION")
print("=" * 70)

predicted_labels, predicted_counts = np.unique(
    y_pred,
    return_counts=True
)

for label, count in zip(
    predicted_labels,
    predicted_counts
):

    print(
        f"{label:>3}: "
        f"{str(label_classes[label]):<10} "
        f"{count}"
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

test_classes = np.unique(
    np.concatenate(
        [
            y_test,
            y_pred
        ]
    )
)

target_names = [
    str(label_classes[label])
    for label in test_classes
]

print(
    classification_report(
        y_test,
        y_pred,
        labels=test_classes,
        target_names=target_names,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=test_classes
)

cm_df = pd.DataFrame(
    cm,
    index=[
        str(label_classes[label])
        for label in test_classes
    ],
    columns=[
        str(label_classes[label])
        for label in test_classes
    ]
)

print(cm_df)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

cm_path = os.path.join(
    OUTPUT_FOLDER,
    "25_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)

print(
    "\nConfusion matrix saved:",
    cm_path
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "Actual_Label":
        y_test,

    "Actual_Chord":
        [
            str(label_classes[label])
            for label in y_test
        ],

    "Predicted_Label":
        y_pred,

    "Predicted_Chord":
        [
            str(label_classes[label])
            for label in y_pred
        ],

    "Confidence":
        np.max(
            probabilities,
            axis=1
        )
})


prediction_path = os.path.join(
    OUTPUT_FOLDER,
    "25_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

print(
    "Predictions saved:",
    prediction_path
)


# ============================================================
# MOST COMMON ERRORS
# ============================================================

print("\n" + "=" * 70)
print("MOST COMMON MISCLASSIFICATIONS")
print("=" * 70)

errors = prediction_df[
    prediction_df["Actual_Label"]
    !=
    prediction_df["Predicted_Label"]
]

if len(errors) == 0:

    print("No classification errors.")

else:

    error_counts = (
        errors
        .groupby(
            [
                "Actual_Chord",
                "Predicted_Chord"
            ]
        )
        .size()
        .sort_values(
            ascending=False
        )
    )

    for (
        (actual, predicted),
        count
    ) in error_counts.head(20).items():

        print(
            f"Actual: {actual:<10} "
            f"Predicted: {predicted:<10} "
            f"Count: {count}"
        )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL ERROR ANALYSIS SUMMARY")
print("=" * 70)

print(
    f"Test samples: {len(y_test)}"
)

print(
    f"Correct predictions: "
    f"{np.sum(y_test == y_pred)}"
)

print(
    f"Incorrect predictions: "
    f"{np.sum(y_test != y_pred)}"
)

print(
    f"Accuracy: "
    f"{accuracy * 100:.2f}%"
)

print(
    "\nFILE 25 COMPLETE"
)