import numpy as np
import tensorflow as tf


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)




# ============================================================
# SETTINGS
# ============================================================


MODEL_PATH = "models/chroma_delta_cnn_lstm.keras"


DATA_FOLDER = "temporal_chroma_delta_11"


LABEL_PATH = "prepared_ml_data/label_classes.npy"




# ============================================================
# LOAD MODEL
# ============================================================


print("=" * 70)
print("LOADING FINAL CHROMA + DELTA CNN + LSTM MODEL")
print("=" * 70)


model = tf.keras.models.load_model(MODEL_PATH)


print("Model loaded successfully.")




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


label_classes = np.load(
    LABEL_PATH,
    allow_pickle=True
)




print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


print("Number of classes:", len(label_classes))




# ============================================================
# CHECK LABELS
# ============================================================


print("\n" + "=" * 70)
print("LABEL CHECK")
print("=" * 70)


print("Minimum test label:", y_test.min())
print("Maximum test label:", y_test.max())

print("Number of unique test labels:",
      len(np.unique(y_test)))

print("\nLabel classes:")

for i, label in enumerate(label_classes):
    print(f"{i}: {label}")


# ============================================================
# PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

probabilities = model.predict(
    X_test,
    verbose=1
)

y_pred = np.argmax(
    probabilities,
    axis=1
)

print("Predictions generated successfully.")


# ============================================================
# BASIC ACCURACY
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST ACCURACY")
print("=" * 70)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print(f"Accuracy: {accuracy:.4f}")
print(f"Accuracy (%): {accuracy * 100:.2f}%")


# ============================================================
# PRECISION / RECALL / F1
# ============================================================

print("\n" + "=" * 70)
print("PRECISION / RECALL / F1 SCORE")
print("=" * 70)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print(f"Weighted Precision: {precision:.4f}")
print(f"Weighted Recall:    {recall:.4f}")
print(f"Weighted F1 Score:  {f1:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

class_names = [
    str(label)
    for label in label_classes
]

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(label_classes)),
        target_names=class_names,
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
    labels=np.arange(len(label_classes))
)

print("Rows = Actual")
print("Columns = Predicted")
print()

print(cm)


# ============================================================
# PER-CHORD ACCURACY
# ============================================================

print("\n" + "=" * 70)
print("PER-CHORD ACCURACY")
print("=" * 70)

for i, label in enumerate(label_classes):

    mask = y_test == i

    total = np.sum(mask)

    if total == 0:
        print(
            f"{label}: No test samples"
        )
        continue

    correct = np.sum(
        y_pred[mask] == i
    )

    chord_accuracy = correct / total

    print(
        f"{label:<12} "
        f"Correct: {correct:<5} "
        f"Total: {total:<5} "
        f"Accuracy: {chord_accuracy * 100:.2f}%"
    )


# ============================================================
# MOST COMMON PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTION")
print("=" * 70)

unique_predictions, prediction_counts = np.unique(
    y_pred,
    return_counts=True
)

for label_index, count in zip(
    unique_predictions,
    prediction_counts
):

    print(
        f"{label_classes[label_index]:<12} "
        f"{count}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SAVING EVALUATION RESULTS")
print("=" * 70)

np.save(
    "models/final_y_pred.npy",
    y_pred
)

np.save(
    "models/final_confusion_matrix.npy",
    cm
)

np.save(
    "models/final_test_probabilities.npy",
    probabilities
)

print("Saved:")
print("models/final_y_pred.npy")
print("models/final_confusion_matrix.npy")
print("models/final_test_probabilities.npy")


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL EVALUATION COMPLETE")
print("=" * 70)

print(
    f"Final Test Accuracy : {accuracy * 100:.2f}%"
)

print(
    f"Weighted Precision  : {precision:.4f}"
)

print(
    f"Weighted Recall     : {recall:.4f}"
)

print(
    f"Weighted F1 Score   : {f1:.4f}"
)