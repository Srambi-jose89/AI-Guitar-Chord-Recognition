import numpy as np
import joblib
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. LOAD PREPARED DATA
# ============================================================

data_folder = "prepared_ml_data"

X_train = np.load(
    f"{data_folder}/X_train.npy"
)

X_validation = np.load(
    f"{data_folder}/X_validation.npy"
)

X_test = np.load(
    f"{data_folder}/X_test.npy"
)

y_train = np.load(
    f"{data_folder}/y_train.npy"
)

y_validation = np.load(
    f"{data_folder}/y_validation.npy"
)

y_test = np.load(
    f"{data_folder}/y_test.npy"
)

label_classes = np.load(
    f"{data_folder}/label_classes.npy",
    allow_pickle=True
)


# ============================================================
# 2. BASIC INFORMATION
# ============================================================

print("=" * 70)
print("RANDOM FOREST BASELINE")
print("=" * 70)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_validation:", X_validation.shape)
print("y_validation:", y_validation.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("Number of classes:", len(label_classes))


# ============================================================
# 3. CREATE RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("CREATING MODEL")
print("=" * 70)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)


# ============================================================
# 4. TRAIN
# ============================================================

print("\nTraining Random Forest...")

model.fit(
    X_train,
    y_train
)

print("Training completed.")

# ============================================================
# SAVE TRAINED MODEL
# ============================================================

output_folder = Path("models")
output_folder.mkdir(exist_ok=True)

model_path = output_folder / "random_forest_baseline.joblib"

joblib.dump(
    model,
    model_path
)

print("\nSaved Random Forest model:")
print(model_path.resolve())

# ============================================================
# 5. VALIDATION PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

validation_known_mask = y_validation != -1

X_validation_known = X_validation[
    validation_known_mask
]

y_validation_known = y_validation[
    validation_known_mask
]

validation_predictions = model.predict(
    X_validation_known
)

validation_accuracy = accuracy_score(
    y_validation_known,
    validation_predictions
)

print(
    "Validation accuracy (known chords):",
    validation_accuracy
)


# ============================================================
# 6. TEST PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("TEST")
print("=" * 70)

test_known_mask = y_test != -1

X_test_known = X_test[
    test_known_mask
]

y_test_known = y_test[
    test_known_mask
]

test_predictions = model.predict(
    X_test_known
)

# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "actual": [
        label_classes[i]
        for i in y_test_known
    ],

    "predicted": [
        label_classes[i]
        for i in test_predictions
    ]
})

prediction_path = output_folder / "random_forest_test_predictions.csv"

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("\nSaved test predictions:")
print(prediction_path.resolve())

test_accuracy = accuracy_score(
    y_test_known,
    test_predictions
)

print(
    "Test accuracy:",
    test_accuracy
)


# ============================================================
# 7. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("TEST CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_test_known,
        test_predictions,
        labels=np.unique(y_test_known),
        target_names=[
            label_classes[i]
            for i in np.unique(y_test_known)
        ],
        zero_division=0
    )
)


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

test_labels = np.unique(y_test_known)

cm = confusion_matrix(
    y_test_known,
    test_predictions,
    labels=test_labels
)

cm_df = pd.DataFrame(
    cm,
    index=[
        label_classes[i]
        for i in test_labels
    ],
    columns=[
        label_classes[i]
        for i in test_labels
    ]
)

cm_path = output_folder / "random_forest_confusion_matrix.csv"

cm_df.to_csv(cm_path)

print("\nSaved confusion matrix:")
print(cm_path.resolve())

print("Labels:")

for i, label_index in enumerate(test_labels):
    print(
        i,
        "->",
        label_classes[label_index]
    )

print("\nMatrix:")
print(cm)


# ============================================================
# 9. UNSEEN VALIDATION CHORD
# ============================================================

print("\n" + "=" * 70)
print("UNSEEN CHORD ANALYSIS")
print("=" * 70)

print(
    "G#m was not present during training."
)

print("\nDone")
