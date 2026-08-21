import numpy as np
import tensorflow as tf

from pathlib import Path

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    GlobalAveragePooling1D,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.regularizers import l2

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_FOLDER = "temporal_data"
MODEL_FOLDER = "models"

EPOCHS = 30
BATCH_SIZE = 64

NUM_CLASSES = 30

WINDOW_SIZE = 11
NUM_FEATURES = 96


# ============================================================
# 2. LOAD TEMPORAL DATA
# ============================================================

print("=" * 70)
print("LOADING TEMPORAL DATA")
print("=" * 70)

X_train = np.load(
    f"{DATA_FOLDER}/X_train_seq.npy"
)

y_train = np.load(
    f"{DATA_FOLDER}/y_train_seq.npy"
)

X_validation = np.load(
    f"{DATA_FOLDER}/X_validation_seq.npy"
)

y_validation = np.load(
    f"{DATA_FOLDER}/y_validation_seq.npy"
)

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


print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_validation:", X_validation.shape)
print("y_validation:", y_validation.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("Number of classes:", len(label_classes))


# ============================================================
# 3. CHECK LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 70)

unique_classes, class_counts = np.unique(
    y_train,
    return_counts=True
)

for class_index, count in zip(
    unique_classes,
    class_counts
):

    print(
        f"{class_index:2d} -> "
        f"{label_classes[class_index]:10s} "
        f"{count}"
    )


# ============================================================
# 4. COMPUTE CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("COMPUTING CLASS WEIGHTS")
print("=" * 70)

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(class_index): float(weight)
    for class_index, weight in zip(
        classes,
        weights
    )
}

for class_index, weight in class_weights.items():

    print(
        f"{class_index:2d} -> "
        f"{label_classes[class_index]:10s} "
        f"{weight:.4f}"
    )


# ============================================================
# 5. BUILD IMPROVED CNN
# ============================================================

print("\n" + "=" * 70)
print("BUILDING REGULARIZED 1D CNN")
print("=" * 70)

model = Sequential([

    Input(
        shape=(WINDOW_SIZE, NUM_FEATURES)
    ),

    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    BatchNormalization(),

    Dropout(0.25),

    Conv1D(
        filters=128,
        kernel_size=3,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    BatchNormalization(),

    Dropout(0.30),

    MaxPooling1D(
        pool_size=2
    ),

    GlobalAveragePooling1D(),

    Dense(
        128,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    Dropout(0.40),

    Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ============================================================
# 6. COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


model.summary()


# ============================================================
# 7. CALLBACKS
# ============================================================

Path(MODEL_FOLDER).mkdir(
    exist_ok=True
)

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),

    ModelCheckpoint(
        f"{MODEL_FOLDER}/cnn_improved.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]


# ============================================================
# 8. TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING REGULARIZED CNN")
print("=" * 70)

history = model.fit(

    X_train,
    y_train,

    validation_data=(
        X_validation,
        y_validation
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# 9. TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("TEST EVALUATION")
print("=" * 70)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(
    "Test loss:",
    test_loss
)

print(
    "Test accuracy:",
    test_accuracy
)


# ============================================================
# 10. PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

predictions = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

test_labels = np.unique(y_test)

print(
    classification_report(
        y_test,
        predictions,
        labels=test_labels,

        target_names=[
            label_classes[i]
            for i in test_labels
        ],

        zero_division=0
    )
)


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=test_labels
)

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
# 13. SAVE PREDICTIONS
# ============================================================

prediction_file = (
    f"{MODEL_FOLDER}/cnn_improved_test_predictions.npy"
)

np.save(
    prediction_file,
    predictions
)

print("\nSaved predictions:")
print(prediction_file)


# ============================================================
# 14. SAVE TRAINING HISTORY
# ============================================================

history_file = (
    f"{MODEL_FOLDER}/cnn_improved_history.npy"
)

np.save(
    history_file,
    history.history,
    allow_pickle=True
)

print("\nSaved training history:")
print(history_file)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("IMPROVED CNN TRAINING COMPLETE")
print("=" * 70)

print(
    f"Test accuracy: {test_accuracy:.4f}"
)

print(
    f"Test accuracy (%): "
    f"{test_accuracy * 100:.2f}%"
)