import numpy as np
import tensorflow as tf

from pathlib import Path

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    BatchNormalization,
    Dropout,
    LSTM,
    Dense
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_FOLDER = "temporal_data"
MODEL_FOLDER = "models"

WINDOW_SIZE = 11
NUM_FEATURES = 96
NUM_CLASSES = 30

EPOCHS = 30
BATCH_SIZE = 64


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
# 3. BUILD CNN + LSTM
# ============================================================

print("\n" + "=" * 70)
print("BUILDING CNN + LSTM")
print("=" * 70)

model = Sequential([

    Input(
        shape=(WINDOW_SIZE, NUM_FEATURES)
    ),

    # --------------------------------------------------------
    # CNN extracts local spectral/temporal patterns
    # --------------------------------------------------------

    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu"
    ),

    BatchNormalization(),

    Dropout(0.2),

    Conv1D(
        filters=128,
        kernel_size=3,
        activation="relu"
    ),

    BatchNormalization(),

    Dropout(0.2),

    # --------------------------------------------------------
    # LSTM models the sequence
    # --------------------------------------------------------

    LSTM(
        128,
        return_sequences=False
    ),

    Dropout(0.3),

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ============================================================
# 4. COMPILE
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
# 5. CALLBACKS
# ============================================================

Path(MODEL_FOLDER).mkdir(
    exist_ok=True
)

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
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
        f"{MODEL_FOLDER}/cnn_lstm.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]


# ============================================================
# 6. TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CNN + LSTM")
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

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# 7. TEST EVALUATION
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
# 8. PREDICTIONS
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
# 9. CLASSIFICATION REPORT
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
# 10. CONFUSION MATRIX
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
# 11. SAVE PREDICTIONS
# ============================================================

prediction_file = (
    f"{MODEL_FOLDER}/cnn_lstm_test_predictions.npy"
)

np.save(
    prediction_file,
    predictions
)

print("\nSaved predictions:")

print(prediction_file)


# ============================================================
# 12. SAVE TRAINING HISTORY
# ============================================================

history_file = (
    f"{MODEL_FOLDER}/cnn_lstm_history.npy"
)

np.save(
    history_file,
    history.history,
    allow_pickle=True
)

print("\nSaved training history:")

print(history_file)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CNN + LSTM TRAINING COMPLETE")
print("=" * 70)

print(
    f"Test accuracy: {test_accuracy:.4f}"
)

print(
    f"Test accuracy (%): "
    f"{test_accuracy * 100:.2f}%"
)