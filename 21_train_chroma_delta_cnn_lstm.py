import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    BatchNormalization,
    Dropout,
    LSTM,
    Dense
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)


# ============================================================
# SETTINGS
# ============================================================

DATA_FOLDER = "temporal_chroma_delta_11"
MODEL_PATH = "models/chroma_delta_cnn_lstm.keras"

EPOCHS = 30
BATCH_SIZE = 64


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING CHROMA + DELTA TEMPORAL DATA")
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
# BUILD MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING CHROMA + DELTA CNN + LSTM")
print("=" * 70)

model = Sequential([

    tf.keras.Input(
        shape=(
            X_train.shape[1],
            X_train.shape[2]
        )
    ),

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

    LSTM(
        128
    ),

    Dropout(0.3),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        len(label_classes),
        activation="softmax"
    )
])


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
]


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CHROMA + DELTA CNN + LSTM")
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
# TEST
# ============================================================

print("\n" + "=" * 70)
print("TEST EVALUATION")
print("=" * 70)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print(
    f"Test loss: {test_loss}"
)

print(
    f"Test accuracy: {test_accuracy}"
)

print(
    f"Test accuracy (%): "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# SAVE HISTORY
# ============================================================

np.save(
    "models/chroma_delta_cnn_lstm_history.npy",
    history.history
)


print("\n" + "=" * 70)
print("CHROMA + DELTA CNN + LSTM COMPLETE")
print("=" * 70)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)