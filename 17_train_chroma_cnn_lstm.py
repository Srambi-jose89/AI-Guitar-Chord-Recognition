import numpy as np
import tensorflow as tf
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
    ReduceLROnPlateau,
    ModelCheckpoint
)




# ============================================================
# SETTINGS
# ============================================================


DATA_FOLDER = "temporal_chroma_11"
MODEL_FOLDER = "models"


NUM_CLASSES = 30
NUM_FEATURES = 12
WINDOW_SIZE = 11




# ============================================================
# LOAD DATA
# ============================================================


print("=" * 70)
print("LOADING CHROMA-ONLY TEMPORAL DATA")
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




print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


print("X_validation:", X_validation.shape)
print("y_validation:", y_validation.shape)


print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


print("Number of classes:", NUM_CLASSES)




# ============================================================
# BUILD MODEL
# ============================================================


print("\n" + "=" * 70)
print("BUILDING CHROMA-ONLY CNN + LSTM")
print("=" * 70)

model = Sequential([

    Input(
        shape=(WINDOW_SIZE, NUM_FEATURES)
    ),

    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu"
    ),

    BatchNormalization(),

    Dropout(0.3),

    Conv1D(
        filters=128,
        kernel_size=3,
        activation="relu"
    ),

    BatchNormalization(),

    Dropout(0.3),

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
        NUM_CLASSES,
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

checkpoint = ModelCheckpoint(
    f"{MODEL_FOLDER}/chroma_cnn_lstm.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CHROMA-ONLY CNN + LSTM")
print("=" * 70)

history = model.fit(

    X_train,
    y_train,

    validation_data=(
        X_validation,
        y_validation
    ),

    epochs=30,

    batch_size=64,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],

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
    "Test loss:",
    test_loss
)

print(
    "Test accuracy:",
    test_accuracy
)

print(
    "Test accuracy (%):",
    test_accuracy * 100
)


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    X_test
)

predicted_classes = np.argmax(
    predictions,
    axis=1
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

np.save(
    f"{MODEL_FOLDER}/chroma_cnn_lstm_test_predictions.npy",
    predicted_classes
)

np.save(
    f"{MODEL_FOLDER}/chroma_cnn_lstm_history.npy",
    history.history
)


print("\nSaved predictions:")
print(
    f"{MODEL_FOLDER}/chroma_cnn_lstm_test_predictions.npy"
)

print("\nSaved training history:")
print(
    f"{MODEL_FOLDER}/chroma_cnn_lstm_history.npy"
)


print("\n" + "=" * 70)
print("CHROMA-ONLY CNN + LSTM COMPLETE")
print("=" * 70)

print(
    f"Test accuracy: {test_accuracy:.4f}"
)

print(
    f"Test accuracy (%): {test_accuracy * 100:.2f}%"
)