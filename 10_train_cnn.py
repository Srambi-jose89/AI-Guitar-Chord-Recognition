import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    GlobalAveragePooling1D,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)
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
# 3. CREATE CNN
# ============================================================

print("\n" + "=" * 70)
print("BUILDING 1D CNN")
print("=" * 70)

model = Sequential([

    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu",
        input_shape=(11, 96)
    ),

    BatchNormalization(),

    Conv1D(
        filters=128,
        kernel_size=3,
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling1D(
        pool_size=2
    ),

    GlobalAveragePooling1D(),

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
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# ============================================================
# 5. CALLBACKS
# ============================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        f"{MODEL_FOLDER}/cnn_baseline.keras",
        monitor="val_loss",
        save_best_only=True
    )
]


# ============================================================
# 6. TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CNN")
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

print(
    classification_report(
        y_test,
        predictions,
        labels=np.unique(y_test),
        target_names=[
            label_classes[i]
            for i in np.unique(y_test)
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

test_labels = np.unique(y_test)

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
    f"{MODEL_FOLDER}/cnn_test_predictions.npy"
)

np.save(
    prediction_file,
    predictions
)

print("\nSaved predictions:")
print(prediction_file)


print("\n" + "=" * 70)
print("CNN TRAINING COMPLETE")
print("=" * 70)