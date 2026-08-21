# 🎸 AI Guitar Chord Recognition

An AI-based guitar chord recognition system that uses **deep learning and audio signal processing** to identify guitar chords from audio recordings.

The project extracts CQT and chroma-based audio features, creates temporal Chroma + Delta sequences, trains a CNN-LSTM model, evaluates its performance, and provides an application for predicting chords from audio recordings.

---

## 📌 Project Overview

The objective of this project is to develop an automated system capable of recognizing guitar chords from audio.

The final system uses:

- Python
- Librosa
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- CNN
- LSTM
- Chroma features
- Delta features
- CQT features

The final deep learning model is a **CNN-LSTM architecture using temporal Chroma + Delta features**.

---

## 🧠 Machine Learning Pipeline

The project follows the following pipeline:

```text
Audio / Chord Annotations
          ↓
Audio Feature Extraction
          ↓
CQT + Chroma Features
          ↓
Feature Preparation & Scaling
          ↓
Chroma + Delta Features
          ↓
11-Frame Temporal Sequences
          ↓
CNN Feature Extraction
          ↓
LSTM Temporal Modeling
          ↓
Dense + Softmax Classification
          ↓
Chord Prediction
          ↓
Timeline Refinement
          ↓
Audio Evaluation
```

---

## 🎵 Dataset

The project uses annotated guitar songs containing chord labels and corresponding time intervals.

The final dataset contains:

- **9 songs**
- **910 chord annotations**
- **30 chord classes**

### Chord Vocabulary

The chord vocabulary includes:

```text
A
A#
Amaj7
Asus2
B
B5
B7
Bm
Bm/A
Bm7
Bsus4
C
C#7
C#m
Cadd9
Cm
D
D#
D#5
E
Em
Em7
Esus4
F
F#m
F/A
Fadd11
Fadd11/A
G
Gm
```

---

## 🔊 Audio Features

### CQT

Constant-Q Transform (CQT) features are extracted from the audio using Librosa.

The project uses:

| Parameter | Value |
|---|---:|
| Sample rate | 22050 Hz |
| Hop length | 512 |
| CQT bins | 84 |
| Bins per octave | 12 |

### Chroma

12-dimensional chroma features represent the energy of the 12 pitch classes:

```text
C, C#, D, D#, E, F, F#, G, G#, A, A#, B
```

### Delta

Temporal changes in chroma are calculated using frame-to-frame differences.

The final temporal input contains:

```text
12 Chroma features
+
12 Delta features
=
24 features per frame
```

---

## ⏱️ Temporal Modeling

The model uses an **11-frame temporal window**.

### Final Input Shape

```text
(number_of_sequences, 11, 24)
```

Each sequence therefore contains:

```text
11 temporal frames
×
24 Chroma + Delta features
```

This allows the model to learn how chord-related features change over time.

---

## 🤖 Final CNN-LSTM Model

The final model architecture is:

```text
Input
  ↓
Conv1D (64 filters)
  ↓
Batch Normalization
  ↓
Dropout
  ↓
Conv1D (128 filters)
  ↓
Batch Normalization
  ↓
Dropout
  ↓
LSTM (128 units)
  ↓
Dropout
  ↓
Dense (128)
  ↓
Dropout
  ↓
Softmax (30 classes)
```

### Trained Model

The final trained model is:

```text
models/chroma_delta_cnn_lstm.keras
```

---

## 📊 Model Performance

The final CNN-LSTM model achieved:

**Test Accuracy: 57.36%**

For the evaluated audio recording:

**Song:**

```text
014_Evansence_-_My_inmortal
```

**Audio evaluation accuracy: approximately 59.74%**

Performance varies between chords. The model performs better on frequently represented major/minor chords and has difficulty with rare chord classes.

---

## 📁 Project Structure

```text
AI-Guitar-Chord-Recognition/
│
├── app_v3.py
│
├── 01_analyze_chord_vocabulary.py
├── 02_extract_features_incomplete.py
├── 03_extract_features_all_songs.py
├── ...
├── 35_evaluate_all_9_song_predictions.py
│
├── models/
│   └── chroma_delta_cnn_lstm.keras
│
├── prepared_ml_data/
│   ├── label_classes.npy
│   └── standard_scaler.joblib
│
├── clean_chords/
│
├── raw_chords/
│
├── .gitignore
└── README.md
```

---

## ⚙️ Requirements

Recommended environment:

- Python 3.10+
- TensorFlow
- NumPy
- Pandas
- Scikit-learn
- Librosa
- Pygame
- Joblib

Install the required packages with:

```bash
pip install tensorflow numpy pandas scikit-learn librosa pygame joblib
```

---

## ▶️ Running the Application

Clone the repository:

```bash
git clone https://github.com/Srambi-jose89/AI-Guitar-Chord-Recognition.git
```

Enter the project directory:

```bash
cd AI-Guitar-Chord-Recognition
```

Install the dependencies:

```bash
pip install tensorflow numpy pandas scikit-learn librosa pygame joblib
```

Run the final application:

```bash
python app_v3.py
```

The application loads the trained CNN-LSTM model:

```text
models/chroma_delta_cnn_lstm.keras
```

and the saved preprocessing information:

```text
prepared_ml_data/standard_scaler.joblib
prepared_ml_data/label_classes.npy
```

---

## 🎯 Final Application

The main application is:

```text
app_v3.py
```

It provides the user interface for working with the AI guitar chord recognition system.

The application performs audio feature extraction and uses the trained CNN-LSTM model to generate chord predictions.

---

## 🔬 Development Stages

The numbered Python files document the development process.

### Dataset and Feature Preparation

```text
01 – 07
```

Dataset analysis, feature extraction, dataset splitting, scaling, and label encoding.

### Baseline and Deep Learning Models

```text
08 – 14
```

Random Forest, CNN, improved CNN, and CNN-LSTM experiments.

### Chroma-Based Modeling

```text
15 – 22
```

Feature auditing, chroma temporal sequences, CNN-LSTM training, evaluation, and the final Chroma + Delta CNN-LSTM model.

### Error Analysis

```text
23 – 26
```

Label consistency, prediction analysis, confusion matrix analysis, and prediction post-processing.

### Audio Inference

```text
27 – 32
```

Raw audio feature extraction, chord prediction, feature verification, timeline refinement, and audio evaluation.

### Multi-Song Evaluation

```text
33 – 35
```

Evaluation and batch prediction across the nine-song dataset.

---

## ⚠️ Limitations

The current model has several limitations:

- The dataset contains only 9 songs.
- Chord classes are imbalanced.
- Some chord classes have very few training examples.
- Validation and test sets contain fewer chord classes than the training set.
- Similar chords can be difficult to distinguish from chroma information alone.
- The current model achieves moderate rather than production-level accuracy.
- Audio recording quality and instrumentation can affect predictions.

---

## 🚀 Future Improvements

Possible future improvements include:

- Increasing the number of training songs.
- Collecting more examples for rare chord classes.
- Using class weighting or balanced sampling.
- Increasing temporal context.
- Experimenting with BiLSTM and GRU architectures.
- Using attention mechanisms.
- Combining CQT, chroma, and spectral features.
- Improving chord transition modeling.
- Using a larger and more diverse guitar dataset.
- Improving real-time prediction.
- Deploying the application as a web application.

---

## 👨‍💻 Project

**AI Guitar Chord Recognition**

Developed using Python, Librosa, TensorFlow/Keras, Scikit-learn, and Pygame.

The project demonstrates an end-to-end machine learning workflow from annotated audio data to a usable AI-based guitar chord recognition application.
