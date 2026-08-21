# 🎸 AI Guitar Chord Recognition

An AI-based guitar chord recognition system that uses **deep learning and audio signal processing** to identify guitar chords from audio recordings.

The project extracts CQT and chroma-based audio features, creates temporal chroma + delta sequences, trains a CNN-LSTM model, evaluates its performance, and provides an application for predicting chords from audio.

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


🎵 Dataset

The project uses annotated guitar songs containing chord labels and corresponding time intervals.

The final dataset contains:

9 songs
910 chord annotations
30 chord classes

The chord vocabulary includes chords such as:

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
🔊 Audio Features
CQT

Constant-Q Transform (CQT) features are extracted from the audio using Librosa.

The project uses:

Sample rate: 22050 Hz
Hop length: 512
CQT bins: 84
Bins per octave: 12
Chroma

12-dimensional chroma features represent the energy of the 12 pitch classes:

C, C#, D, D#, E, F, F#, G, G#, A, A#, B
Delta

Temporal changes in chroma are calculated using frame-to-frame differences.

The final temporal input contains:

12 Chroma features
+
12 Delta features
=
24 features per frame
⏱️ Temporal Modeling

The model uses an 11-frame temporal window.

Final input shape:

(number_of_sequences, 11, 24)

Each sequence therefore contains:

11 temporal frames
×
24 Chroma + Delta features

This allows the model to learn how chord-related features change over time.

🤖 Final CNN-LSTM Model

The final model is:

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

The final trained model is:

models/chroma_delta_cnn_lstm.keras
📊 Model Performance

The final CNN-LSTM model achieved:

Test Accuracy: 57.36%

For the evaluated audio recording:

Song:
014_Evansence_-_My_inmortal


Audio evaluation accuracy:
approximately 59.74%

Performance varies between chords. The model performs better on frequently represented major/minor chords and has difficulty with rare chord classes.
