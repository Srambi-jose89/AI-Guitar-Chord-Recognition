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
Audio 
