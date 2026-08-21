# ============================================================
# AI CHORD RECOGNITION PROJECT
# AI Chord Recognition + Manual Chord Annotation Tool
# ============================================================
#
# FEATURES
# ------------------------------------------------------------
# AI:
#   - Load trained Chroma + Delta CNN-LSTM model
#   - Load training StandardScaler
#   - Load chord label classes
#   - Extract CQT + Chroma from audio
#   - Apply training scaler
#   - Create Chroma + Delta features
#   - Create 11-frame temporal sequences
#   - Predict chords
#   - Calculate prediction confidence
#   - Merge consecutive identical predictions
#   - Display AI chord timeline
#   - Export AI predictions to CSV
#
# MANUAL:
#   - Select MP3 songs
#   - Read matching chord TXT files
#   - Manual chord annotation
#   - Capo support
#   - Previous / Current / Next chord
#   - Undo
#   - Skip chord
#   - Save annotations to CSV
#
# ============================================================


import tkinter as tk
from tkinter import ttk, messagebox
import pygame
import os
import re
import csv
import threading

import numpy as np
import pandas as pd
import librosa
import joblib
import tensorflow as tf


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

SONG_FOLDER = os.path.join(
    BASE_DIR,
    "songs"
)

CHORD_FOLDER = os.path.join(
    BASE_DIR,
    "raw_chords"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "output"
)

PREDICTION_FOLDER = os.path.join(
    BASE_DIR,
    "predictions"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "chroma_delta_cnn_lstm.keras"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "prepared_ml_data",
    "standard_scaler.joblib"
)

LABEL_PATH = os.path.join(
    BASE_DIR,
    "prepared_ml_data",
    "label_classes.npy"
)


os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

os.makedirs(
    PREDICTION_FOLDER,
    exist_ok=True
)


# ============================================================
# 2. AUDIO SETTINGS
# ============================================================

SAMPLE_RATE = 22050
HOP_LENGTH = 512

N_BINS = 84
BINS_PER_OCTAVE = 12

WINDOW_SIZE = 11


# ============================================================
# 3. INITIALIZE AUDIO
# ============================================================

pygame.init()

try:

    pygame.mixer.init()

except pygame.error as error:

    print(
        "Audio initialization error:",
        error
    )


# ============================================================
# 4. GLOBAL STATE
# ============================================================

current_line = 0

annotations = []

last_time = 0

chord_lines = []

song = ""

ai_predictions = []

ai_segments = []

model = None

scaler = None

label_classes = None


# ============================================================
# 5. MUSICAL NOTE / CAPO TRANSPOSITION
# ============================================================

NOTE_NAMES = [
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B"
]


NOTE_TO_NUMBER = {

    "C": 0,

    "C#": 1,
    "Db": 1,

    "D": 2,

    "D#": 3,
    "Eb": 3,

    "E": 4,

    "F": 5,

    "F#": 6,
    "Gb": 6,

    "G": 7,

    "G#": 8,
    "Ab": 8,

    "A": 9,

    "A#": 10,
    "Bb": 10,

    "B": 11

}


def transpose_note(
    note,
    capo
):

    if note not in NOTE_TO_NUMBER:

        return note

    original_number = NOTE_TO_NUMBER[note]

    new_number = (
        original_number + capo
    ) % 12

    return NOTE_NAMES[new_number]


def transpose_chord(
    chord,
    capo
):

    if capo == 0:

        return chord

    if "/" in chord:

        main_chord, bass_note = chord.split(
            "/",
            1
        )

        main_match = re.match(
            r'^([A-G][#b]?)(.*)$',
            main_chord
        )

        bass_match = re.match(
            r'^([A-G][#b]?)$',
            bass_note
        )

        if main_match:

            root = main_match.group(1)

            suffix = main_match.group(2)

            new_root = transpose_note(
                root,
                capo
            )

            if bass_match:

                new_bass = transpose_note(
                    bass_match.group(1),
                    capo
                )

                return (
                    f"{new_root}"
                    f"{suffix}/"
                    f"{new_bass}"
                )

            return (
                f"{new_root}"
                f"{suffix}"
            )

    match = re.match(
        r'^([A-G][#b]?)(.*)$',
        chord
    )

    if not match:

        return chord

    root = match.group(1)

    suffix = match.group(2)

    new_root = transpose_note(
        root,
        capo
    )

    return new_root + suffix


# ============================================================
# 6. CHORD REGEX
# ============================================================

CHORD_PATTERN = re.compile(
    r'(?<![A-Za-z])'
    r'[A-G][#b]?'
    r'(?:'
        r'maj\d*'
        r'|min\d*'
        r'|m\d*'
        r'|sus\d*'
        r'|dim\d*'
        r'|aug\d*'
        r'|add\d*'
        r'|\d+'
    r')?'
    r'(?:/[A-G][#b]?)?'
    r'(?![A-Za-z])'
)


# ============================================================
# 7. LOAD MANUAL CHORD FILE
# ============================================================

def load_song(
    song_name
):

    global chord_lines

    global current_line

    global annotations

    global last_time

    txt_name = (
        os.path.splitext(song_name)[0]
        + ".txt"
    )

    txt_path = os.path.join(
        CHORD_FOLDER,
        txt_name
    )

    if not os.path.exists(txt_path):

        current_label.config(
            text="Matching chord TXT file not found."
        )

        return False

    with open(
        txt_path,
        "r",
        encoding="utf-8"
    ) as file:

        all_lines = file.readlines()

    chord_lines = []

    annotations = []

    current_line = 0

    last_time = 0

    for original_line in all_lines:

        line = original_line.strip()

        if not line:

            continue

        if (
            line.startswith("[")
            and
            line.endswith("]")
        ):

            continue

        repeat_count = 1

        repeat_match = re.search(
            r'\bx(\d+)\s*$',
            line,
            flags=re.IGNORECASE
        )

        if repeat_match:

            repeat_count = int(
                repeat_match.group(1)
            )

            line = line[
                :repeat_match.start()
            ].strip()

        line = line.replace(
            "(",
            ""
        )

        line = line.replace(
            ")",
            ""
        )

        matches = CHORD_PATTERN.findall(
            line
        )

        if not matches:

            continue

        remaining = line

        for chord in matches:

            remaining = remaining.replace(
                chord,
                "",
                1
            )

        remaining = re.sub(
            r'[\s|,\-]+',
            '',
            remaining
        )

        if len(remaining) <= 2:

            for _ in range(
                repeat_count
            ):

                chord_lines.extend(
                    matches
                )

    print(
        "\nManual chord count:",
        len(chord_lines)
    )

    update_current_chord_display()

    return bool(chord_lines)


# ============================================================
# 8. DISPLAY MANUAL CHORD
# ============================================================

def update_current_chord_display():

    if not chord_lines:

        return

    if current_line >= len(
        chord_lines
    ):

        current_label.config(
            text="Song Finished"
        )

        update_sequence_display()

        return

    shape = chord_lines[
        current_line
    ]

    capo = capo_var.get()

    sounding = transpose_chord(
        shape,
        capo
    )

    current_label.config(
        text=(
            f"Chord "
            f"{current_line + 1}/"
            f"{len(chord_lines)}\n"
            f"Shape: {shape}\n"
            f"Sounding: {sounding}"
        )
    )

    update_sequence_display()


# ============================================================
# 9. PREVIOUS / CURRENT / NEXT
# ============================================================

def update_sequence_display():

    if not chord_lines:

        sequence_label.config(
            text=(
                "Previous: ---\n"
                "Current:  ---\n"
                "Next:     ---"
            )
        )

        return

    if current_line >= len(
        chord_lines
    ):

        previous = (
            chord_lines[-1]
        )

        sequence_label.config(
            text=(
                f"Previous: {previous}\n"
                "Current:  FINISHED\n"
                "Next:     ---"
            )
        )

        return

    previous = (
        chord_lines[
            current_line - 1
        ]
        if current_line > 0
        else "---"
    )

    current = chord_lines[
        current_line
    ]

    next_chord = (
        chord_lines[
            current_line + 1
        ]
        if current_line + 1
        < len(chord_lines)
        else "---"
    )

    sequence_label.config(
        text=(
            f"Previous: {previous}\n"
            f"Current:  {current}\n"
            f"Next:     {next_chord}"
        )
    )


# ============================================================
# 10. PLAY SONG
# ============================================================

def play_song():

    global song

    global last_time

    if not songs:

        return

    song = selected_song.get()

    load_song(song)

    song_path = os.path.join(
        SONG_FOLDER,
        song
    )

    try:

        pygame.mixer.music.load(
            song_path
        )

        pygame.mixer.music.play()

        last_time = 0

        song_label.config(
            text=f"Song: {song}"
        )

    except pygame.error as error:

        print(
            "Audio error:",
            error
        )


# ============================================================
# 11. PAUSE / RESUME
# ============================================================

def pause_song():

    pygame.mixer.music.pause()


def resume_song():

    pygame.mixer.music.unpause()


# ============================================================
# 12. MANUAL ANNOTATION
# ============================================================

def next_line(
    event=None
):

    global current_line

    global last_time

    if not chord_lines:

        return

    if current_line >= len(
        chord_lines
    ):

        return

    current_time = (
        pygame.mixer.music.get_pos()
        / 1000
    )

    if current_time < 0:

        return

    shape = chord_lines[
        current_line
    ]

    capo = capo_var.get()

    sounding = transpose_chord(
        shape,
        capo
    )

    annotations.append(
        [
            round(last_time, 2),
            round(current_time, 2),
            shape,
            sounding,
            capo
        ]
    )

    last_time = current_time

    current_line += 1

    update_current_chord_display()


# ============================================================
# 13. UNDO
# ============================================================

def undo_annotation():

    global current_line

    global last_time

    if not annotations:

        return

    annotations.pop()

    if current_line > 0:

        current_line -= 1

    if annotations:

        last_time = annotations[-1][1]

    else:

        last_time = 0

    update_current_chord_display()


# ============================================================
# 14. SKIP
# ============================================================

def skip_chord():

    global current_line

    if not chord_lines:

        return

    if current_line >= len(
        chord_lines
    ):

        return

    current_line += 1

    update_current_chord_display()


# ============================================================
# 15. CAPO
# ============================================================

def capo_changed(
    *args
):

    update_current_chord_display()


# ============================================================
# 16. SAVE MANUAL CSV
# ============================================================

def save_csv():

    if not annotations:

        status_label.config(
            text="No annotations to save."
        )

        return

    if not song:

        status_label.config(
            text="No song selected."
        )

        return

    csv_name = (
        os.path.splitext(song)[0]
        + "_annotations.csv"
    )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        csv_name
    )

    try:

        with open(
            output_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow(
                [
                    "Start_Time",
                    "End_Time",
                    "Chord_Shape",
                    "Sounding_Chord",
                    "Capo"
                ]
            )

            writer.writerows(
                annotations
            )

        status_label.config(
            text=f"Saved: {csv_name}"
        )

    except PermissionError:

        status_label.config(
            text="Close the CSV in Excel and try again."
        )


# ============================================================
# 17. LOAD AI MODEL
# ============================================================

def load_ai_model():

    global model

    global scaler

    global label_classes

    try:

        if not os.path.exists(
            MODEL_PATH
        ):

            raise FileNotFoundError(
                f"Model not found:\n{MODEL_PATH}"
            )

        if not os.path.exists(
            SCALER_PATH
        ):

            raise FileNotFoundError(
                f"Scaler not found:\n{SCALER_PATH}"
            )

        if not os.path.exists(
            LABEL_PATH
        ):

            raise FileNotFoundError(
                f"Label classes not found:\n{LABEL_PATH}"
            )

        model = tf.keras.models.load_model(
            MODEL_PATH
        )

        scaler = joblib.load(
            SCALER_PATH
        )

        label_classes = np.load(
            LABEL_PATH,
            allow_pickle=True
        )

        print(
            "AI model loaded successfully."
        )

        print(
            "Number of classes:",
            len(label_classes)
        )

        return True

    except Exception as error:

        messagebox.showerror(
            "AI Model Error",
            str(error)
        )

        return False


# ============================================================
# 18. EXTRACT AUDIO FEATURES
# ============================================================

def extract_audio_features(
    audio_path
):

    print(
        "\nExtracting audio features..."
    )

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    print(
        "Duration:",
        round(
            len(y) / sr,
            2
        ),
        "seconds"
    )

    # --------------------------------------------------------
    # CQT
    # --------------------------------------------------------

    cqt = librosa.cqt(
        y,
        sr=sr,
        hop_length=HOP_LENGTH,
        n_bins=N_BINS,
        bins_per_octave=BINS_PER_OCTAVE
    )

    cqt_magnitude = np.abs(
        cqt
    )

    # --------------------------------------------------------
    # Chroma
    # --------------------------------------------------------

    chroma = librosa.feature.chroma_cqt(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH,
        n_chroma=12
    )

    # --------------------------------------------------------
    # Align CQT and Chroma
    # --------------------------------------------------------

    number_of_frames = min(
        cqt_magnitude.shape[1],
        chroma.shape[1]
    )

    cqt_magnitude = (
        cqt_magnitude[
            :,
            :number_of_frames
        ]
    )

    chroma = (
        chroma[
            :,
            :number_of_frames
        ]
    )

    # --------------------------------------------------------
    # Combine CQT + Chroma
    # --------------------------------------------------------

    raw_features = np.concatenate(
        [
            cqt_magnitude.T,
            chroma.T
        ],
        axis=1
    )

    print(
        "Raw feature matrix:",
        raw_features.shape
    )

    if raw_features.shape[1] != 96:

        raise ValueError(
            "Expected 96 features, "
            f"got {raw_features.shape[1]}"
        )

    # --------------------------------------------------------
    # Scale using training scaler
    # --------------------------------------------------------

    scaled_features = scaler.transform(
        raw_features
    ).astype(
        np.float32
    )

    # --------------------------------------------------------
    # Extract scaled chroma
    #
    # CQT = 0:84
    # Chroma = 84:96
    # --------------------------------------------------------

    scaled_chroma = scaled_features[
        :,
        84:96
    ]

    # --------------------------------------------------------
    # Delta
    # --------------------------------------------------------

    delta = np.zeros_like(
        scaled_chroma
    )

    delta[1:] = (
        scaled_chroma[1:]
        -
        scaled_chroma[:-1]
    )

    # --------------------------------------------------------
    # Chroma + Delta
    # --------------------------------------------------------

    combined = np.concatenate(
        [
            scaled_chroma,
            delta
        ],
        axis=1
    )

    print(
        "Chroma + Delta:",
        combined.shape
    )

    # --------------------------------------------------------
    # Create sequences
    # --------------------------------------------------------

    sequences = []

    times = []

    frame_times = librosa.frames_to_time(
        np.arange(
            number_of_frames
        ),
        sr=sr,
        hop_length=HOP_LENGTH
    )

    for i in range(
        number_of_frames
        - WINDOW_SIZE
        + 1
    ):

        sequences.append(
            combined[
                i:i + WINDOW_SIZE
            ]
        )

        times.append(
            frame_times[
                i + WINDOW_SIZE - 1
            ]
        )

    sequences = np.asarray(
        sequences,
        dtype=np.float32
    )

    times = np.asarray(
        times
    )

    print(
        "Sequence shape:",
        sequences.shape
    )

    return (
        sequences,
        times
    )


# ============================================================
# 19. AI PREDICTION
# ============================================================

def run_ai_prediction():

    global ai_predictions

    global ai_segments

    if not songs:

        messagebox.showwarning(
            "No Songs",
            "No MP3 files found."
        )

        return

    selected = selected_song.get()

    audio_path = os.path.join(
        SONG_FOLDER,
        selected
    )

    if not os.path.exists(
        audio_path
    ):

        messagebox.showerror(
            "Audio Error",
            "Audio file not found."
        )

        return

    analyze_button.config(
        state=tk.DISABLED
    )

    status_label.config(
        text="AI is analyzing the audio..."
    )

    window.update_idletasks()

    try:

        if model is None:

            success = load_ai_model()

            if not success:

                return

        sequences, times = (
            extract_audio_features(
                audio_path
            )
        )

        print(
            "\nRunning CNN-LSTM prediction..."
        )

        probabilities = model.predict(
            sequences,
            batch_size=64,
            verbose=0
        )

        predicted_indices = np.argmax(
            probabilities,
            axis=1
        )

        confidences = np.max(
            probabilities,
            axis=1
        )

        ai_predictions = []

        for i in range(
            len(predicted_indices)
        ):

            index = int(
                predicted_indices[i]
            )

            chord = str(
                label_classes[index]
            )

            confidence = float(
                confidences[i]
            )

            ai_predictions.append(
                {
                    "Start_Time":
                        float(times[i]),
                    "Predicted_Chord":
                        chord,
                    "Confidence":
                        confidence
                }
            )

        # ----------------------------------------------------
        # Refine timeline
        # ----------------------------------------------------

        ai_segments = (
            create_ai_segments(
                ai_predictions
            )
        )

        display_ai_segments()

        save_ai_predictions(
            selected
        )

        status_label.config(
            text=(
                f"AI analysis complete: "
                f"{len(ai_segments)} chord segments"
            )
        )

        ai_accuracy_label.config(
            text=(
                f"AI Prediction Segments: "
                f"{len(ai_segments)}"
            )
        )

    except Exception as error:

        print(
            "AI prediction error:",
            error
        )

        messagebox.showerror(
            "AI Prediction Error",
            str(error)
        )

        status_label.config(
            text="AI analysis failed."

        )

    finally:

        analyze_button.config(
            state=tk.NORMAL
        )


# ============================================================
# 20. CREATE AI SEGMENTS
# ============================================================

def create_ai_segments(
    predictions
):

    if not predictions:

        return []

    segments = []

    current_chord = (
        predictions[0]
        ["Predicted_Chord"]
    )

    start_time = (
        predictions[0]
        ["Start_Time"]
    )

    confidence_values = [
        predictions[0]
        ["Confidence"]
    ]

    frame_count = 1

    for i in range(
        1,
        len(predictions)
    ):

        prediction = predictions[i]

        chord = prediction[
            "Predicted_Chord"
        ]

        if chord == current_chord:

            confidence_values.append(
                prediction[
                    "Confidence"
                ]
            )

            frame_count += 1

        else:

            end_time = prediction[
                "Start_Time"
            ]

            segments.append(
                {
                    "Start_Time":
                        start_time,

                    "End_Time":
                        end_time,

                    "Chord":
                        current_chord,

                    "Duration":
                        end_time
                        - start_time,

                    "Frames":
                        frame_count,

                    "Average_Confidence":
                        float(
                            np.mean(
                                confidence_values
                            )
                        )
                }
            )

            current_chord = chord

            start_time = (
                prediction[
                    "Start_Time"
                ]
            )

            confidence_values = [
                prediction[
                    "Confidence"
                ]
            ]

            frame_count = 1

    # --------------------------------------------------------
    # Final segment
    # --------------------------------------------------------

    final_end = (
        predictions[-1]
        ["Start_Time"]
    )

    if len(predictions) > 1:

        frame_interval = (
            predictions[-1]["Start_Time"]
            -
            predictions[-2]["Start_Time"]
        )

    else:

        frame_interval = (
            HOP_LENGTH
            /
            SAMPLE_RATE
        )

    final_end += frame_interval

    segments.append(
        {
            "Start_Time":
                start_time,

            "End_Time":
                final_end,

            "Chord":
                current_chord,

            "Duration":
                final_end
                - start_time,

            "Frames":
                frame_count,

            "Average_Confidence":
                float(
                    np.mean(
                        confidence_values
                    )
                )
        }
    )

    return segments


# ============================================================
# 21. DISPLAY AI SEGMENTS
# ============================================================

def display_ai_segments():

    for item in ai_tree.get_children():

        ai_tree.delete(item)

    for segment in ai_segments:

        confidence = (
            segment[
                "Average_Confidence"
            ]
            * 100
        )

        ai_tree.insert(
            "",
            tk.END,
            values=(
                f"{segment['Start_Time']:.2f}",
                f"{segment['End_Time']:.2f}",
                segment["Chord"],
                f"{segment['Duration']:.2f}",
                f"{confidence:.1f}%"
            )
        )


# ============================================================
# 22. SAVE AI PREDICTIONS
# ============================================================

def save_ai_predictions(
    song_name
):

    if not ai_segments:

        return

    filename = (
        os.path.splitext(song_name)[0]
        +
        "_AI_predictions.csv"
    )

    path = os.path.join(
        PREDICTION_FOLDER,
        filename
    )

    dataframe = pd.DataFrame(
        ai_segments
    )

    dataframe.to_csv(
        path,
        index=False
    )

    print(
        "AI predictions saved:",
        path
    )


# ============================================================
# 23. SELECT AI SEGMENT
# ============================================================

def ai_segment_selected(
    event=None
):

    selected_items = (
        ai_tree.selection()
    )

    if not selected_items:

        return

    item = selected_items[0]

    values = ai_tree.item(
        item,
        "values"
    )

    if not values:

        return

    start_time = float(
        values[0]
    )

    # --------------------------------------------------------
    # Move audio to chord position
    # --------------------------------------------------------

    pygame.mixer.music.play(
        start=0
    )

    pygame.mixer.music.set_pos(
        start_time
    )

    timer_label.config(
        text=f"{start_time:.2f} sec"
    )

    current_label.config(
        text=(
            f"AI Chord: {values[2]}\n"
            f"Time: {values[0]} - {values[1]}\n"
            f"Confidence: {values[4]}"
        )
    )


# ============================================================
# 24. AI ANALYSIS THREAD
# ============================================================

def start_ai_analysis():

    thread = threading.Thread(
        target=run_ai_prediction,
        daemon=True
    )

    thread.start()


# ============================================================
# 25. TIMER
# ============================================================

def update_timer():

    if pygame.mixer.music.get_busy():

        current_time = (
            pygame.mixer.music.get_pos()
            / 1000
        )

        if current_time >= 0:

            timer_label.config(
                text=f"{current_time:.2f} sec"
            )

    window.after(
        100,
        update_timer
    )


# ============================================================
# 26. GUI
# ============================================================

window = tk.Tk()

window.title(
    "AI Chord Recognition Tool"
)

window.geometry(
    "1100x850"
)


# ============================================================
# TITLE
# ============================================================

tk.Label(
    window,
    text="AI Chord Recognition Tool",
    font=(
        "Arial",
        22,
        "bold"
    )
).pack(
    pady=10
)


# ============================================================
# SONG SELECTOR
# ============================================================

song_select_frame = tk.Frame(
    window
)

song_select_frame.pack(
    pady=5
)


tk.Label(
    song_select_frame,
    text="Song:"
).pack(
    side=tk.LEFT
)


if os.path.exists(
    SONG_FOLDER
):

    songs = sorted(
        [
            filename
            for filename
            in os.listdir(
                SONG_FOLDER
            )
            if filename.lower().endswith(
                ".mp3"
            )
        ]
    )

else:

    songs = []


selected_song = tk.StringVar(
    window
)


if songs:

    selected_song.set(
        songs[0]
    )

else:

    selected_song.set(
        "No MP3 files found"
    )


song_menu = tk.OptionMenu(
    song_select_frame,
    selected_song,
    *songs
)

song_menu.pack(
    side=tk.LEFT,
    padx=10
)


# ============================================================
# PLAY CONTROLS
# ============================================================

control_frame = tk.Frame(
    window
)

control_frame.pack(
    pady=5
)


tk.Button(
    control_frame,
    text="▶ Play",
    command=play_song,
    width=15
).pack(
    side=tk.LEFT,
    padx=3
)


tk.Button(
    control_frame,
    text="⏸ Pause",
    command=pause_song,
    width=15
).pack(
    side=tk.LEFT,
    padx=3
)


tk.Button(
    control_frame,
    text="▶ Resume",
    command=resume_song,
    width=15
).pack(
    side=tk.LEFT,
    padx=3
)


# ============================================================
# AI BUTTON
# ============================================================

analyze_button = tk.Button(
    window,
    text="🤖 ANALYZE CHORDS WITH AI",
    command=start_ai_analysis,
    width=30,
    height=2,
    font=(
        "Arial",
        12,
        "bold"
    )
)

analyze_button.pack(
    pady=10
)


# ============================================================
# SONG LABEL
# ============================================================

song_label = tk.Label(
    window,
    text=f"Song: {selected_song.get()}",
    font=(
        "Arial",
        12
    )
)

song_label.pack()


# ============================================================
# TIMER
# ============================================================

timer_label = tk.Label(
    window,
    text="0.00 sec",
    font=(
        "Arial",
        14
    )
)

timer_label.pack(
    pady=5
)


# ============================================================
# AI STATUS
# ============================================================

ai_accuracy_label = tk.Label(
    window,
    text="AI Prediction Segments: ---",
    font=(
        "Arial",
        11,
        "bold"
    )
)

ai_accuracy_label.pack(
    pady=3
)


# ============================================================
# CURRENT CHORD
# ============================================================

current_label = tk.Label(
    window,
    text="Select a song and press Analyze",
    font=(
        "Consolas",
        16
    )
)

current_label.pack(
    pady=10
)


# ============================================================
# AI TIMELINE
# ============================================================

tk.Label(
    window,
    text="AI Chord Timeline",
    font=(
        "Arial",
        15,
        "bold"
    )
).pack(
    pady=5
)


timeline_frame = tk.Frame(
    window
)

timeline_frame.pack(
    fill=tk.BOTH,
    expand=True,
    padx=15,
    pady=5
)


columns = (
    "Start",
    "End",
    "Chord",
    "Duration",
    "Confidence"
)


ai_tree = ttk.Treeview(
    timeline_frame,
    columns=columns,
    show="headings",
    height=12
)


ai_tree.heading(
    "Start",
    text="Start (sec)"
)

ai_tree.heading(
    "End",
    text="End (sec)"
)

ai_tree.heading(
    "Chord",
    text="Chord"
)

ai_tree.heading(
    "Duration",
    text="Duration"
)

ai_tree.heading(
    "Confidence",
    text="Confidence"
)


ai_tree.column(
    "Start",
    width=100,
    anchor=tk.CENTER
)

ai_tree.column(
    "End",
    width=100,
    anchor=tk.CENTER
)

ai_tree.column(
    "Chord",
    width=120,
    anchor=tk.CENTER
)

ai_tree.column(
    "Duration",
    width=100,
    anchor=tk.CENTER
)

ai_tree.column(
    "Confidence",
    width=120,
    anchor=tk.CENTER
)


scrollbar = ttk.Scrollbar(
    timeline_frame,
    orient=tk.VERTICAL,
    command=ai_tree.yview
)

ai_tree.configure(
    yscrollcommand=scrollbar.set
)


ai_tree.pack(
    side=tk.LEFT,
    fill=tk.BOTH,
    expand=True
)

scrollbar.pack(
    side=tk.RIGHT,
    fill=tk.Y
)


ai_tree.bind(
    "<Double-1>",
    ai_segment_selected
)


# ============================================================
# CAPO
# ============================================================

capo_frame = tk.Frame(
    window
)

capo_frame.pack(
    pady=5
)


tk.Label(
    capo_frame,
    text="Capo:"
).pack(
    side=tk.LEFT
)


capo_options = [
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8
]


capo_var = tk.IntVar(
    value=0
)


capo_menu = tk.OptionMenu(
    capo_frame,
    capo_var,
    *capo_options,
    command=capo_changed
)

capo_menu.pack(
    side=tk.LEFT
)


# ============================================================
# MANUAL ANNOTATION CONTROLS
# ============================================================

manual_frame = tk.Frame(
    window
)

manual_frame.pack(
    pady=5
)


tk.Button(
    manual_frame,
    text="↩ Undo",
    command=undo_annotation,
    width=12
).pack(
    side=tk.LEFT,
    padx=3
)


tk.Button(
    manual_frame,
    text="⏭ Skip",
    command=skip_chord,
    width=12
).pack(
    side=tk.LEFT,
    padx=3
)


tk.Button(
    manual_frame,
    text="💾 Save Manual CSV",
    command=save_csv,
    width=18
).pack(
    side=tk.LEFT,
    padx=3
)


# ============================================================
# PREVIOUS / CURRENT / NEXT
# ============================================================

sequence_label = tk.Label(
    window,
    text=(
        "Previous: ---\n"
        "Current:  ---\n"
        "Next:     ---"
    ),
    font=(
        "Consolas",
        11
    )
)

sequence_label.pack(
    pady=5
)


# ============================================================
# STATUS
# ============================================================

status_label = tk.Label(
    window,
    text="Ready",
    font=(
        "Arial",
        10
    )
)

status_label.pack(
    pady=5
)


# ============================================================
# KEYBOARD
# ============================================================

window.bind_all(
    "<space>",
    next_line
)


# ============================================================
# START TIMER
# ============================================================

update_timer()


# ============================================================
# START APPLICATION
# ============================================================

window.mainloop()