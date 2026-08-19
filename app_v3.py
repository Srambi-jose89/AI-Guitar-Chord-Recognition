# ============================================================
# AI CHORD RECOGNITION PROJECT
# Manual Chord Annotation Tool - app_v3.py
#
# Features:
#   - Select MP3 songs
#   - Read matching chord TXT files
#   - Ignore lyric/section lines
#   - Extract individual chords
#   - Supports major/minor/7/sus/etc.
#   - Supports slash chords (E/G#, Bm7/E)
#   - Supports power chords (A5, B5, F#5)
#   - Supports capo frets 0-8
#   - Calculates actual sounding chord after capo
#   - Supports chord-line repetitions such as x2 / x3
#   - Spacebar records chord-change timestamp
#   - Previous / Current / Next chord display
#   - Undo last annotation
#   - Skip incorrect/unheard chord
#   - Save annotations to CSV
# ============================================================

import tkinter as tk
import pygame
import os
import re
import csv


# ============================================================
# 1. INITIAL SETUP
# ============================================================

pygame.init()
pygame.mixer.init()

SONG_FOLDER = "songs"
CHORD_FOLDER = "raw_chords"
OUTPUT_FOLDER = "output"

# Create output folder automatically if missing
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Annotation state
current_line = 0
annotations = []
last_time = 0

chord_lines = []
song = ""


# ============================================================
# 2. MUSICAL NOTE / CAPO TRANSPOSITION
# ============================================================

# We use sharps as the standard output representation.
NOTE_NAMES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

# Both sharp and flat spellings are accepted as input.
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


def transpose_note(note, capo):
    """
    Transpose one musical note upward by the capo fret.

    Example:
        A + capo 2 -> B
        F# + capo 1 -> G
    """

    if note not in NOTE_TO_NUMBER:
        return note

    original_number = NOTE_TO_NUMBER[note]

    new_number = (original_number + capo) % 12

    return NOTE_NAMES[new_number]


def transpose_chord(chord, capo):
    """
    Transpose a complete chord.

    Supports:
        A
        F#m
        E7
        Asus2
        A5
        E/G#
        Bm7/E

    Example:
        capo 2:
            A     -> B
            F#m   -> G#m
            A5    -> B5
            E/G#  -> F#/A#
    """

    if capo == 0:
        return chord

    # --------------------------------------------------------
    # Slash chord
    # Example: E/G#
    # --------------------------------------------------------

    if "/" in chord:

        main_chord, bass_note = chord.split("/", 1)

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

            new_root = transpose_note(root, capo)

            if bass_match:

                new_bass = transpose_note(
                    bass_match.group(1),
                    capo
                )

                return f"{new_root}{suffix}/{new_bass}"

            return f"{new_root}{suffix}"

    # --------------------------------------------------------
    # Normal chord
    # --------------------------------------------------------

    match = re.match(
        r'^([A-G][#b]?)(.*)$',
        chord
    )

    if not match:
        return chord

    root = match.group(1)
    suffix = match.group(2)

    new_root = transpose_note(root, capo)

    return new_root + suffix


# ============================================================
# 3. CHORD REGEX
# ============================================================

# Supports common chords such as:
#
# A
# Am
# A7
# Am7
# Amaj7
# Asus2
# Asus4
# Adim
# Aaug
# Aadd9
# A5
#
# Slash chords:
# E/G#
# C#/E#
# Bm7/E
#
# Power chords:
# A5
# B5
# F#5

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
# 4. LOAD AND PARSE CHORD FILE
# ============================================================

def load_song(song_name):
    """
    Load the TXT file matching the selected MP3.

    Example:

        songs/
            001_song.mp3

        raw_chords/
            001_song.txt

    The parser attempts to:
        - ignore [Verse], [Chorus], etc.
        - ignore lyric lines
        - extract chord lines
        - split each line into individual chords
        - expand x2 / x3 repetitions
    """

    global chord_lines
    global current_line
    global annotations
    global last_time

    txt_name = os.path.splitext(song_name)[0] + ".txt"

    txt_path = os.path.join(
        CHORD_FOLDER,
        txt_name
    )

    if not os.path.exists(txt_path):

        current_label.config(
            text="❌ Matching chord TXT file not found."
        )

        return False

    with open(
        txt_path,
        "r",
        encoding="utf-8"
    ) as file:

        all_lines = file.readlines()

    # Reset old data
    chord_lines = []
    annotations = []
    current_line = 0
    last_time = 0


    # --------------------------------------------------------
    # Examine every line
    # --------------------------------------------------------

    for original_line in all_lines:

        line = original_line.strip()

        # Ignore blank lines
        if not line:
            continue

        # Ignore section headings:
        # [Verse]
        # [Chorus]
        # [Bridge]
        # etc.
        if line.startswith("[") and line.endswith("]"):
            continue


        # ----------------------------------------------------
        # Detect repetition BEFORE removing x2
        #
        # Example:
        # F#m C#m E B Asus2 x2
        #
        # becomes:
        #
        # F#m C#m E B Asus2
        # F#m C#m E B Asus2
        # ----------------------------------------------------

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

            # Remove x2/x3 from line
            line = line[
                :repeat_match.start()
            ].strip()


        # ----------------------------------------------------
        # Remove brackets around chords
        #
        # Example:
        # (A) -> A
        # ----------------------------------------------------

        line = line.replace("(", "")
        line = line.replace(")", "")


        # ----------------------------------------------------
        # Find possible chords
        # ----------------------------------------------------

        matches = CHORD_PATTERN.findall(line)

        if not matches:
            continue


        # ----------------------------------------------------
        # Determine whether this is really a chord line.
        #
        # We remove all detected chords.
        #
        # Example:
        #
        # "F#m     C#m"
        #
        # becomes almost empty -> chord line.
        #
        # "I can be tough, I can be strong"
        #
        # leaves lots of text -> lyric line.
        # ----------------------------------------------------

        remaining = line

        for chord in matches:

            remaining = remaining.replace(
                chord,
                "",
                1
            )

        # Remove common chord-sheet separators.
        remaining = re.sub(
            r'[\s|,\-]+',
            '',
            remaining
        )


        # If almost nothing remains,
        # treat this as a chord line.
        if len(remaining) <= 2:

            for _ in range(repeat_count):

                chord_lines.extend(matches)


    # --------------------------------------------------------
    # Debug output
    # --------------------------------------------------------

    print("\n==============================")
    print("SONG:", song_name)
    print("Total chords:", len(chord_lines))
    print("First 20 chords:")
    print(chord_lines[:20])
    print("==============================\n")


    if not chord_lines:

        current_label.config(
            text="❌ No valid chord lines found."
        )

        return False


    # Display first chord
    update_current_chord_display()

    return True


# ============================================================
# 5. DISPLAY CURRENT CHORD
# ============================================================

def update_current_chord_display():
    """
    Update:
        - current chord number
        - chord shape
        - sounding chord
        - Previous / Current / Next
    """

    if not chord_lines:
        return

    if current_line >= len(chord_lines):

        current_label.config(
            text="✅ Song Finished - Save CSV"
        )

        update_sequence_display()

        return


    shape = chord_lines[current_line]

    capo = capo_var.get()

    sounding = transpose_chord(
        shape,
        capo
    )

    current_label.config(
        text=(
            f"Chord {current_line + 1}/{len(chord_lines)}\n"
            f"Shape: {shape}\n"
            f"Sounding: {sounding}"
        )
    )

    update_sequence_display()


# ============================================================
# 6. PREVIOUS / CURRENT / NEXT DISPLAY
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


    if current_line >= len(chord_lines):

        previous = (
            chord_lines[-1]
            if chord_lines
            else "---"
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
        chord_lines[current_line - 1]
        if current_line > 0
        else "---"
    )

    current = chord_lines[current_line]

    next_chord = (
        chord_lines[current_line + 1]
        if current_line + 1 < len(chord_lines)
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
# 7. PLAY AUDIO
# ============================================================

def play_song():

    global song
    global last_time

    if not songs:
        return

    song = selected_song.get()

    # Load matching chord file first
    success = load_song(song)

    if not success:
        return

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
            "❌ Audio error:",
            error
        )


# ============================================================
# 8. PAUSE / RESUME
# ============================================================

def pause_song():

    pygame.mixer.music.pause()


def resume_song():

    pygame.mixer.music.unpause()


# ============================================================
# 9. ANNOTATE CURRENT CHORD
# ============================================================

def next_line(event=None):
    """
    SPACEBAR calls this function.

    The current audio position becomes the END time
    of the current chord.

    Example:

        previous boundary = 5.20
        SPACE pressed      = 7.80

        CSV:
        5.20, 7.80, F#m
    """

    global current_line
    global last_time


    if not chord_lines:
        return


    if current_line >= len(chord_lines):
        return


    current_time = (
        pygame.mixer.music.get_pos()
        / 1000
    )


    # Prevent invalid negative timestamps
    if current_time < 0:
        return


    shape = chord_lines[current_line]

    capo = capo_var.get()

    sounding = transpose_chord(
        shape,
        capo
    )


    annotations.append([
        round(last_time, 2),
        round(current_time, 2),
        shape,
        sounding,
        capo
    ])


    last_time = current_time

    current_line += 1


    # Update GUI
    update_current_chord_display()


# ============================================================
# 10. UNDO LAST ANNOTATION
# ============================================================

def undo_annotation():
    """
    Removes the most recently recorded annotation
    and returns to that chord.
    """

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
# 11. SKIP CURRENT CHORD
# ============================================================

def skip_chord():
    """
    Move to the next chord WITHOUT adding the
    current chord to the CSV.

    Use this only when the raw chord sheet contains
    a chord that is NOT actually heard in the audio.
    """

    global current_line


    if not chord_lines:
        return


    if current_line >= len(chord_lines):
        return


    print(
        "Skipped chord:",
        chord_lines[current_line]
    )


    current_line += 1


    update_current_chord_display()


# ============================================================
# 12. CAPO CHANGE
# ============================================================

def capo_changed(*args):
    """
    Refresh sounding chord whenever capo changes.
    """

    update_current_chord_display()


# ============================================================
# 13. SAVE CSV
# ============================================================

def save_csv():

    if not annotations:

        print(
            "⚠️ No annotations to save."
        )

        return


    if not song:

        print(
            "⚠️ No song selected."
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


            # CSV column names
            writer.writerow([
                "Start_Time",
                "End_Time",
                "Chord_Shape",
                "Sounding_Chord",
                "Capo"
            ])


            writer.writerows(
                annotations
            )


        print(
            f"✅ CSV Saved: {output_path}"
        )


        status_label.config(
            text=f"✅ Saved: {csv_name}"
        )


    except PermissionError:

        message = (
            "❌ Cannot save CSV. "
            "Close it in Excel and try again."
        )

        print(message)

        status_label.config(
            text=message
        )


# ============================================================
# 14. TIMER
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
# 15. GUI
# ============================================================

window = tk.Tk()

window.title(
    "AI Chord Annotation Tool"
)

window.geometry(
    "850x650"
)


# ------------------------------------------------------------
# SONG LIST
# ------------------------------------------------------------

if os.path.exists(SONG_FOLDER):

    songs = sorted([
        filename
        for filename in os.listdir(SONG_FOLDER)
        if filename.lower().endswith(".mp3")
    ])

else:

    songs = []


selected_song = tk.StringVar(window)


if songs:

    selected_song.set(
        songs[0]
    )

else:

    selected_song.set(
        "No MP3 files found"
    )


song_menu = tk.OptionMenu(
    window,
    selected_song,
    *songs
)

song_menu.pack(
    pady=10
)


# ------------------------------------------------------------
# TITLE
# ------------------------------------------------------------

tk.Label(
    window,
    text="AI Chord Annotation Tool",
    font=("Arial", 20, "bold")
).pack(
    pady=8
)


# ------------------------------------------------------------
# CAPO SELECTOR
# ------------------------------------------------------------

capo_frame = tk.Frame(
    window
)

capo_frame.pack(
    pady=5
)


tk.Label(
    capo_frame,
    text="Capo / Tuning:"
).pack(
    side=tk.LEFT
)


capo_options = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

capo_var = tk.IntVar(value=0)

capo_menu = tk.OptionMenu(
    window,
    capo_var,
    *capo_options
)

capo_menu.pack(
    side=tk.LEFT,
    padx=5
)


tk.Label(
    capo_frame,
    text="-1 = ½ Step Down | 0 = No Capo | 1-8 = Capo fret"
).pack(
    side=tk.LEFT
)


# ------------------------------------------------------------
# SONG NAME
# ------------------------------------------------------------

song_label = tk.Label(
    window,
    text=f"Song: {selected_song.get()}",
    font=("Arial", 12)
)

song_label.pack()


# ------------------------------------------------------------
# TIMER
# ------------------------------------------------------------

timer_label = tk.Label(
    window,
    text="0.00 sec",
    font=("Arial", 14),
    fg="red"
)

timer_label.pack(
    pady=5
)


# ------------------------------------------------------------
# PLAY BUTTON
# ------------------------------------------------------------

tk.Button(
    window,
    text="▶ Play / Restart",
    command=play_song,
    width=18
).pack(
    pady=3
)


# ------------------------------------------------------------
# CURRENT CHORD
# ------------------------------------------------------------

current_label = tk.Label(
    window,
    text="Select a song and press Play",
    font=("Consolas", 18),
    fg="blue"
)

current_label.pack(
    pady=15
)


# ------------------------------------------------------------
# PREVIOUS / CURRENT / NEXT
# ------------------------------------------------------------

sequence_label = tk.Label(
    window,
    text=(
        "Previous: ---\n"
        "Current:  ---\n"
        "Next:     ---"
    ),
    font=("Consolas", 13)
)

sequence_label.pack(
    pady=8
)


# ------------------------------------------------------------
# AUDIO CONTROLS
# ------------------------------------------------------------

tk.Button(
    window,
    text="⏸ Pause",
    command=pause_song,
    width=18
).pack(
    pady=2
)


tk.Button(
    window,
    text="▶ Resume",
    command=resume_song,
    width=18
).pack(
    pady=2
)


# ------------------------------------------------------------
# ANNOTATION CONTROLS
# ------------------------------------------------------------

tk.Button(
    window,
    text="↩ Undo Last",
    command=undo_annotation,
    width=18
).pack(
    pady=3
)


tk.Button(
    window,
    text="⏭ Skip Chord",
    command=skip_chord,
    width=18
).pack(
    pady=3
)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

tk.Button(
    window,
    text="💾 Save CSV",
    command=save_csv,
    width=18
).pack(
    pady=5
)


# ------------------------------------------------------------
# STATUS
# ------------------------------------------------------------

status_label = tk.Label(
    window,
    text="SPACE = mark current chord",
    font=("Arial", 10)
)

status_label.pack(
    pady=5
)


# ============================================================
# 16. KEYBOARD CONTROLS
# ============================================================

# SPACEBAR records the current chord.
window.bind_all(
    "<space>",
    next_line
)


# ============================================================
# 17. START TIMER + APPLICATION
# ============================================================

update_timer()

window.mainloop()
