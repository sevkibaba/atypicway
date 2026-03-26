# Go With The Flow (Pipeline)

`go-with-the-flow` is a high-level pipeline designed to quickly separate a reference track and generate similar sample variations for all stems excluding vocals.

## Overview
This flow automates the following steps:
1.  **Reference Processing:** If in test mode, it cuts the first 15 seconds of the track to save processing time.
2.  **Stem Separation:** Uses the `htdemucs_6s` model to extract Drums, Bass, Other, Vocals, Guitar, and Piano.
3.  **Organization:** All results are recorded in a folder under the `results` directory.

## Usage

### Command Line
You can run the flow directly from the terminal (if `atypicway` is installed in your Pip environment):

```bash
atypicway go-with-the-flow <path_to_track>
```

#### Options:
- `--output` or `-o`: Specify a different results folder (default: `results`).
- `--test`: Only process the first 15 seconds of the track.
- `--background` or `-b`: Run the process as a background task. It will return a PID immediately.

### Examples

**Standard Run:**
```bash
atypicway go-with-the-flow input/my_song.wav
```

**Test Mode (Quick Peek):**
```bash
atypicway go-with-the-flow input/my_song.wav --test
```

**Background Run:**
```bash
atypicway go-with-the-flow input/my_song.wav --background
```

## Results Structure
Each run creates a unique folder: `results/<track_name>_<id>/`
- `stems/`: Contains the separated stems from the reference properly named (`drums.wav`, `bass.wav`, etc.).
- `input_15s.wav`: (If in test mode) The 15-second snippet used.
