# AtypicWay Quickstart Guide

Follow these steps to set up and run the AtypicWay AI Music Creation Studio.

## 1. Prerequisites
- **Python 3.11 or higher**
- **Virtual Environment Tool** (e.g., `venv`)
- **FFmpeg** (Required for audio processing)

## 2. Installation & Setup

1.  **Clone the repository** (if you haven't already).
2.  **Create a virtual environment:**
    ```bash
    python -m venv .venv
    ```
3.  **Activate the virtual environment:**
    - **macOS/Linux:** `source .venv/bin/activate`
    - **Windows:** `.venv\Scripts\activate`
4.  **Install dependencies:**
    ```bash
    pip install .
    ```
    *Note: This will install Gradio, Demucs, Librosa, and other required AI/Audio libraries.*

## 3. Launching the App

To start the Gradio UI, run the following command from the project root:

```bash
python -c "from atypicway.ui import create_ui; create_ui().launch()"
```

Once running, the terminal will provide a local URL (usually `http://127.0.0.1:7860`). Open this in your browser.

## 4. Using the Studio (Phase I Workflow)

### Step 1: Reference & Separation
1.  **Upload a Track:** Drag and drop an audio file (WAV, MP3, etc.) into the **Reference Track** box.
2.  **Adjust Settings:** Use the **Stem Segment Length** slider to define how many bars each extracted part should be.
3.  **Separate:** Click **Separate Stems**. The app will:
    - Analyze the BPM and musical Key.
    - Separate the track into 6 stems (Drums, Bass, Vocals, etc.).
    - Split each stem into musical parts based on your bar setting.
4.  **Investigate:** Expand the accordions (e.g., "Drums") to play the full stem or individual parts.

### Step 2: Session Management
- **Automatic Saving:** Every track you upload is saved as a session in the `input/` and `output/` folders.
- **Switching Sessions:** Use the **Active Sessions** list in the left sidebar to jump back to previously processed tracks. The UI will restore all stems and analysis instantly.

### Step 3: Generation & Extension (Upcoming)
- Use the **Stem Generation** and **Stem Extension** tabs to create new variations or extend your favorite parts into full arrangements using local AI models.

## 5. CLI Usage
You can also run separation from the command line:
```bash
atypicway extract <path_to_audio> --output output/my_track
```
Use `atypicway --help` for more options.
