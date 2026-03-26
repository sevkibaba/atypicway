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

For **development with hot-reloading** (auto-restarts on code changes):

```bash
gradio src/atypicway/ui.py
```

Once running, the terminal will provide a local URL (usually `http://127.0.0.1:7860`). Open this in your browser.

> **Note:** Gradio telemetry is disabled by default. No analytics data is sent to external servers.

## 4. Using the Studio

### Step 1: Reference & Separation
1.  **Upload a Track:** Drag and drop an audio file (WAV, MP3, etc.) into the **Reference** box.
2.  **Adjust Settings:** Use the **Bars/Part** slider to define how many bars each extracted part should be.
3.  **Separate:** Click **Separate**. The app will:
    - Analyze the BPM and musical Key.
    - Separate the track into 6 stems (Drums, Bass, Vocals, Guitar, Piano, Other).
    - Split each stem into musical parts based on your bar setting.
4.  **Investigate:** Expand the accordions (e.g., "Drums") to play the full stem or individual parts.

### Step 2: Session Management
- **Automatic Saving:** Every track you upload is saved as a session in the `input/` and `output/` folders.
- **Switching Sessions:** Use the **Sessions** list in the left sidebar to jump back to previously processed tracks. The UI will restore all stems and analysis instantly.
- **Deleting Sessions:** Click the **🗑️ Session** button to permanently delete a session's input and output data (with confirmation).

### Step 3: Generation
Use the **Generation** tab to create AI-powered variations of your stems:

1.  **Select References:** Pick one or more **Original Parts** and/or **Previous Variations** as input.
2.  **Choose a Model:**
    - **AudioCraft/MusicGen** — Text-prompted music generation with controls for Guidance (CFG), Temperature, Top-K, and Top-P.
    - **Stable Audio** — Text-prompted generation with negative prompts, inference steps, guidance, and seed control.
    - **Riffusion** — Spectogram-based generation with negative prompts, inference steps, guidance, and seed control.
3.  **Write a Prompt:** Describe the variation you want (e.g., "funky slap bass with a groove").
4.  **Generate:** Click **Generate**. Variations appear in the right panel, grouped by stem.
5.  **Manage Results:** Play back any variation and delete (🗑️) the ones you don't need.

### Step 4: Extension
Use the **Extension** tab to extend stems and variations into longer arrangements:

1.  **Select References:** Pick **Original Stems** and/or **Generated Variations** as input.
2.  **Model:** Currently supports **VampNet**.
3.  **Extension Prompt:** Describe how to transform or add elements to the extension.
4.  **Configure Parameters:**
    - **Masking** — Controls how much of the original audio is masked (0 = none, 1 = full).
    - **Temperature** — Higher values = more creative / less predictable output.
    - **Multiplier (Length)** — How many times longer the output should be (e.g., 2× = double length).
    - **Periodic Prompting** — Frequency of prompt repetition for coherence over long extensions.
    - **Typical Filtering** — Checkbox for enabling typical sampling (recommended on).
5.  **Extend:** Click **Extend**. Extended stems appear in the right panel, grouped by stem type.
6.  **Manage Results:** Play back and delete (🗑️) extensions as needed.

## 5. CLI Usage
You can also run separation from the command line:
```bash
atypicway extract <path_to_audio> --output output/my_track
```
Use `atypicway --help` for more options.
