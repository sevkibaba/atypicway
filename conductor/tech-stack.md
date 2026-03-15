# Tech Stack: AI Music Creation Studio (AtypicWay)

## 1. Programming Language
- **Python:** The primary language for AI model development, inference, and CLI logic. Python's extensive ecosystem of audio processing and machine learning libraries (like PyTorch) makes it the ideal choice for this project.

## 2. Core AI & Audio Frameworks
- **PyTorch:** Used for all AI model inference and audio processing tasks.
- **AudioCraft (MusicGen/AudioGen):** Meta's open-source framework for high-quality music and sound effect generation.
- **VampNet:** For acoustic token modeling, enabling masking, editing, and continuation of existing musical tracks.
- **Demucs:** State-of-the-art stem separation for preparing reference audio.

## 3. Libraries & Dependencies
- **Torchaudio:** Standard library for audio-to-tensor operations and basic audio processing.
- **Librosa:** Primary library for feature extraction, BPM detection, and musical analysis (including key detection).
- **Scikit-learn:** For clustering and arrangement analysis (structural change detection).
- **Transformers:** HuggingFace library for handling pre-trained models and model weights.
- **Click / Typer:** For building a robust, feature-rich CLI with clear help text and argument parsing.

### Note: 2026-03-15
Switched to using librosa as the primary library for BPM and musical key detection to simplify environment setup and ensure compatibility with modern Python versions on macOS (M-Series). Specialized libraries like Madmom or Essentia are deferred unless higher precision is explicitly required.

## 4. Environment & Tooling
- **Conda / venv:** For managing local Python environments and dependencies.
- **Docker:** For containerized execution, ensuring consistent system dependencies (FFmpeg, libsndfile) and reproducible environments.
- **Git:** For version control and tracking changes.
- **FFmpeg:** Essential for high-performance audio encoding, decoding, and format conversion.

## 5. Development Standards
- **Local Sovereignty:** All models must run locally. No cloud dependencies or external AI APIs should be required for the core workflow.
- **Performance Optimization:** Prioritize GPU acceleration (CUDA / MPS) where available for AI inference and audio processing tasks.
