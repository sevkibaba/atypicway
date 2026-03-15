# Track extract_stems_20260314 Specification: Stem Extraction

## Overview
The goal of this track is to implement the core functionality for extracting stems (drums, bass, vocals, other) from a reference audio track using a state-of-the-art source separation model (e.g., Demucs or Spleeter) optimized for local execution on macOS (M-Series).

## User Stories
- **Stem Extraction:** As a producer, I want to provide a reference track and receive separate audio files for its constituent parts (stems).
- **CLI Interaction:** As a user, I want to initiate the extraction process via a simple CLI command.

## Functional Requirements
- **Audio Loading:** Support for common audio formats (WAV, MP3, FLAC).
- **Source Separation:** Integrate a local AI model to separate audio into 4 stems: drums, bass, vocals, and other.
- **Musical Intelligence (Detection):**
    - Automatically detect the BPM of the reference track.
    - Identify the musical key (tonic and scale).
    - Analyze the track's structure to identify 10-15 key sections (arrangement analysis).
- **Output Management:** Save extracted stems and detected metadata to a structured directory (e.g., `output/<track_name>/stems/`).
- **Progress Reporting:** Provide real-time feedback in the CLI during the extraction and analysis process.

## Technical Constraints
- **Local Execution:** No cloud APIs; models must run locally.
- **macOS Optimization:** Utilize CoreML or MPS (Metal Performance Shaders) for accelerated inference on Apple Silicon.
- **Python-Based:** The core extraction logic will be implemented in Python.

## Success Criteria
- [ ] Successfully separate a 30-second reference track into 4 distinct, high-quality stems.
- [ ] Stems are saved correctly in the specified output directory.
- [ ] CLI command is intuitive and provides clear progress updates.
- [ ] Automated tests verify the end-to-end extraction flow.
