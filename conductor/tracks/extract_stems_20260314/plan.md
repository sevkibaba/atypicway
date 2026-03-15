# Implementation Plan: Stem Extraction (extract_stems_20260314)

## Phase 1: Project Scaffolding and Environment Setup [checkpoint: 41b015e]

- [x] **Task: Initialize Python Project** (129fdbf)
    - [x] Create `pyproject.toml` and configure dependencies (e.g., `librosa`, `torch`, `demucs`).
    - [x] Set up a virtual environment and verify installations.
- [x] **Task: Basic CLI Structure** (2b91bfd)
    - [x] Implement a minimal CLI using `argparse` or `click`.
    - [x] Define the `extract` command with a placeholder for extraction logic.
- [x] **Task: Conductor - User Manual Verification 'Phase 1: Project Scaffolding and Environment Setup' (Protocol in workflow.md)** (41b015e)

## Phase 2: Core Extraction and Musical Intelligence Logic Implementation [checkpoint: 09c4c35]

- [x] **Task: Implement Audio Loading** (9451fc7)
    - [x] Write tests for audio file validation and loading (Red Phase).
    - [x] Implement robust loading logic for WAV, MP3, and FLAC (Green Phase).
- [x] **Task: BPM and Musical Key Detection** (6aaf004)
    - [x] Write tests for BPM and musical key detection (Red Phase).
    - [x] Integrate `librosa` for BPM and key detection (Green Phase).
- [x] **Task: Arrangement and Structure Analysis** (c44615d)
    - [x] Write tests to verify the identification of musical sections (e.g., verse, chorus) (Red Phase).
    - [x] Implement structural change detection using `librosa.segment.agglomerative` (Green Phase).
- [x] **Task: Integrate Source Separation Model** (9ed21b3)
    - [x] Write a test to verify the existence and availability of the separation model (e.g., Demucs) (Red Phase).
    - [x] Implement the integration and inference logic, ensuring local execution and optimization for macOS (Green Phase).
- [x] **Task: Implement Stem Saving and Output Management** (60a1ad1)
    - [x] Write tests to verify the directory structure and metadata saving for stems and analysis (Red Phase).
    - [x] Implement the logic to save stems and a metadata JSON file in the output folder (Green Phase).
- [x] **Task: Conductor - User Manual Verification 'Phase 2: Core Extraction and Musical Intelligence Logic Implementation' (Protocol in workflow.md)** (09c4c35)

## Phase 3: Final Verification and Integration [checkpoint: 03e759f]

- [x] **Task: End-to-End Extraction Flow Verification** (ed67a86)
    - [x] Create a comprehensive integration test that runs the full CLI command on a sample reference track.
    - [x] Verify the quality and correctness of all 6 extracted stems.
- [x] **Task: Refactor and Optimize Performance** (cb53ccf)
    - [x] Review extraction logic and optimize for inference speed on Apple Silicon.
    - [x] Refactor code for better maintainability and clarity.
    - [x] Implement Docker support and local model storage.
- [x] **Task: Conductor - User Manual Verification 'Phase 3: Final Verification and Integration' (Protocol in workflow.md)** (03e759f)
