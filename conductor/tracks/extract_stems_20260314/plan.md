# Implementation Plan: Stem Extraction (extract_stems_20260314)

## Phase 1: Project Scaffolding and Environment Setup [checkpoint: 41b015e]

- [x] **Task: Initialize Python Project** (129fdbf)
    - [x] Create `pyproject.toml` and configure dependencies (e.g., `librosa`, `torch`, `demucs`).
    - [x] Set up a virtual environment and verify installations.
- [x] **Task: Basic CLI Structure** (2b91bfd)
    - [x] Implement a minimal CLI using `argparse` or `click`.
    - [x] Define the `extract` command with a placeholder for extraction logic.
- [x] **Task: Conductor - User Manual Verification 'Phase 1: Project Scaffolding and Environment Setup' (Protocol in workflow.md)** (41b015e)

## Phase 2: Core Extraction and Musical Intelligence Logic Implementation

- [x] **Task: Implement Audio Loading** (9451fc7)
    - [x] Write tests for audio file validation and loading (Red Phase).
    - [x] Implement robust loading logic for WAV, MP3, and FLAC (Green Phase).
- [ ] **Task: BPM and Musical Key Detection**
    - [ ] Write tests for BPM and musical key detection (Red Phase).
    - [ ] Integrate `madmom` or `essentia` for high-precision beat and key detection (Green Phase).
- [ ] **Task: Arrangement and Structure Analysis**
    - [ ] Write tests to verify the identification of musical sections (e.g., verse, chorus) (Red Phase).
    - [ ] Implement structural change detection using `scikit-learn` and clustering of spectral features (Green Phase).
- [ ] **Task: Integrate Source Separation Model**
    - [ ] Write a test to verify the existence and availability of the separation model (e.g., Demucs) (Red Phase).
    - [ ] Implement the integration and inference logic, ensuring local execution and optimization for macOS (Green Phase).
- [ ] **Task: Implement Stem Saving and Output Management**
    - [ ] Write tests to verify the directory structure and metadata saving for stems and analysis (Red Phase).
    - [ ] Implement the logic to save stems and a metadata JSON file in the output folder (Green Phase).
- [ ] **Task: Conductor - User Manual Verification 'Phase 2: Core Extraction and Musical Intelligence Logic Implementation' (Protocol in workflow.md)**

## Phase 3: Final Verification and Integration

- [ ] **Task: End-to-End Extraction Flow Verification**
    - [ ] Create a comprehensive integration test that runs the full CLI command on a sample reference track.
    - [ ] Verify the quality and correctness of all 4 extracted stems.
- [ ] **Task: Refactor and Optimize Performance**
    - [ ] Review extraction logic and optimize for inference speed on Apple Silicon.
    - [ ] Refactor code for better maintainability and clarity.
- [ ] **Task: Conductor - User Manual Verification 'Phase 3: Final Verification and Integration' (Protocol in workflow.md)**
