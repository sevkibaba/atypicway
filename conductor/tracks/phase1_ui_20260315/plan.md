# Implementation Plan: Core Workflow (Phase I) UI Implementation

## Phase 1: UI Framework & Infrastructure Setup [checkpoint: 3f43ac6]
- [x] Task: Select and set up the UI framework (e.g., Gradio or Streamlit). 1abbc3a
- [x] Task: Create the basic left-to-right navigation layout structure. 174d47e
- [x] Task: Conductor - User Manual Verification 'Phase 1: UI Framework & Infrastructure Setup' (Protocol in workflow.md) 3f43ac6

## Phase 2: Step 1 - Track Loading & Stem Separation [checkpoint: 5dd8d1e]
- [x] Task: Implement file upload component for reference tracks. 8c3295c
- [x] Task: Wire existing Demucs separation logic to a UI action button. fd0612e
- [x] Task: Build UI to display separated stems with native audio playback controls. a14b488
- [x] Task: Implement track-specific folder structure and redundancy check. 6f6b6ec
- [x] Task: Build collapsible UI for stems and their segments. 6f6b6ec
- [x] Task: Implement session management with a left sidebar. 98ab37b
- [x] Task: Add profile placeholder to the sidebar. 98ab37b
- [x] Task: Conductor - User Manual Verification 'Phase 2: Step 1 - Track Loading & Stem Separation' (Protocol in workflow.md) 5dd8d1e

## Phase 3: Step 2 - Stem Generation & Iteration
- [ ] Task: Implement dynamic Model Selection dropdown for generation (AudioCraft, Stable Audio, etc.).
- [ ] Task: Implement dynamic parameter inputs that update based on the selected model.
- [ ] Task: Integrate local generative AI models to UI logic.
- [ ] Task: Create UI layout to append newly generated stem variations below/next to the original stems.
- [ ] Task: Conductor - User Manual Verification 'Phase 3: Step 2 - Stem Generation & Iteration' (Protocol in workflow.md)

## Phase 4: Step 3 - Stem Extension
- [ ] Task: Implement dynamic Model Selection dropdown for extension (e.g., VampNet).
- [ ] Task: Implement dynamic parameter inputs that update based on the selected extension model.
- [ ] Task: Wire the extension logic to a UI action button.
- [ ] Task: Display the final extended stems with playback.
- [ ] Task: Conductor - User Manual Verification 'Phase 4: Step 3 - Stem Extension' (Protocol in workflow.md)

## Phase 5: File Management & Cleanup
- [ ] Task: Implement UI controls (e.g., trash icons) for each audio item in the UI.
- [ ] Task: Add backend logic to safely delete files from the local filesystem and update UI state.
- [ ] Task: Conductor - User Manual Verification 'Phase 5: File Management & Cleanup' (Protocol in workflow.md)