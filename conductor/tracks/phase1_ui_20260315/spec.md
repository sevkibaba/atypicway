# Specification: Core Workflow (Phase I) UI Implementation

## Overview
This track will introduce a comprehensive User Interface (UI) to encapsulate the Phase I workflow of the AI Music Creation Studio. Moving beyond CLI operations, the app will offer a left-to-right flow where the user can upload a track, optionally separate it into stems, interactively generate additional variations, and extend the selected stems. The UI will feature dynamic model selection and parameter adjustment, iterative generation, and audio file management.

## Functional Requirements
1. **Interactive Workflow UI (Left-to-Right Flow)**:
   - Build a graphical UI reflecting a clear left-to-right processing pipeline. Users must be able to navigate and jump between workflow steps.
2. **Step 1: Track Loading & Stem Separation**:
   - UI to upload/select a reference audio track.
   - Optional stem separation using Demucs.
   - Display a list of resulting stems with audio playback.
3. **Step 2: Stem Generation & Iteration (Model Selection)**:
   - The user can select specific stems from Step 1.
   - **Model Selection & Dynamic Parameters**: Provide a dropdown to select the generation model (e.g., AudioCraft/MusicGen, Stable Audio, Riffusion). The UI parameters (like prompt, duration, guidance scale) must dynamically update based on the chosen model.
   - Iterative generation: The user can adjust parameters and regenerate multiple times, building a library of options.
4. **Step 3: Stem Extension (Model Selection)**:
   - The user selects preferred newly generated stems or original stems.
   - **Model Selection & Dynamic Parameters**: Provide a dropdown to select the extension model (e.g., VampNet). The UI parameters must dynamically update based on the chosen model.
   - A dedicated action to extend the selected stems into full-length track sections or complete songs.
5. **File Management**:
   - Provide an explicit delete option for all audio items presented in the UI at any step to manage storage and clear unwanted files.

## Non-Functional Requirements
- **Local Execution**: All UI components and AI model processing must run entirely locally.
- **User Experience**: The UI must be intuitive, stateful, dynamically responsive to model choices, and provide seamless audio playback.

## Out of Scope
- Arrangement & Organization timeline/canvas (deferred).
- Full Mixdown & Export functionality (deferred to Phase III).
- Phase II stylization and fine-tuning features.