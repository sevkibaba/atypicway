# AI Music Creation Studio (AtypicWay)

## Overview
The goal of this repository is to build a locally running application designed to streamline and enhance the electronic music creation process. The primary focus is to allow users to draw inspiration from an existing reference track and organically build a full electronic music arrangement using state-of-the-art local AI audio models. By focusing specifically on electronic genres, the tool can better ensure cohesive, rhythmic, and stylistically accurate results.

## Core Workflow (Phase I)
1. **Reference Input:** The user provides an initial audio track to act as the seed of inspiration.
2. **Stem Generation:** Utilizing **VampNet**, the application separates or generates a user-defined number of stems (e.g., drums, bass, synths, vocals).
3. **Sample Creation:** The app generates complementary samples and loops using a suite of local AI models, including:
   - **AudioCraft** (MusicGen)
   - **Stable Audio**
   - **Riffusion**
4. **Automatic Time-Warping & Quantization:** AI outputs can sometimes drift offbeat. The app utilizes simple transient detection and time-stretching features to ensure generated loops sit perfectly on the beat grid.
5. **Arrangement & Organization:** The user arranges the newly generated samples alongside the original ideas and curates them into a dedicated stem folder.
6. **Stem Extension:** Using VampNet's generative capabilities, the curated stems are seamlessly extended to build full-length track sections or complete songs.
7. **Export & Mixdown:** The final extended stems are recorded and exported into a designated output folder, allowing the user to import them into a DAW (Ableton, Logic, FL Studio, etc.) for final mixing and mastering.

## Phase II: Stylization & Fine-Tuning
- **Custom Model Training:** Introduce a fine-tuning pipeline where users can stylize the generative models using their own audio library. This will allow the AI to output samples in a highly specific, personalized genre or sonic texture.

## Phase III: AI Mix & Master
- **Stem Folder Processing:** Provide the system with a designated folder containing your final curated stems.
- **Multi-Render Output:** The app automatically processes, mixes, and masters the tracks to generate 5 distinct, high-quality electronic audio renders (e.g., Tech House Club Master, Warm Analog Synth, Minimal Techno, Dynamic EDM, and Radio Ready). This gives the user immediate, diverse sonic perspectives of the finished song tailored for electronic genres.

---

## Pipelines & Flows

### **Go With The Flow**
A background-capable pipeline to quickly extract stems.
- **Separates** any track into 6 stems.
- **Background Support:** Run it and walk away.
- **Test Mode:** Processes only the first 15 seconds.
- **Usage:** `atypicway go-with-the-flow <track_path> [--test] [--background]`
- [Full Documentation](docs/go-with-the-flow.md)

---

## Additional Ideas & Professional Enhancements

*Here are some extra ideas to make the tool feel more professional and musical, as requested. Feel free to review and incorporate these into the roadmap:*

### 1. Musical Intelligence
* **BPM & Key Detection / Syncing:** Automatically detect the tempo and key of the user's reference track. Pass this metadata as constraints to AudioCraft/Stable Audio so that all generated samples automatically fit the grid and are in tune with each other.
* **Scale / Chord Progression Awareness:** Allow the user to define a chord progression, guiding the models to generate melodies or basslines that follow a specific harmonic structure rather than static loops.

### 2. Workflow & Flexibility
* **Audio-to-MIDI Extraction:** Convert generated stems (especially bass, chords, and melody) into standard MIDI files. This gives the user ultimate flexibility to swap out AI-generated sounds for their favorite VST synthesizers in their DAW.
* **Variation & Fills Generation:** Add a distinct feature to generate "B-sections," drum fills, or breakdown transitions based on the primary loop, making the final arrangement sound arranged rather than copied-and-pasted.

### 3. Audio Processing
* **Timbre Transfer:** Allow users to apply the sonic characteristics (EQ, texture, reverb) of the reference track directly onto the newly generated stems.

### 4. Integration
* **DAW Integration (Drag-and-Drop / VST):** Instead of just moving folders, allow dragging and dropping rendered stems directly from the app interface into a DAW. In the future, this entire app could be packaged as a local VST3/AU plugin.


atypicway go-with-the-flow "/Users/sevki/Documents/repos/agents/atypicway/input/chef/Sophiya - CHIEF O' KIEF.mp3"
