# Initial Concept
The AI Music Creation Studio (AtypicWay) aims to build a locally running application designed to streamline and enhance the music creation process. The primary focus is to allow users to draw inspiration from an existing reference track and organically build a full arrangement using state-of-the-art local AI audio models like VampNet and AudioCraft.

# Product Guide: AI Music Creation Studio (AtypicWay)

## Vision
The AI Music Creation Studio is a CLI-based tool designed to empower both professional producers and amateur musicians with the capabilities of state-of-the-art local AI audio models. By streamlining the music creation process, the studio enables users to generate, extend, and manipulate audio stems, samples, and loops, drawing inspiration from existing reference tracks to create full arrangements organically.

## Target Audience
- **Producers:** Professional musicians seeking efficient AI-assisted workflows to generate high-quality stems and samples.
- **Amateurs:** Hobbyist musicians who want to leverage advanced AI models to create and extend their musical ideas with ease.

## Core Value Proposition
- **Local AI Sovereignty:** All processing happens locally using powerful models like VampNet and AudioCraft, ensuring privacy and offline access.
- **Organic Arrangement:** Users can build full-length tracks by extending reference stems or generating complementary samples that sit perfectly in time and tune.
- **Seamless DAW Integration:** Generated stems are exported to dedicated folders, ready for final mixing and mastering in any major DAW (Ableton, Logic, FL Studio, etc.).

## Key Features (Priority Focus)
- **Musical Intelligence (Detection):** Automatically detect BPM, musical key, and structural arrangement (e.g., Intro, Verse, Chorus) of reference tracks. Boundaries are aligned with musical bars for precise arrangement building.
- **VampNet Stem Extension:** Utilize VampNet's generative power to separate and extend curated stems into full-length sections or complete songs.
- **Sample Generation:** Generate high-quality samples and loops using AudioCraft (MusicGen), Stable Audio, and Riffusion, tailored to the user's creative needs.
- **Granular Stem Extraction:** Separate audio into up to 6 distinct stems (Drums, Bass, Vocals, Other, Guitar, Piano) using state-of-the-art models like Demucs.
- **Automatic Stem Splitting:** Automatically divide extracted stems into musical segments based on structural arrangement analysis, facilitating immediate sample preparation.
- **Folder-Based Export:** Simple and reliable export of rendered stems and samples to a designated output folder for easy import into a DAW.

## Roadmap & Enhancements
- **Phase I (MVP):** Core CLI functionality for stem extension, sample generation, and folder export.
- **Phase II (Stylization):** Introduce custom model training and fine-tuning to personalize the AI's output to the user's unique sonic palette.
- **Phase III (Mixing):** Automated multi-render output for quick mixing and mastering perspectives (e.g., Club Master, Lo-Fi, Radio Ready).
