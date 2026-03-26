import os
import shutil
import uuid
import logging
import soundfile as sf
import librosa
import numpy as np
from atypicway.separation import separate_stems
from atypicway.generation import generate_vampnet
from atypicway.output import save_output

logger = logging.getLogger(__name__)

def go_with_the_flow(track_path, output_dir="results", test_mode=False):
    """
    The 'go-with-the-flow' pipeline:
    1.  Optionally cuts the first 15 seconds (test_mode).
    2.  Separates the track into stems.
    3.  For each stem (except vocals), generates a 'similar sample' using VampNet.
    4.  Records everything under the output folder.
    """
    track_name = os.path.splitext(os.path.basename(track_path))[0]
    if test_mode:
        track_name += "_test_15s"
    
    unique_id = uuid.uuid4().hex[:6]
    run_dir = os.path.join(output_dir, f"{track_name}_{unique_id}")
    os.makedirs(run_dir, exist_ok=True)
    
    logger.info(f"Starting flow 'go-with-the-flow' for: {track_path}")
    if test_mode:
        logger.info("Test mode enabled: Cutting first 15 seconds.")
        y, sr = librosa.load(track_path, duration=15, sr=44100)
        processed_track_path = os.path.join(run_dir, "input_15s.wav")
        sf.write(processed_track_path, y, sr)
        track_to_process = processed_track_path
    else:
        track_to_process = track_path
        # Copy original to run_dir for records
        shutil.copy(track_path, os.path.join(run_dir, os.path.basename(track_path)))

    # 1. Stem Separation
    logger.info("Separating stems...")
    # Using 6-stem model by default as it's more comprehensive
    stems = separate_stems(track_to_process, model_name="htdemucs_6s")
    
    stems_dir = os.path.join(run_dir, "stems")
    os.makedirs(stems_dir, exist_ok=True)
    
    # Save stems with proper naming
    for name, data in stems.items():
        stem_path = os.path.join(stems_dir, f"{name}.wav")
        # Demucs returns (channels, samples), soundfile needs (samples, channels)
        save_data = data.T if data.ndim == 2 else data
        sf.write(stem_path, save_data, 44100)
        logger.info(f"Saved stem: {name} -> {stem_path}")

    logger.info(f"Flow 'go-with-the-flow' finished. Results in: {run_dir}")
    return run_dir
