import librosa
import numpy as np
from atypicway.audio import load_audio
import logging

logger = logging.getLogger(__name__)

def analyze_bpm(file_path):
    """
    Analyze the BPM of an audio track with higher precision using beat tracking.
    """
    logger.info(f"Analyzing BPM for {file_path}")
    y, sr = load_audio(file_path)
    
    # Use beat_track to get a more reliable global tempo and beat positions
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(tempo[0])
    logger.info(f"Detected BPM: {bpm:.2f}")
    return bpm

def analyze_key(file_path):
    """
    Detect the musical key of an audio track.
    Simplified version using chroma features.
    Returns: string like "C", "A", etc.
    """
    logger.info(f"Detecting musical key for {file_path}")
    y, sr = load_audio(file_path)
    y_harmonic, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    mean_chroma = np.mean(chroma, axis=1)
    
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    strongest_note_idx = np.argmax(mean_chroma)
    detected_key = notes[strongest_note_idx]
    logger.info(f"Detected key: {detected_key}")
    return detected_key

def analyze_structure(file_path, bars_per_segment=8, bpm=None):
    """
    Analyze the structure of an audio track to identify segments.
    Uses global BPM to create a perfectly quantized grid, eliminating beat drift.
    """
    logger.info(f"Analyzing track structure for {file_path} (bars per segment: {bars_per_segment})")
    y, sr = load_audio(file_path)
    
    # 1. Get global tempo and first beat anchor
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    
    if bpm is None:
        bpm = float(tempo[0])
    
    # 2. Calculate ideal lengths based on global BPM
    # This ensures every segment is EXACTLY the same length in samples
    beat_length = 60.0 / bpm
    segment_duration = beat_length * 4 * bars_per_segment
    
    # 3. Use the first beat as the 'anchor' for the grid
    # If no beats found, start at 0.0
    anchor = beat_times[0] if len(beat_times) > 0 else 0.0
    
    duration = librosa.get_duration(y=y, sr=sr)
    boundaries = [0.0]
    
    # 4. Generate a perfectly regular grid from the anchor
    # We allow one tiny segment before the first beat if the anchor is large
    if anchor > 0.2:
        boundaries.append(float(anchor))
        
    current_time = anchor
    while current_time + segment_duration < duration:
        current_time += segment_duration
        boundaries.append(float(current_time))
        
    logger.info(f"Quantized structure analysis complete. BPM={bpm:.2f}, Segment={segment_duration:.3f}s")
    return boundaries
