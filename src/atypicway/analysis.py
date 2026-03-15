import librosa
import numpy as np
from atypicway.audio import load_audio
import logging

logger = logging.getLogger(__name__)

def analyze_bpm(file_path):
    """
    Analyze the BPM of an audio track with higher precision.
    """
    logger.info(f"Analyzing BPM for {file_path}")
    y, sr = load_audio(file_path)
    # Get local tempo estimates
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median)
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
    Aligns boundaries with musical bars based on BPM and user-defined bar length.
    """
    logger.info(f"Analyzing track structure for {file_path} (bars per segment: {bars_per_segment})")
    y, sr = load_audio(file_path)
    
    if bpm is None:
        bpm = analyze_bpm(file_path)
    
    # Calculate bar length in seconds (assuming 4/4)
    bar_length = (60.0 / bpm) * 4.0
    logger.debug(f"Calculated bar length: {bar_length:.3f}s")
    
    # Extract features for boundary detection
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    
    # Use agglomerative clustering to get rough boundaries first
    duration = librosa.get_duration(y=y, sr=sr)
    total_bars = duration / bar_length
    n_suggested = max(1, int(total_bars / bars_per_segment))
    logger.debug(f"Duration: {duration:.2f}s, Total bars: {total_bars:.2f}, Suggested segments: {n_suggested}")
    
    rough_boundaries = librosa.segment.agglomerative(mfcc, n_suggested)
    rough_times = librosa.frames_to_time(rough_boundaries, sr=sr)
    
    # Snap each rough boundary to the nearest bar multiple
    segment_length = bar_length * bars_per_segment
    
    aligned_times = set()
    aligned_times.add(0.0) # Start
    
    for t in rough_times:
        if t < 1.0: # Skip the very beginning
            continue
        multiple = round(t / segment_length)
        aligned_t = multiple * segment_length
        if aligned_t < duration:
            aligned_times.add(aligned_t)
            
    result = sorted(list(aligned_times))
    logger.info(f"Structure analysis complete. Found {len(result)} segments.")
    logger.debug(f"Segment boundaries (s): {result}")
    return result
