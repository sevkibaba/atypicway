import librosa
import numpy as np
from atypicway.audio import load_audio

def analyze_bpm(file_path):
    """
    Analyze the BPM of an audio track with higher precision.
    """
    y, sr = load_audio(file_path)
    # Get local tempo estimates
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    # librosa.feature.tempo can use a prior
    # but for a simpler version we'll just use it without one
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median)
    return float(tempo[0])

def analyze_key(file_path):
    """
    Detect the musical key of an audio track.
    Simplified version using chroma features.
    Returns: string like "C", "A", etc.
    """
    y, sr = load_audio(file_path)
    y_harmonic, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    mean_chroma = np.mean(chroma, axis=1)
    
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    strongest_note_idx = np.argmax(mean_chroma)
    return notes[strongest_note_idx]

def analyze_structure(file_path, bars_per_segment=8, bpm=None):
    """
    Analyze the structure of an audio track to identify segments.
    Aligns boundaries with musical bars based on BPM and user-defined bar length.
    Args:
        file_path (str): Path to the audio file.
        bars_per_segment (int): Number of bars per segment for snapping.
        bpm (float): BPM of the track. If None, it will be analyzed.
    Returns:
        list: Times of segment boundaries in seconds.
    """
    y, sr = load_audio(file_path)
    
    if bpm is None:
        bpm = analyze_bpm(file_path)
    
    # Calculate bar length in seconds (assuming 4/4)
    # 60 / BPM = beat length
    # 4 beats = 1 bar
    bar_length = (60.0 / bpm) * 4.0
    
    # Extract features for boundary detection
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    
    # Use agglomerative clustering to get rough boundaries first
    # We'll suggest a number of segments based on total bars / bars_per_segment
    duration = librosa.get_duration(y=y, sr=sr)
    total_bars = duration / bar_length
    n_suggested = max(1, int(total_bars / bars_per_segment))
    
    rough_boundaries = librosa.segment.agglomerative(mfcc, n_suggested)
    rough_times = librosa.frames_to_time(rough_boundaries, sr=sr)
    
    # Snap each rough boundary to the nearest bar multiple
    segment_length = bar_length * bars_per_segment
    
    aligned_times = set()
    aligned_times.add(0.0) # Start
    
    for t in rough_times:
        if t < 1.0: # Skip the very beginning
            continue
        # Find nearest segment boundary
        multiple = round(t / segment_length)
        aligned_t = multiple * segment_length
        # Ensure it's within audio duration
        if aligned_t < duration:
            aligned_times.add(aligned_t)
            
    # Sort and return unique boundaries
    return sorted(list(aligned_times))
