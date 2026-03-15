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

def analyze_structure(file_path, n_segments=None, bpm=None):
    """
    Analyze the structure of an audio track to identify segments.
    Aligns boundaries with musical bars based on BPM.
    Args:
        file_path (str): Path to the audio file.
        n_segments (int): Number of segments (not used for bar-aligned version).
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
    n_suggested = 15 if n_segments is None else n_segments
    rough_boundaries = librosa.segment.agglomerative(mfcc, n_suggested)
    rough_times = librosa.frames_to_time(rough_boundaries, sr=sr)
    
    # Align rough boundaries to the nearest 8-bar or 16-bar interval
    # Musical changes often occur at 8, 16, 24, 32... bars
    # We'll snap each rough boundary to the nearest 8-bar multiple
    eight_bar_length = bar_length * 8
    
    aligned_times = set()
    aligned_times.add(0.0) # Start
    
    for t in rough_times:
        if t < 1.0: # Skip the very beginning
            continue
        # Find nearest 8-bar boundary
        bar_multiple = round(t / eight_bar_length)
        aligned_t = bar_multiple * eight_bar_length
        # Ensure it's within audio duration
        duration = librosa.get_duration(y=y, sr=sr)
        if aligned_t < duration:
            aligned_times.add(aligned_t)
            
    # Sort and return unique boundaries
    return sorted(list(aligned_times))
