import librosa
import numpy as np
from atypicway.audio import load_audio

def analyze_bpm(file_path):
    """
    Analyze the BPM of an audio track.
    """
    y, sr = load_audio(file_path)
    # tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    # librosa.beat.beat_track returns a float in newer versions or a (1,) array
    tempo = librosa.beat.tempo(y=y, sr=sr)[0]
    return tempo

def analyze_key(file_path):
    """
    Detect the musical key of an audio track.
    Simplified version using chroma features.
    Returns: string like "C Major", "A Minor", etc.
    """
    y, sr = load_audio(file_path)
    # Use harmonic component for better key detection
    y_harmonic, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    mean_chroma = np.mean(chroma, axis=1)
    
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    # Very basic: just the peak of chroma
    # For better results, one would use correlation with Krumhansl-Schmuckler key profiles
    # But for a basic implementation, we'll return the strongest note
    strongest_note_idx = np.argmax(mean_chroma)
    return notes[strongest_note_idx]

def analyze_structure(file_path, n_segments=5):
    """
    Analyze the structure of an audio track to identify segments.
    Uses agglomerative clustering on MFCC features.
    Args:
        file_path (str): Path to the audio file.
        n_segments (int): Number of segments to identify.
    Returns:
        list: Times of segment boundaries in seconds.
    """
    y, sr = load_audio(file_path)
    
    # Extract MFCC features
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    # Stack MFCCs with their first-order differences
    # mfcc_delta = librosa.feature.delta(mfcc)
    # features = np.vstack([mfcc, mfcc_delta])
    
    # We'll use a simple version with just MFCCs for now
    # Agglomerative clustering requires features as columns
    # We can also use librosa.segment.recurrence_matrix but let's stick to clustering for now
    
    # Compute boundary points using agglomerative clustering
    # n_segments + 1 points including start and end
    # We want to find n_segments segments, which means n_segments - 1 boundaries
    # But librosa.segment.agglomerative gives us segment indices for each frame
    
    # Using librosa.segment.agglomerative to find boundaries
    # It partitions the audio into n_segments
    boundaries = librosa.segment.agglomerative(mfcc, n_segments)
    
    # Convert frame indices to time
    boundary_times = librosa.frames_to_time(boundaries, sr=sr)
    
    # librosa.segment.agglomerative includes 0 and the total frames as boundaries
    # We'll return all of them
    return list(boundary_times)
