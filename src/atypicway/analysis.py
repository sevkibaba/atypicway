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
