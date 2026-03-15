import librosa
import os

def load_audio(file_path, sr=None):
    """
    Load an audio file using librosa.
    
    Args:
        file_path (str): Path to the audio file.
        sr (int, optional): Target sampling rate. Defaults to None (use native sr).
        
    Returns:
        tuple: (y, sr) - audio signal (numpy array) and sampling rate.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is unsupported or loading fails.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    
    try:
        y, sr = librosa.load(file_path, sr=sr)
        return y, sr
    except Exception as e:
        raise ValueError(f"Failed to load audio file: {e}")
