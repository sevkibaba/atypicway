import os
import json
import soundfile as sf
import numpy as np

def save_output(output_dir, stems, metadata, samplerate):
    """
    Save extracted stems and metadata to a directory.
    Args:
        output_dir (str): Directory to save output.
        stems (dict): {stem_name: audio_data}
        metadata (dict): Metadata including bpm, key, etc.
        samplerate (int): Sampling rate of the audio.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save stems
    for name, data in stems.items():
        # Demucs returns (channels, samples)
        # soundfile expects (samples, channels)
        if data.ndim == 2:
            data_to_save = data.T
        else:
            data_to_save = data
            
        file_path = os.path.join(output_dir, f"{name}.wav")
        sf.write(file_path, data_to_save, samplerate)
        
    # Save metadata
    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
