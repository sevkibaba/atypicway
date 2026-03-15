import os
import json
import soundfile as sf
import numpy as np

def save_output(output_dir, stems, metadata, samplerate):
    """
    Save extracted stems and metadata to a directory.
    Optionally split stems into segments based on boundaries.
    Args:
        output_dir (str): Directory to save output.
        stems (dict): {stem_name: audio_data}
        metadata (dict): Metadata including bpm, key, and boundaries.
        samplerate (int): Sampling rate of the audio.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save full stems first
    full_stems_dir = os.path.join(output_dir, 'full_stems')
    os.makedirs(full_stems_dir, exist_ok=True)
    
    for name, data in stems.items():
        if data.ndim == 2:
            data_to_save = data.T
        else:
            data_to_save = data
            
        file_path = os.path.join(full_stems_dir, f"{name}.wav")
        sf.write(file_path, data_to_save, samplerate)
        
    # Save metadata
    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    # Split stems into segments
    boundaries = metadata.get('boundaries', [])
    if not boundaries:
        return
        
    segments_dir = os.path.join(output_dir, 'segments')
    os.makedirs(segments_dir, exist_ok=True)
    
    # boundaries are in seconds
    # Convert to sample indices
    sample_boundaries = [int(b * samplerate) for b in boundaries]
    # Add end of audio if not present
    # Assume all stems have same length
    first_stem = list(stems.values())[0]
    num_samples = first_stem.shape[1] if first_stem.ndim == 2 else first_stem.shape[0]
    if sample_boundaries[-1] < num_samples:
        sample_boundaries.append(num_samples)
        
    for name, data in stems.items():
        stem_seg_dir = os.path.join(segments_dir, name)
        os.makedirs(stem_seg_dir, exist_ok=True)
        
        for i in range(len(sample_boundaries) - 1):
            start = sample_boundaries[i]
            end = sample_boundaries[i+1]
            if start >= num_samples:
                break
            
            segment = data[:, start:end] if data.ndim == 2 else data[start:end]
            if segment.size == 0:
                continue
                
            seg_to_save = segment.T if segment.ndim == 2 else segment
            seg_file_path = os.path.join(stem_seg_dir, f"{name}_seg_{i:03d}.wav")
            sf.write(seg_file_path, seg_to_save, samplerate)
