import torch
import os
import demucs.pretrained
import demucs.apply
import demucs.audio
from atypicway.audio import load_audio

def separate_stems(file_path, model_name="htdemucs", device=None):
    """
    Separate an audio file into 4 stems using Demucs.
    Args:
        file_path (str): Path to the audio file.
        model_name (str): Demucs model name.
        device (str): Device to use (cpu, cuda, mps).
    Returns:
        dict: {stem_name: audio_data}
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Load the model
    model = demucs.pretrained.get_model(model_name)
    model.to(device)
    model.eval()

    # Load audio
    wav = demucs.audio.AudioFile(file_path).read(streams=0, samplerate=model.samplerate, channels=model.audio_channels)
    wav = wav.to(device)
    
    # Normalize
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / ref.std()

    # Separate
    with torch.no_grad():
        sources = demucs.apply.apply_model(model, wav[None], device=device)[0]
    
    # Denormalize
    sources = sources * ref.std() + ref.mean()

    # sources is (num_sources, channels, samples)
    # model.sources gives the names
    stems = {}
    for name, source in zip(model.sources, sources):
        stems[name] = source.cpu().numpy()
        
    return stems
