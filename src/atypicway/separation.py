import torch
import os
import demucs.pretrained
import demucs.apply
import demucs.audio
from atypicway.audio import load_audio
import ssl
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def separate_stems(file_path, model_name="htdemucs_6s", device=None):
    """
    Separate an audio file into stems using Demucs.
    Models are stored in the local 'models/' directory.
    """
    # Bypass SSL certificate verification for model download on macOS
    ssl._create_default_https_context = ssl._create_unverified_context

    if not os.path.exists(file_path):
        logger.error(f"Audio file not found: {file_path}")
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    logger.info(f"Separating stems for {file_path} using {model_name} on {device}")

    # Use local models directory
    model_repo = Path("models")
    model_repo.mkdir(exist_ok=True)
    
    # We set TORCH_HOME to redirect torch.hub downloads
    os.environ["TORCH_HOME"] = str(model_repo.absolute())

    # Load the model
    logger.debug(f"Loading Demucs model: {model_name}")
    model = demucs.pretrained.get_model(model_name)
    model.to(device)
    model.eval()

    # Load audio
    logger.debug(f"Reading audio file for separation: {file_path}")
    wav = demucs.audio.AudioFile(file_path).read(streams=0, samplerate=model.samplerate, channels=model.audio_channels)
    wav = wav.to(device)
    
    # Normalize
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / ref.std()

    # Separate
    logger.info("Applying Demucs model (this may take a while)...")
    with torch.no_grad():
        sources = demucs.apply.apply_model(model, wav[None], device=device)[0]
    
    # Denormalize
    sources = sources * ref.std() + ref.mean()

    # sources is (num_sources, channels, samples)
    # model.sources gives the names
    stems = {}
    for name, source in zip(model.sources, sources):
        logger.debug(f"Extracted stem: {name}")
        stems[name] = source.cpu().numpy()
        
    logger.info(f"Stem separation complete. Extracted {len(stems)} stems.")
    return stems
