import torch
from diffusers import StableDiffusionPipeline
from transformers import MusicgenForConditionalGeneration, AutoProcessor
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from atypicway.audio import load_audio

# Lazy loading of models to save memory
_models = {}

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def get_musicgen_model(model_id="facebook/musicgen-small"):
    """Load and cache MusicGen model and processor."""
    global _models
    if f"musicgen_{model_id}" not in _models:
        device = get_device()
        processor = AutoProcessor.from_pretrained(model_id)
        model = MusicgenForConditionalGeneration.from_pretrained(model_id)
        model.to(device)
        _models[f"musicgen_{model_id}"] = (model, processor)
    return _models[f"musicgen_{model_id}"]

def generate_audiocraft(prompt, duration=10, model_id="facebook/musicgen-small"):
    """
    Generate audio using MusicGen via Transformers.
    Returns: (audio_data, sample_rate)
    """
    model, processor = get_musicgen_model(model_id)
    device = get_device()
    
    inputs = processor(
        text=[prompt],
        padding=True,
        return_tensors="pt",
    ).to(device)
    
    # MusicGen usually does 50 frames per second
    # max_new_tokens determines the sequence length
    max_tokens = int(duration * 50)
    
    # Ensure it's at least a few tokens
    max_tokens = max(1, max_tokens)
    
    with torch.no_grad():
        audio_values = model.generate(**inputs, max_new_tokens=max_tokens)
    
    # audio_values is (1, channels, samples)
    audio_data = audio_values[0].cpu().numpy()
    
    # MusicGen small/medium/large usually output at 32000Hz
    sampling_rate = model.config.audio_encoder.sampling_rate
    
    return audio_data, sampling_rate

def generate_riffusion(prompt, duration=5, seed=42):
    """
    Generate audio using Riffusion placeholder.
    Returns: (audio_data, sample_rate)
    """
    sr = 44100
    samples = int(duration * sr)
    # Valid low-level noise
    audio = np.random.uniform(-0.01, 0.01, (2, samples)).astype(np.float32)
    return audio, sr
