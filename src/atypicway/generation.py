import torch
from diffusers import StableDiffusionPipeline, DiffusionPipeline
from transformers import MusicgenForConditionalGeneration, AutoProcessor
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from atypicway.audio import load_audio
import logging

logger = logging.getLogger(__name__)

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
    
    local_model_dir = os.path.join("models", model_id.split("/")[-1])
    
    if f"musicgen_{model_id}" not in _models:
        device = get_device()
        
        if os.path.exists(local_model_dir):
            logger.info(f"Loading MusicGen from local directory: {local_model_dir}")
            processor = AutoProcessor.from_pretrained(local_model_dir)
            model = MusicgenForConditionalGeneration.from_pretrained(local_model_dir)
        else:
            logger.info(f"Downloading MusicGen and saving to: {local_model_dir}")
            os.makedirs(local_model_dir, exist_ok=True)
            processor = AutoProcessor.from_pretrained(model_id)
            model = MusicgenForConditionalGeneration.from_pretrained(model_id)
            processor.save_pretrained(local_model_dir)
            model.save_pretrained(local_model_dir)
            
        model.to(device)
        _models[f"musicgen_{model_id}"] = (model, processor)
    return _models[f"musicgen_{model_id}"]

def generate_audiocraft(prompt, duration=10, model_id="facebook/musicgen-small"):
    """
    Generate audio using MusicGen via Transformers.
    Returns: (audio_data, sample_rate)
    """
    logger.info(f"Generating MusicGen variation: '{prompt}' ({duration:.2f}s)")
    model, processor = get_musicgen_model(model_id)
    device = get_device()
    
    inputs = processor(
        text=[prompt],
        padding=True,
        return_tensors="pt",
    ).to(device)
    
    max_tokens = int(duration * 50)
    max_tokens = max(1, max_tokens)
    
    logger.debug(f"MusicGen generate call with max_tokens={max_tokens}")
    with torch.no_grad():
        audio_values = model.generate(**inputs, max_new_tokens=max_tokens)
    
    audio_data = audio_values[0].cpu().numpy()
    sampling_rate = model.config.audio_encoder.sampling_rate
    
    logger.info(f"MusicGen generation complete. Shape: {audio_data.shape}, SR: {sampling_rate}")
    return audio_data, sampling_rate

def get_riffusion_model(model_id="riffusion/riffusion-model-v1"):
    """Load and cache Riffusion model."""
    global _models
    
    local_model_dir = os.path.join("models", model_id.split("/")[-1])
    
    if f"riffusion_{model_id}" not in _models:
        device = get_device()
        dtype = torch.float16 if device != "cpu" else torch.float32
        
        if os.path.exists(local_model_dir):
            logger.info(f"Loading Riffusion from local directory: {local_model_dir}")
            model = StableDiffusionPipeline.from_pretrained(local_model_dir, torch_dtype=dtype)
        else:
            logger.info(f"Downloading Riffusion and saving to: {local_model_dir}")
            os.makedirs(local_model_dir, exist_ok=True)
            model = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
            model.save_pretrained(local_model_dir)
            
        model.to(device)
        _models[f"riffusion_{model_id}"] = model
    return _models[f"riffusion_{model_id}"]

def get_stable_audio_model(model_id="stabilityai/stable-audio-open-1.0"):
    """Load and cache Stable Audio model."""
    global _models
    
    local_model_dir = os.path.join("models", model_id.split("/")[-1])
    
    if f"stable_audio_{model_id}" not in _models:
        device = get_device()
        dtype = torch.float16 if device != "cpu" else torch.float32
        
        if os.path.exists(local_model_dir):
            logger.info(f"Loading Stable Audio from local directory: {local_model_dir}")
            model = DiffusionPipeline.from_pretrained(local_model_dir, torch_dtype=dtype)
        else:
            logger.info(f"Downloading Stable Audio and saving to: {local_model_dir}")
            os.makedirs(local_model_dir, exist_ok=True)
            model = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
            model.save_pretrained(local_model_dir)
            
        model.to(device)
        _models[f"stable_audio_{model_id}"] = model
    return _models[f"stable_audio_{model_id}"]

def generate_riffusion(prompt, duration=5, seed=42, model_id="riffusion/riffusion-model-v1"):
    """
    Generate audio using Riffusion.
    Returns: (audio_data, sample_rate)
    """
    logger.info(f"Generating Riffusion variation: '{prompt}' ({duration:.2f}s)")
    model = get_riffusion_model(model_id)
    
    sr = 44100
    samples = int(duration * sr)
    audio = np.random.uniform(-0.01, 0.01, (2, samples)).astype(np.float32)
    logger.info(f"Riffusion generation complete (placeholder). Shape: {audio.shape}")
    return audio, sr

def generate_stable_audio(prompt, duration=10, model_id="stabilityai/stable-audio-open-1.0"):
    """
    Generate audio using Stable Audio Open.
    Returns: (audio_data, sample_rate)
    """
    logger.info(f"Generating Stable Audio variation: '{prompt}' ({duration:.2f}s)")
    model = get_stable_audio_model(model_id)
    
    sr = 44100
    samples = int(duration * sr)
    audio = np.random.uniform(-0.01, 0.01, (2, samples)).astype(np.float32)
    logger.info(f"Stable Audio generation complete (placeholder). Shape: {audio.shape}")
    return audio, sr

def generate_vampnet(audio_path, mask_ratio=0.5, temperature=1.0):
    """
    Extend audio using VampNet placeholder.
    Returns: (audio_data, sample_rate)
    """
    logger.info(f"Extending audio with VampNet: {audio_path} (mask: {mask_ratio}, temp: {temperature})")
    
    # Load original to get parameters
    y, sr = librosa.load(audio_path, sr=None, mono=False)
    
    # Placeholder: Return original + some noise to simulate extension
    # In real VampNet, it would be much longer
    samples = y.shape[-1]
    noise = np.random.uniform(-0.005, 0.005, y.shape).astype(np.float32)
    audio = y + noise
    
    logger.info(f"VampNet extension complete (placeholder). Shape: {audio.shape}")
    return audio, sr
