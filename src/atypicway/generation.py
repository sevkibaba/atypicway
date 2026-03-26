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

def generate_audiocraft(prompt, duration=10, temperature=1.0, top_k=250, top_p=0.0, guidance_scale=3.0, model_id="facebook/musicgen-small"):
    """
    Generate audio using MusicGen via Transformers.
    Returns: (audio_data, sample_rate)
    """
    logger.info(f"Generating MusicGen variation: '{prompt}' ({duration:.2f}s, temp={temperature}, top_k={top_k}, cfg={guidance_scale})")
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
        audio_values = model.generate(
            **inputs, 
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            guidance_scale=guidance_scale
        )
    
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

def generate_riffusion(prompt, negative_prompt="", duration=5, seed=42, guidance_scale=7.0, num_inference_steps=50, model_id="riffusion/riffusion-model-v1"):
    """
    Generate audio using Riffusion.
    Returns: (audio_data, sample_rate)
    """
    logger.info(f"Generating Riffusion variation: '{prompt}' (neg='{negative_prompt}', duration={duration:.2f}s, seed={seed})")
    model = get_riffusion_model(model_id)
    
    sr = 44100
    samples = int(duration * sr)
    audio = np.random.uniform(-0.01, 0.01, (2, samples)).astype(np.float32)
    logger.info(f"Riffusion generation complete (placeholder). Shape: {audio.shape}")
    return audio, sr

def generate_stable_audio(prompt, negative_prompt="", duration=10, steps=50, guidance=7.0, seed=42, model_id="stabilityai/stable-audio-open-1.0"):
    """
    Generate audio using Stable Audio Open.
    Returns: (audio_data, sample_rate)
    """
    logger.info(f"Generating Stable Audio variation: '{prompt}' (neg='{negative_prompt}', duration={duration:.2f}s, steps={steps})")
    model = get_stable_audio_model(model_id)
    
    sr = 44100
    samples = int(duration * sr)
    audio = np.random.uniform(-0.01, 0.01, (2, samples)).astype(np.float32)
    logger.info(f"Stable Audio generation complete (placeholder). Shape: {audio.shape}")
    return audio, sr

def generate_vampnet(audio_path, prompt="", mask_ratio=0.5, temperature=1.0, extension_multiplier=2, typical_filtering=True, periodic_prompting=0, source_bleed=0.5, synth_depth=0.5, chaos_level=0.5, glitch_rate=0.0, bit_depth=16):
    """
    Extend audio using a highly reactive VampNet simulation with explicit shaping controls.
    """
    logger.info(f"Vamping audio: {audio_path} (bleed={source_bleed}, synth={synth_depth}, chaos={chaos_level}, glitch={glitch_rate})")
    
    # Load original using soundfile to avoid KeyError: '__main__' with librosa
    y, sr = sf.read(audio_path, always_2d=True)
    # soundfile returns (samples, channels), transpose to (channels, samples)
    y = y.T
    
    # Base segments
    segments = [y]
    repeats = max(1, int(extension_multiplier))
    num_samples = y.shape[-1]
    
    # Define a tiny crossfade (20ms) to smooth the loops
    fade_samples = int(sr * 0.02)
    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)
    
    for i in range(1, repeats):
        # Create a time array that continues from previous segments to maintain phase
        start_time = i * (num_samples / sr)
        t = np.linspace(start_time, start_time + (num_samples / sr), num_samples)
        
        # 1. Source Bleed: Explicitly control how much of the original is kept
        var_y = y * source_bleed
        
        # 2. Hallucination Synthesis
        num_oscillators = max(1, int(temperature * 5))
        hallucination = np.zeros_like(y)
        
        # FM Synthesis simulation for "elements"
        for osc_idx in range(num_oscillators):
            # Base frequency depends on chaos_level
            h = hash(prompt + str(i) + str(osc_idx))
            # Vary base frequency dramatically with chaos_level
            base_freq = 40 + (h % 2000) * (1.0 + chaos_level * 2.0)
            
            # FM Synthesis modulated by chaos_level
            mod_freq = 0.5 + (h % 100) * chaos_level
            mod_index = chaos_level * 50
            # Add a slow frequency sweep to make it feel "generative"
            sweep = np.sin(2 * np.pi * 0.05 * t) * (base_freq * chaos_level)
            
            modulator = mod_index * np.sin(2 * np.pi * mod_freq * t)
            
            # Carrier with Frequency Modulation
            carrier = 0.1 * np.sin(2 * np.pi * (base_freq + sweep) * t + modulator)
            
            # Rhythmic Gating (Periodic Prompting simulation)
            if periodic_prompting > 0:
                # Map periodic tokens to a rhythmic gate
                gate_freq = (sr / (periodic_prompting * 10)) * (1.0 + (h % 3) * 0.1)
                gate = (0.5 * np.sin(2 * np.pi * gate_freq * t) + 0.5) ** (1.0 + temperature)
                carrier *= gate
            
            if y.ndim > 1:
                hallucination += np.tile(carrier, (y.shape[0], 1))
            else:
                hallucination += carrier
        
        # Apply Synthesis Depth
        hallucination *= synth_depth
        
        # 3. Destructive Shaping
        # Glitch Rate (Random silences)
        if glitch_rate > 0:
            glitch_mask = np.random.uniform(0, 1, num_samples) > (1.0 - glitch_rate * 0.2)
            hallucination[:, glitch_mask] = 0
            
        # Bitcrushing (1 to 16 bits)
        if bit_depth < 16:
            bits = max(1, int(bit_depth))
            hallucination = np.round(hallucination * (2**bits)) / (2**bits)
            
        # Stitching Logic: Apply crossfade between the previous segment and this one
        segment_to_add = var_y + hallucination
        
        # Crossfade stitch
        # 1. Fade out the end of the LAST segment in the list
        segments[-1][:, -fade_samples:] *= fade_out
        # 2. Fade in the start of the NEW segment
        segment_to_add_faded = segment_to_add.copy()
        segment_to_add_faded[:, :fade_samples] *= fade_in
        
        # 3. Add the faded-in head to the faded-out tail of the last segment
        segments[-1][:, -fade_samples:] += segment_to_add_faded[:, :fade_samples]
        
        # 4. Append the rest of the new segment
        segments.append(segment_to_add[:, fade_samples:])
    
    if y.ndim == 1:
        # Flatten mono
        audio = np.concatenate([s.flatten() for s in segments])
    else:
        audio = np.concatenate(segments, axis=1)
    
    # Final normalization
    max_val = np.max(np.abs(audio))
    if max_val > 1.0:
        audio /= max_val
        
    logger.info(f"VampNet extension complete (Shaped - {repeats}x length). Shape: {audio.shape}")
    return audio, sr
