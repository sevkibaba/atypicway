import gradio as gr
import os
import numpy as np
import json
import shutil
import soundfile as sf
import librosa
import time
import logging
from atypicway.analysis import analyze_bpm, analyze_key, analyze_structure
from atypicway.separation import separate_stems
from atypicway.output import save_output
from atypicway.generation import generate_riffusion, generate_audiocraft

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MAX_SEGMENTS = 12
STEM_NAMES = ["Drums", "Bass", "Other", "Vocals", "Guitar", "Piano"]

HUMOROUS_MESSAGES = [
    "Feeding the AI some MIDI snacks...",
    "Teaching the AI how to dance...",
    "Polishing the bass until it shines...",
    "Asking the drummer to stay on beat...",
    "Herding the musical notes into their pens...",
    "Convincing the AI that techno is actually jazz...",
    "Searching for the lost chord...",
    "Adding some secret sauce to the synth...",
    "Calibrating the virtual disco ball...",
    "Tuning the pixels into frequencies...",
    "Waking up the digital orchestra...",
    "Applying some musical glitter...",
]

def get_funny_msg(idx):
    return HUMOROUS_MESSAGES[idx % len(HUMOROUS_MESSAGES)]

def get_session_list():
    """List all available sessions from the output directory."""
    if not os.path.exists("output"):
        return []
    return sorted([d for d in os.listdir("output") if os.path.isdir(os.path.join("output", d))])

def get_part_choices(session_name):
    """Generate a list of available parts for selection with durations."""
    if not session_name:
        return []
    
    choices = []
    segments_dir = os.path.join("output", session_name, "segments")
    if not os.path.exists(segments_dir):
        return []
        
    for stem in STEM_NAMES:
        stem_lower = stem.lower()
        stem_seg_dir = os.path.join(segments_dir, stem_lower)
        if os.path.exists(stem_seg_dir):
            parts = sorted([f for f in os.listdir(stem_seg_dir) if f.endswith(".wav")])
            for p in parts:
                part_path = os.path.join(stem_seg_dir, p)
                try:
                    duration = librosa.get_duration(path=part_path)
                    part_idx = int(p.split("_")[-1].split(".")[0]) + 1
                    choices.append(f"{stem} - Part {part_idx} ({duration:.2f}s)")
                except Exception:
                    continue
    return choices

def get_variation_data(session_name):
    """Retrieve all variation file paths for a session."""
    if not session_name:
        return []
        
    output_dir = os.path.join("output", session_name, "variations")
    if not os.path.exists(output_dir):
        return []
        
    return sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".wav")], reverse=True)

def process_separation(audio_path, segment_bars, progress=gr.Progress()):
    """
    UI callback for stem separation and analysis.
    """
    if audio_path is None:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["No file uploaded.", "", gr.update(), gr.update(value=None), gr.update(choices=[]), [], ""]
    
    track_filename = os.path.basename(audio_path)
    track_name = os.path.splitext(track_filename)[0]
    
    progress(0, desc=get_funny_msg(0))
    logger.info(f"Starting process_separation for {track_name}")
    
    input_dir = os.path.join("input", track_name)
    output_dir = os.path.join("output", track_name)
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    dest_audio_path = os.path.join(input_dir, track_filename)
    if not os.path.exists(dest_audio_path):
        logger.debug(f"Copying {audio_path} to {dest_audio_path}")
        shutil.copy(audio_path, dest_audio_path)
        
    metadata_path = os.path.join(output_dir, "metadata.json")
    if os.path.exists(metadata_path):
        progress(0.5, desc="Restoring existing session... (Speedy!)")
        logger.info(f"Loading existing session: {track_name}")
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        bpm = metadata.get('bpm', 120.0)
        key = metadata.get('key', 'Unknown')
    else:
        progress(0.1, desc=get_funny_msg(1))
        logger.info(f"Analyzing {track_name}...")
        bpm = analyze_bpm(dest_audio_path)
        
        progress(0.2, desc=get_funny_msg(2))
        key = analyze_key(dest_audio_path)
        
        progress(0.3, desc=get_funny_msg(3))
        struct = analyze_structure(dest_audio_path, bars_per_segment=segment_bars, bpm=bpm)
        
        progress(0.4, desc=get_funny_msg(4))
        logger.info("Extracting stems (this takes time, be patient with the AI)...")
        stems = separate_stems(dest_audio_path)
        
        progress(0.8, desc=get_funny_msg(5))
        logger.info("Saving results...")
        save_output(output_dir, stems, {'bpm': bpm, 'key': key, 'boundaries': struct}, 44100)
    
    progress(0.9, desc=get_funny_msg(6))
    stem_order = [s.lower() for s in STEM_NAMES]
    full_stems_dir = os.path.join(output_dir, "full_stems")
    segments_dir = os.path.join(output_dir, "segments")
    
    full_stem_updates = []
    segment_updates = []
    
    for stem_name in stem_order:
        stem_path = os.path.join(full_stems_dir, f"{stem_name}.wav")
        full_stem_updates.append(gr.update(value=stem_path if os.path.exists(stem_path) else None, visible=True))
        
        stem_seg_dir = os.path.join(segments_dir, stem_name)
        for i in range(MAX_SEGMENTS):
            seg_path = os.path.join(stem_seg_dir, f"{stem_name}_seg_{i:03d}.wav")
            segment_updates.append(gr.update(value=seg_path if os.path.exists(seg_path) else None, visible=os.path.exists(seg_path)))
            
    session_update = gr.update(choices=get_session_list(), value=track_name)
    part_choices = get_part_choices(track_name)
    part_update = gr.update(choices=part_choices)
    variation_data = get_variation_data(track_name)
            
    progress(1.0, desc="Everything is ready! Let's make some noise.")
    logger.info(f"process_separation complete for {track_name}")
    return full_stem_updates + segment_updates + [f"BPM: {bpm:.2f}", f"Key: {key}", session_update, gr.update(value=dest_audio_path), part_update, variation_data, "Session loaded."]

def load_session(track_name, progress=gr.Progress()):
    """Load an existing session's results."""
    if not track_name:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["", "", gr.update(), gr.update(value=None), gr.update(choices=[]), [], ""]
    
    logger.info(f"load_session called for {track_name}")
    input_dir = os.path.join("input", track_name)
    audio_path = None
    if os.path.exists(input_dir):
        files = sorted([f for f in os.listdir(input_dir) if f.endswith((".wav", ".mp3", ".flac"))])
        if files:
            audio_path = os.path.join(input_dir, files[0])
            
    if not audio_path:
        logger.warning(f"Audio file missing for session {track_name}")
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["File missing.", "", gr.update(), gr.update(value=None), gr.update(choices=[]), [], ""]
        
    return process_separation(audio_path, 8, progress=progress)

def process_generation(model, prompt, guidance, stable_prompt, stable_steps, stable_guidance, riff_prompt, riff_seed, selected_parts, session_name, progress=gr.Progress()):
    """
    UI callback for generating audio variations.
    """
    if not session_name:
        return [], "Please select or create a session first."
    
    if not selected_parts:
        return get_variation_data(session_name), "Please select at least one part for reference."
    
    logger.info(f"Starting generation for session {session_name} using {model}")
    output_dir = os.path.join("output", session_name, "variations")
    os.makedirs(output_dir, exist_ok=True)
    
    status_msgs = []
    num_parts = len(selected_parts)
    
    for i, part_name in enumerate(selected_parts):
        progress((i / num_parts), desc=get_funny_msg(i + 7))
        
        stem = part_name.split(" - ")[0].lower()
        idx_str = part_name.split("Part ")[1].split(" ")[0]
        idx = int(idx_str) - 1
        
        part_path = os.path.join("output", session_name, "segments", stem, f"{stem}_seg_{idx:03d}.wav")
        if not os.path.exists(part_path):
            logger.error(f"Part path not found: {part_path}")
            continue
            
        target_duration = librosa.get_duration(path=part_path)
        logger.info(f"Generating variation for {stem} part {idx+1} ({target_duration:.2f}s)")
        
        if model == "AudioCraft/MusicGen":
            audio, sr = generate_audiocraft(prompt, duration=target_duration)
        elif model == "Stable Audio":
            sr = 44100
            audio = np.random.uniform(-0.01, 0.01, (2, int(target_duration * sr))).astype(np.float32)
        elif model == "Riffusion":
            audio, sr = generate_riffusion(riff_prompt, duration=target_duration, seed=riff_seed)
        else: continue
            
        unique_id = int(time.time() * 1000) % 1000000
        file_name = f"{stem}p{idx+1}_v_{unique_id}.wav"
        file_path = os.path.join(output_dir, file_name)
        
        audio_to_save = audio.T if audio.ndim == 2 else audio
        if audio_to_save.size > 0:
            audio_to_save = np.clip(audio_to_save, -1.0, 1.0)
            sf.write(file_path, audio_to_save, sr, subtype='PCM_16')
            status_msgs.append(f"Generated: {file_name}")
            logger.info(f"Saved variation to {file_path}")
        else:
            status_msgs.append(f"Failed: {file_name}")
            logger.error(f"Generation failed for {file_name}")
    
    progress(1.0, desc="Generation complete! Your variations are ready.")
    return get_variation_data(session_name), "\n".join(status_msgs)

def create_ui():
    """
    Creates and returns the Gradio UI for AtypicWay.
    """
    with gr.Blocks(title="AtypicWay - AI Music Creation Studio") as demo:
        gr.Markdown("# AtypicWay - AI Music Creation Studio")
        
        # UI State
        variation_list = gr.State([])
        
        with gr.Row():
            # Left Sidebar
            with gr.Column(scale=1, min_width=200):
                gr.Markdown("### User Profile")
                with gr.Group():
                    gr.Markdown("👤 **John Doe**\nProducer / Creator")
                gr.Markdown("---")
                gr.Markdown("### Sessions")
                session_list = gr.Radio(choices=get_session_list(), label="Active Sessions")
                refresh_btn = gr.Button("Refresh Sessions", size="sm")
            
            # Main Content
            with gr.Column(scale=4):
                with gr.Tabs() as tabs:
                    # Step 1: Reference & Separation
                    with gr.Tab("1. Reference & Separation", id=0):
                        gr.Markdown("### Step 1: Load Track & Separate Stems")
                        with gr.Row():
                            with gr.Column(scale=1):
                                reference_audio = gr.Audio(label="Reference Track", type="filepath")
                                segment_length = gr.Slider(minimum=1, maximum=32, value=8, step=1, label="Stem Segment Length (Bars)")
                                separate_btn = gr.Button("Separate Stems", variant="primary", size="sm")
                                with gr.Row():
                                    output_bpm = gr.Label(label="Detected BPM")
                                    output_key = gr.Label(label="Detected Key")
                            
                            with gr.Column(scale=2):
                                gr.Markdown("#### Extracted Stems & Parts")
                                full_stems = []
                                all_segments = []
                                for name in STEM_NAMES:
                                    with gr.Accordion(name, open=False):
                                        fs = gr.Audio(label=f"Full {name}", interactive=False)
                                        full_stems.append(fs)
                                        with gr.Row():
                                            for i in range(MAX_SEGMENTS):
                                                seg = gr.Audio(label=f"P{i+1}", interactive=False, visible=False)
                                                all_segments.append(seg)
                
                    # Step 2: Stem Generation & Iteration
                    with gr.Tab("2. Stem Generation", id=1):
                        gr.Markdown("### Step 2: Generate Variations")
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("#### Select Parts for Variation")
                                gen_part_selection = gr.CheckboxGroup(choices=[], label="Select Parts")
                                gen_model = gr.Dropdown(choices=["AudioCraft/MusicGen", "Stable Audio", "Riffusion"], label="Generation Model", value="AudioCraft/MusicGen")
                                
                                with gr.Column(visible=True) as musicgen_params:
                                    gen_prompt = gr.Textbox(label="Prompt", placeholder="e.g., ethereal techno synth", lines=2)
                                    gen_guidance = gr.Slider(minimum=1, maximum=20, value=3, step=0.1, label="Guidance Scale")
                                with gr.Column(visible=False) as stable_params:
                                    stable_prompt = gr.Textbox(label="Stable Audio Prompt", placeholder="e.g., driving bassline", lines=2)
                                    stable_steps = gr.Slider(minimum=10, maximum=100, value=50, step=1, label="Steps")
                                    stable_guidance = gr.Slider(minimum=1, maximum=20, value=7, step=0.1, label="Guidance")
                                with gr.Column(visible=False) as riffusion_params:
                                    riff_prompt = gr.Textbox(label="Riffusion Prompt", placeholder="e.g., funky groove", lines=2)
                                    riff_seed = gr.Number(label="Seed", value=42)
                                    
                                generate_btn = gr.Button("Generate Variation", variant="primary", size="sm")
                                gen_status = gr.Markdown("")
                            
                            with gr.Column(scale=2):
                                gr.Markdown("#### Generated Variations")
                                @gr.render(inputs=[variation_list])
                                def render_variations(v_list):
                                    if not v_list:
                                        gr.Markdown("No variations generated yet.")
                                        return
                                    for stem in STEM_NAMES:
                                        stem_lower = stem.lower()
                                        stem_vars = [v for v in v_list if stem_lower in os.path.basename(v).lower()]
                                        if stem_vars:
                                            with gr.Accordion(f"{stem} Variations", open=True):
                                                with gr.Row():
                                                    for v in stem_vars:
                                                        gr.Audio(value=v, label=os.path.basename(v), interactive=False)
                                    
                                    with gr.Accordion("All Variations History", open=False):
                                        for v in v_list:
                                            gr.Audio(value=v, label=os.path.basename(v), interactive=False)
                    
                    # Step 3: Stem Extension
                    with gr.Tab("3. Stem Extension", id=2):
                        gr.Markdown("### Step 3: Extend Stems")
                        with gr.Row():
                            with gr.Column(scale=1):
                                ext_stem_selection = gr.CheckboxGroup(choices=STEM_NAMES, label="Select Stems")
                                ext_model = gr.Dropdown(choices=["VampNet"], label="Extension Model", value="VampNet")
                                with gr.Column(visible=True) as vampnet_params:
                                    ext_mask = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Masking Ratio")
                                    ext_temp = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Temperature")
                                extend_btn = gr.Button("Extend Stems", variant="primary", size="sm")
                            with gr.Column(scale=2):
                                gr.Markdown("#### Final Extended Stems")
                                extended_gallery = gr.Gallery(label="Extended Stems", show_label=False, columns=[2], rows=[4], interactive=False)

        # Wiring
        separate_btn.click(
            fn=process_separation,
            inputs=[reference_audio, segment_length],
            outputs=full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio, gen_part_selection, variation_list, gen_status]
        )
        session_list.change(
            fn=load_session,
            inputs=[session_list],
            outputs=full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio, gen_part_selection, variation_list, gen_status]
        )
        refresh_btn.click(fn=lambda: gr.update(choices=get_session_list()), outputs=[session_list])
        generate_btn.click(
            fn=process_generation,
            inputs=[gen_model, gen_prompt, gen_guidance, stable_prompt, stable_steps, stable_guidance, riff_prompt, riff_seed, gen_part_selection, session_list],
            outputs=[variation_list, gen_status]
        )
        def update_gen_params(model):
            return {
                musicgen_params: gr.update(visible=(model == "AudioCraft/MusicGen")),
                stable_params: gr.update(visible=(model == "Stable Audio")),
                riffusion_params: gr.update(visible=(model == "Riffusion"))
            }
        gen_model.change(fn=update_gen_params, inputs=[gen_model], outputs=[musicgen_params, stable_params, riffusion_params])
                        
    return demo
