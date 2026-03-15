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
from atypicway.generation import generate_riffusion, generate_audiocraft, generate_vampnet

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
    """Retrieve all variation metadata for a session."""
    if not session_name:
        return []
        
    output_dir = os.path.join("output", session_name, "variations")
    if not os.path.exists(output_dir):
        return []
        
    meta_path = os.path.join(output_dir, "variations.json")
    metadata = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
        except Exception:
            pass
            
    var_files = sorted([f for f in os.listdir(output_dir) if f.endswith(".wav")], reverse=True)
    results = []
    for f in var_files:
        results.append({
            "path": os.path.join(output_dir, f),
            "name": f,
            "prompt": metadata.get(f, "Unknown prompt")
        })
    return results

def get_extension_data(session_name):
    """Retrieve all extended stem file paths for a session."""
    if not session_name:
        return []
    output_dir = os.path.join("output", session_name, "extensions")
    if not os.path.exists(output_dir):
        return []
    return sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".wav")], reverse=True)

def process_separation(audio_path, segment_bars, progress=gr.Progress()):
    """
    UI callback for stem separation and analysis.
    """
    if audio_path is None:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["No file uploaded.", "", gr.update(), gr.update(value=None), gr.update(choices=[]), [], [], ""]
    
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
        shutil.copy(audio_path, dest_audio_path)
        
    metadata_path = os.path.join(output_dir, "metadata.json")
    if os.path.exists(metadata_path):
        progress(0.5, desc="Restoring existing session... (Speedy!)")
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        bpm = metadata.get('bpm', 120.0)
        key = metadata.get('key', 'Unknown')
    else:
        progress(0.1, desc=get_funny_msg(1))
        bpm = analyze_bpm(dest_audio_path)
        progress(0.2, desc=get_funny_msg(2))
        key = analyze_key(dest_audio_path)
        progress(0.3, desc=get_funny_msg(3))
        struct = analyze_structure(dest_audio_path, bars_per_segment=segment_bars, bpm=bpm)
        progress(0.4, desc=get_funny_msg(4))
        stems = separate_stems(dest_audio_path)
        progress(0.8, desc=get_funny_msg(5))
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
    part_update = gr.update(choices=get_part_choices(track_name))
    variation_data = get_variation_data(track_name)
    extension_data = get_extension_data(track_name)
            
    progress(1.0, desc="Everything is ready!")
    gr.Info(f"Session '{track_name}' is ready!")
    return full_stem_updates + segment_updates + [f"BPM: {bpm:.2f}", f"Key: {key}", session_update, gr.update(value=dest_audio_path), part_update, variation_data, extension_data, "✅ Separation Complete"]

def load_session(track_name, progress=gr.Progress()):
    """Load an existing session's results."""
    if not track_name:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["", "", gr.update(), gr.update(value=None), gr.update(choices=[]), [], [], ""]
    
    input_dir = os.path.join("input", track_name)
    audio_path = None
    if os.path.exists(input_dir):
        files = sorted([f for f in os.listdir(input_dir) if f.endswith((".wav", ".mp3", ".flac"))])
        if files:
            audio_path = os.path.join(input_dir, files[0])
            
    if not audio_path:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["File missing.", "", gr.update(), gr.update(value=None), gr.update(choices=[]), [], [], ""]
        
    return process_separation(audio_path, 8, progress=progress)

def process_generation(model, prompt, guidance, stable_prompt, stable_steps, stable_guidance, riff_prompt, riff_seed, selected_parts, session_name, progress=gr.Progress()):
    """
    UI callback for generating audio variations.
    """
    if not session_name:
        return [], "❌ Please select a session first."
    if not selected_parts:
        return get_variation_data(session_name), "⚠️ Please select at least one part."
    
    output_dir = os.path.join("output", session_name, "variations")
    os.makedirs(output_dir, exist_ok=True)
    meta_path = os.path.join(output_dir, "variations.json")
    metadata = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r') as f: metadata = json.load(f)
        except Exception: pass

    status_msgs = []
    num_parts = len(selected_parts)
    for i, part_name in enumerate(selected_parts):
        progress((i / num_parts), desc=get_funny_msg(i + 7))
        stem = part_name.split(" - ")[0].lower()
        idx_str = part_name.split("Part ")[1].split(" ")[0]
        idx = int(idx_str) - 1
        part_path = os.path.join("output", session_name, "segments", stem, f"{stem}_seg_{idx:03d}.wav")
        if not os.path.exists(part_path): continue
            
        target_duration = librosa.get_duration(path=part_path)
        current_prompt = prompt if model == "AudioCraft/MusicGen" else (stable_prompt if model == "Stable Audio" else riff_prompt)
        
        if model == "AudioCraft/MusicGen":
            audio, sr = generate_audiocraft(current_prompt, duration=target_duration)
        elif model == "Stable Audio":
            sr = 44100
            audio = np.random.uniform(-0.01, 0.01, (2, int(target_duration * sr))).astype(np.float32)
        elif model == "Riffusion":
            audio, sr = generate_riffusion(current_prompt, duration=target_duration, seed=riff_seed)
        else: continue
            
        unique_id = int(time.time() * 1000) % 1000000
        file_name = f"{stem}p{idx+1}_v_{unique_id}.wav"
        file_path = os.path.join(output_dir, file_name)
        
        audio_to_save = audio.T if audio.ndim == 2 else audio
        if audio_to_save.size > 0:
            audio_to_save = np.clip(audio_to_save, -1.0, 1.0)
            sf.write(file_path, audio_to_save, sr, subtype='PCM_16')
            metadata[file_name] = current_prompt
            status_msgs.append(f"Generated: {file_name}")
        else:
            status_msgs.append(f"Failed: {file_name}")
    
    with open(meta_path, 'w') as f: json.dump(metadata, f)
    progress(1.0, desc="Generation complete!")
    gr.Info(f"Successfully generated {len(status_msgs)} variation(s)!")
    return get_variation_data(session_name), "✅ Generation Complete"

def process_extension(model, mask_ratio, temperature, selected_stems, session_name, progress=gr.Progress()):
    """
    UI callback for extending stems using VampNet.
    """
    if not session_name:
        return [], "❌ Please select a session first."
    if not selected_stems:
        return get_extension_data(session_name), "⚠️ Please select at least one stem."
    
    output_dir = os.path.join("output", session_name, "extensions")
    os.makedirs(output_dir, exist_ok=True)
    
    status_msgs = []
    num_stems = len(selected_stems)
    for i, stem in enumerate(selected_stems):
        progress((i / num_stems), desc=f"Stretching {stem}...")
        stem_path = os.path.join("output", session_name, "full_stems", f"{stem.lower()}.wav")
        if not os.path.exists(stem_path): continue
            
        # Extension logic (VampNet placeholder)
        audio, sr = generate_vampnet(stem_path, mask_ratio=mask_ratio, temperature=temperature)
        
        unique_id = int(time.time() * 1000) % 1000000
        file_name = f"{stem.lower()}_ext_{unique_id}.wav"
        file_path = os.path.join(output_dir, file_name)
        
        audio_to_save = audio.T if audio.ndim == 2 else audio
        sf.write(file_path, audio_to_save, sr, subtype='PCM_16')
        status_msgs.append(f"Extended: {file_name}")
        
    gr.Info(f"Successfully extended {len(status_msgs)} stem(s)!")
    return get_extension_data(session_name), "✅ Extension Complete"

def create_ui():
    """
    Creates and returns the Gradio UI for AtypicWay.
    """
    with gr.Blocks(title="AtypicWay - AI Music Creation Studio") as demo:
        gr.Markdown("# AtypicWay - AI Music Creation Studio")
        variation_list = gr.State([])
        extension_list = gr.State([])
        
        with gr.Row():
            # Left Sidebar
            with gr.Column(scale=1, min_width=180):
                gr.Markdown("### 👤 User")
                with gr.Group(): gr.Markdown("**John Doe**\nProducer")
                gr.Markdown("---")
                gr.Markdown("### 📁 Sessions")
                session_list = gr.Radio(choices=get_session_list(), label="")
                refresh_btn = gr.Button("Refresh", size="sm")
            
            # Main Content
            with gr.Column(scale=5):
                with gr.Tabs() as tabs:
                    # Step 1: Reference & Separation
                    with gr.Tab("1. Separation", id=0):
                        with gr.Row():
                            with gr.Column(scale=1):
                                reference_audio = gr.Audio(label="Reference", type="filepath", container=False)
                                segment_length = gr.Slider(minimum=1, maximum=32, value=8, step=1, label="Bars/Part", container=False)
                                separate_btn = gr.Button("Separate", variant="primary", size="sm")
                                with gr.Row():
                                    output_bpm = gr.Label(label="BPM", scale=1, container=False)
                                    output_key = gr.Label(label="Key", scale=1, container=False)
                            
                            with gr.Column(scale=3):
                                gr.Markdown("#### Extracted Parts")
                                full_stems = []
                                all_segments = []
                                for name in STEM_NAMES:
                                    with gr.Accordion(name, open=False):
                                        fs = gr.Audio(label=f"Full", interactive=False, container=False, scale=1)
                                        full_stems.append(fs)
                                        with gr.Row():
                                            for i in range(MAX_SEGMENTS):
                                                seg = gr.Audio(label=f"P{i+1}", interactive=False, visible=False, container=False, min_width=80)
                                                all_segments.append(seg)
                
                    # Step 2: Stem Generation & Iteration
                    with gr.Tab("2. Generation", id=1):
                        with gr.Row():
                            with gr.Column(scale=1):
                                gen_part_selection = gr.CheckboxGroup(choices=[], label="Reference Parts", container=False)
                                gen_model = gr.Dropdown(choices=["AudioCraft/MusicGen", "Stable Audio", "Riffusion"], label="Model", value="AudioCraft/MusicGen", container=False)
                                with gr.Column(visible=True) as musicgen_params:
                                    gen_prompt = gr.Textbox(label="Prompt", placeholder="Describe variation...", lines=2, container=False)
                                    gen_guidance = gr.Slider(minimum=1, maximum=20, value=3, step=0.1, label="Guidance", container=False)
                                with gr.Column(visible=False) as stable_params:
                                    stable_prompt = gr.Textbox(label="Prompt", placeholder="Describe variation...", lines=2, container=False)
                                    stable_steps = gr.Slider(minimum=10, maximum=100, value=50, step=1, label="Steps", container=False)
                                    stable_guidance = gr.Slider(minimum=1, maximum=20, value=7, step=0.1, label="Guidance", container=False)
                                with gr.Column(visible=False) as riffusion_params:
                                    riff_prompt = gr.Textbox(label="Prompt", placeholder="Describe variation...", lines=2, container=False)
                                    riff_seed = gr.Number(label="Seed", value=42, container=False)
                                generate_btn = gr.Button("Generate", variant="primary", size="sm")
                                gen_status = gr.Label(label="Status", container=False)
                            
                            with gr.Column(scale=3):
                                gr.Markdown("#### Variations")
                                @gr.render(inputs=[variation_list])
                                def render_variations(v_list):
                                    if not v_list:
                                        gr.Markdown("*No variations generated yet.*")
                                        return
                                    for stem in STEM_NAMES:
                                        stem_lower = stem.lower()
                                        stem_vars = [v for v in v_list if stem_lower in v["name"].lower()]
                                        if stem_vars:
                                            with gr.Accordion(f"{stem}", open=True):
                                                with gr.Row():
                                                    for v in stem_vars:
                                                        gr.Audio(value=v["path"], label=f"{v['prompt'][:30]}...", interactive=False, container=False, min_width=120)
                                    with gr.Accordion("History", open=False):
                                        for v in v_list: gr.Audio(value=v["path"], label=f"{v['name']} - {v['prompt']}", interactive=False, container=False)
                    
                    # Step 3: Stem Extension
                    with gr.Tab("3. Extension", id=2):
                        with gr.Row():
                            with gr.Column(scale=1):
                                ext_stem_selection = gr.CheckboxGroup(choices=STEM_NAMES, label="Reference Stems", container=False)
                                ext_model = gr.Dropdown(choices=["VampNet"], label="Model", value="VampNet", container=False)
                                with gr.Column(visible=True) as vampnet_params:
                                    ext_mask = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Masking", container=False)
                                    ext_temp = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Temp", container=False)
                                extend_btn = gr.Button("Extend", variant="primary", size="sm")
                                ext_status = gr.Label(label="Status", container=False)
                            with gr.Column(scale=3):
                                gr.Markdown("#### Extended Stems")
                                @gr.render(inputs=[extension_list])
                                def render_extensions(e_list):
                                    if not e_list:
                                        gr.Markdown("*No extended stems yet.*")
                                        return
                                    for stem in STEM_NAMES:
                                        stem_lower = stem.lower()
                                        stem_exts = [e for e in e_list if stem_lower in os.path.basename(e).lower()]
                                        if stem_exts:
                                            with gr.Accordion(f"{stem} Extensions", open=True):
                                                for e in stem_exts:
                                                    gr.Audio(value=e, label=os.path.basename(e), interactive=False, container=False)

        # Wiring
        all_outputs = full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio, gen_part_selection, variation_list, extension_list, gen_status]
        
        separate_btn.click(fn=process_separation, inputs=[reference_audio, segment_length], outputs=all_outputs)
        session_list.change(fn=load_session, inputs=[session_list], outputs=all_outputs)
        refresh_btn.click(fn=lambda: gr.update(choices=get_session_list()), outputs=[session_list])
        
        generate_btn.click(
            fn=process_generation,
            inputs=[gen_model, gen_prompt, gen_guidance, stable_prompt, stable_steps, stable_guidance, riff_prompt, riff_seed, gen_part_selection, session_list],
            outputs=[variation_list, gen_status]
        )
        
        extend_btn.click(
            fn=process_extension,
            inputs=[ext_model, ext_mask, ext_temp, ext_stem_selection, session_list],
            outputs=[extension_list, ext_status]
        )

        def update_gen_params(model):
            return {
                musicgen_params: gr.update(visible=(model == "AudioCraft/MusicGen")),
                stable_params: gr.update(visible=(model == "Stable Audio")),
                riffusion_params: gr.update(visible=(model == "Riffusion"))
            }
        gen_model.change(fn=update_gen_params, inputs=[gen_model], outputs=[musicgen_params, stable_params, riffusion_params])
                        
    return demo
