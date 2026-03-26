import gradio as gr
import os
import numpy as np
import json
import shutil
import soundfile as sf
import librosa
import time
import uuid
import logging
from atypicway.analysis import analyze_bpm, analyze_key, analyze_structure
from atypicway.separation import separate_stems
from atypicway.output import save_output
from atypicway.generation import generate_riffusion, generate_audiocraft, generate_vampnet

# Disable Gradio telemetry
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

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

def get_variation_choices(session_name):
    """Generate a list of available variations for selection."""
    data = get_variation_data(session_name)
    return [f"{v['name']} ({v['prompt'][:20]}...)" for v in data]

def get_extension_data(session_name):
    """Retrieve all extended stem file paths for a session."""
    if not session_name:
        return []
    output_dir = os.path.join("output", session_name, "extensions")
    if not os.path.exists(output_dir):
        return []
    return sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".wav")], reverse=True)

def process_delete_variation(file_path, session_name, current_vars):
    """Delete a variation file and update state."""
    if not file_path or not os.path.exists(file_path):
        return current_vars, gr.update(), gr.update(), "File not found."
    
    try:
        os.remove(file_path)
        # Update variations.json
        output_dir = os.path.join("output", session_name, "variations")
        meta_path = os.path.join(output_dir, "variations.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    metadata = json.load(f)
                filename = os.path.basename(file_path)
                if filename in metadata:
                    del metadata[filename]
                    with open(meta_path, 'w') as f:
                        json.dump(metadata, f)
            except Exception as e:
                logger.error(f"Error updating metadata: {e}")
        
        new_vars = [v for v in current_vars if v["path"] != file_path]
        var_choices = [f"{v['name']} ({v['prompt'][:20]}...)" for v in new_vars]
        return new_vars, gr.update(choices=var_choices), gr.update(choices=var_choices), f"Deleted {os.path.basename(file_path)}"
    except Exception as e:
        logger.error(f"Error deleting variation: {e}")
        return current_vars, gr.update(), gr.update(), f"Error: {str(e)}"

def process_delete_extension(file_path, session_name, current_exts):
    """Delete an extension file and update state."""
    if not file_path or not os.path.exists(file_path):
        return current_exts, "File not found."
    
    try:
        os.remove(file_path)
        new_exts = [e for e in current_exts if e != file_path]
        return new_exts, f"Deleted {os.path.basename(file_path)}"
    except Exception as e:
        logger.error(f"Error deleting extension: {e}")
        return current_exts, f"Error: {str(e)}"

def process_delete_session(session_name):
    """Delete an entire session's input and output data."""
    if not session_name:
        return gr.update(), "❌ Select a session to delete"
    
    try:
        input_dir = os.path.join("input", session_name)
        output_dir = os.path.join("output", session_name)
        
        if os.path.exists(input_dir):
            shutil.rmtree(input_dir)
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
            
        sessions = get_session_list()
        return gr.update(choices=sessions, value=None), f"🗑️ Deleted session: {session_name}"
    except Exception as e:
        logger.error(f"Error deleting session: {e}")
        return gr.update(), f"❌ Error deleting session: {str(e)}"

def process_separation(audio_path, segment_bars, progress=gr.Progress()):
    """
    UI callback for stem separation and analysis.
    """
    if audio_path is None:
        empty_update = gr.update(choices=[])
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["No file uploaded.", "", gr.update(), gr.update(value=None), empty_update, empty_update, empty_update, [], [], ""]
    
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
    var_choices = get_variation_choices(track_name)
    var_choices_update = gr.update(choices=var_choices)
    extension_data = get_extension_data(track_name)
            
    progress(1.0, desc="Everything is ready!")
    gr.Info(f"Session '{track_name}' is ready!")
    return full_stem_updates + segment_updates + [f"BPM: {bpm:.2f}", f"Key: {key}", session_update, gr.update(value=dest_audio_path), part_update, var_choices_update, var_choices_update, variation_data, extension_data, "✅ Separation Complete"]

def load_session(track_name, progress=gr.Progress()):
    """Load an existing session's results."""
    if not track_name:
        empty_update = gr.update(choices=[])
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["", "", gr.update(), gr.update(value=None), empty_update, empty_update, empty_update, [], [], ""]
    
    input_dir = os.path.join("input", track_name)
    audio_path = None
    if os.path.exists(input_dir):
        files = sorted([f for f in os.listdir(input_dir) if f.endswith((".wav", ".mp3", ".flac"))])
        if files:
            audio_path = os.path.join(input_dir, files[0])
            
    if not audio_path:
        empty_update = gr.update(choices=[])
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["File missing.", "", gr.update(), gr.update(value=None), empty_update, empty_update, empty_update, [], [], ""]
        
    return process_separation(audio_path, 8, progress=progress)

def process_generation(model, prompt, guidance, musicgen_temp, musicgen_topk, musicgen_topp, stable_prompt, stable_neg, stable_steps, stable_guidance, stable_seed, riff_prompt, riff_neg, riff_seed, riff_steps, riff_guidance, selected_parts, selected_vars, session_name, progress=gr.Progress()):
    """
    UI callback for generating audio variations.
    """
    if not session_name:
        return [], gr.update(), gr.update(), "❌ Please select a session first."
    if not selected_parts and not selected_vars:
        return get_variation_data(session_name), gr.update(), gr.update(), "⚠️ Please select at least one reference part or variation."
    
    output_dir = os.path.join("output", session_name, "variations")
    os.makedirs(output_dir, exist_ok=True)
    meta_path = os.path.join(output_dir, "variations.json")
    metadata = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r') as f: metadata = json.load(f)
        except Exception: pass

    status_msgs = []
    
    # Combined list of inputs
    all_refs = []
    for p in selected_parts: all_refs.append(("part", p))
    for v in selected_vars: all_refs.append(("var", v))
    
    num_refs = len(all_refs)
    for i, (ref_type, ref_name) in enumerate(all_refs):
        progress((i / num_refs), desc=get_funny_msg(i + 7))
        
        if ref_type == "part":
            stem = ref_name.split(" - ")[0].lower()
            idx_str = ref_name.split("Part ")[1].split(" ")[0]
            idx = int(idx_str) - 1
            ref_path = os.path.join("output", session_name, "segments", stem, f"{stem}_seg_{idx:03d}.wav")
            prefix = f"{stem}p{idx+1}"
        else:
            filename = ref_name.split(" (")[0]
            ref_path = os.path.join("output", session_name, "variations", filename)
            prefix = filename.split("_")[0] + "v"

        if not os.path.exists(ref_path): continue
            
        target_duration = librosa.get_duration(path=ref_path)
        
        if model == "AudioCraft/MusicGen":
            audio, sr = generate_audiocraft(prompt, duration=target_duration, temperature=musicgen_temp, top_k=musicgen_topk, top_p=musicgen_topp, guidance_scale=guidance)
        elif model == "Stable Audio":
            audio, sr = generate_stable_audio(stable_prompt, negative_prompt=stable_neg, duration=target_duration, steps=stable_steps, guidance=stable_guidance, seed=int(stable_seed))
        elif model == "Riffusion":
            audio, sr = generate_riffusion(riff_prompt, negative_prompt=riff_neg, duration=target_duration, seed=int(riff_seed), guidance_scale=riff_guidance, num_inference_steps=int(riff_steps))
        else: continue
            
        unique_id = uuid.uuid4().hex[:8]
        file_name = f"{prefix}_v_{unique_id}.wav"
        file_path = os.path.join(output_dir, file_name)
        
        audio_to_save = audio.T if audio.ndim == 2 else audio
        if audio_to_save.size > 0:
            audio_to_save = np.clip(audio_to_save, -1.0, 1.0)
            sf.write(file_path, audio_to_save, sr, subtype='PCM_16')
            metadata[file_name] = prompt if model == "AudioCraft/MusicGen" else (stable_prompt if model == "Stable Audio" else riff_prompt)
            status_msgs.append(f"Generated: {file_name}")
        else:
            status_msgs.append(f"Failed: {file_name}")
    
    with open(meta_path, 'w') as f: json.dump(metadata, f)
    progress(1.0, desc="Generation complete!")
    gr.Info(f"Successfully generated {len(status_msgs)} variation(s)!")
    
    var_choices = get_variation_choices(session_name)
    var_choices_update = gr.update(choices=var_choices)
    
    return get_variation_data(session_name), var_choices_update, var_choices_update, "✅ Generation Complete"

def process_extension(model, prompt, mask_ratio, temperature, extension_multiplier, typical_filtering, periodic_prompting, source_bleed, synth_depth, chaos_level, glitch_rate, bit_depth, selected_stems, selected_vars, session_name, progress=gr.Progress()):
    """
    UI callback for extending stems using VampNet.
    """
    logger.info(f"process_extension called: session={session_name}, bleed={source_bleed}, synth={synth_depth}")
    if not session_name:
        return [], "❌ Please select a session first."
    if not selected_stems and not selected_vars:
        return get_extension_data(session_name), "⚠️ Please select at least one stem or variation."
    
    output_dir = os.path.join("output", session_name, "extensions")
    os.makedirs(output_dir, exist_ok=True)
    
    status_msgs = []
    
    all_refs = []
    for s in selected_stems: all_refs.append(("stem", s))
    for v in selected_vars: all_refs.append(("var", v))
    
    num_refs = len(all_refs)
    
    for i, (ref_type, ref_name) in enumerate(all_refs):
        progress((i / num_refs), desc=f"Stretching {ref_name}...")
        
        if ref_type == "stem":
            ref_path = os.path.join("output", session_name, "full_stems", f"{ref_name.lower()}.wav")
            prefix = ref_name.lower()
        else:
            filename = ref_name.split(" (")[0]
            ref_path = os.path.join("output", session_name, "variations", filename)
            prefix = filename.split("_")[0] + "ext"

        if not os.path.exists(ref_path): continue
            
        audio, sr = generate_vampnet(
            ref_path, 
            prompt=prompt, 
            mask_ratio=mask_ratio, 
            temperature=temperature, 
            extension_multiplier=extension_multiplier, 
            typical_filtering=typical_filtering, 
            periodic_prompting=int(periodic_prompting),
            source_bleed=source_bleed,
            synth_depth=synth_depth,
            chaos_level=chaos_level,
            glitch_rate=glitch_rate,
            bit_depth=bit_depth
        )
        
        unique_id = uuid.uuid4().hex[:8]
        file_name = f"{prefix}_ext_{unique_id}.wav"
        file_path = os.path.join(output_dir, file_name)
        
        audio_to_save = audio.T if audio.ndim == 2 else audio
        sf.write(file_path, audio_to_save, sr, subtype='PCM_16')
        status_msgs.append(f"Extended: {file_name}")
        
    ext_data = get_extension_data(session_name)
    gr.Info(f"Successfully extended {len(status_msgs)} stem(s)!")
    return ext_data, "✅ Extension Complete"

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
                with gr.Row():
                    refresh_btn = gr.Button("Refresh", size="sm")
                    delete_session_btn = gr.Button("🗑️ Session", size="sm", variant="secondary")
                
                with gr.Column(visible=False) as delete_confirm_col:
                    gr.Markdown("⚠️ **Warning:** This will permanently delete ALL audio files and data for this session.")
                    confirm_delete_btn = gr.Button("Confirm Permanent Delete", variant="stop", size="sm")
                    cancel_delete_btn = gr.Button("Cancel", size="sm")
            
            # Main Content
            with gr.Column(scale=5):
                gen_status = gr.Label(label="Generation Status", container=False)
                ext_status = gr.Label(label="Extension Status", container=False)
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
                                gr.Markdown("#### Select Reference")
                                gen_part_selection = gr.CheckboxGroup(choices=[], label="Original Parts", container=False)
                                gen_variation_selection = gr.CheckboxGroup(choices=[], label="Previous Variations", container=False)
                                
                                gen_model = gr.Dropdown(choices=["AudioCraft/MusicGen", "Stable Audio", "Riffusion"], label="Model", value="AudioCraft/MusicGen", container=False)
                                with gr.Column(visible=True) as musicgen_params:
                                    gen_prompt = gr.Textbox(label="Prompt", placeholder="Describe variation...", lines=2, container=False)
                                    with gr.Row():
                                        gen_guidance = gr.Slider(minimum=0.1, maximum=50, value=3, step=0.1, label="Guidance (CFG)", container=False, scale=2)
                                        musicgen_temp = gr.Slider(minimum=0.1, maximum=5.0, value=1.0, step=0.1, label="Temp", container=False, scale=2)
                                    with gr.Row():
                                        musicgen_topk = gr.Slider(minimum=0, maximum=1000, value=250, step=1, label="Top-K", container=False, scale=2)
                                        musicgen_topp = gr.Slider(minimum=0.0, maximum=1.0, value=0.0, step=0.01, label="Top-P", container=False, scale=2)
                                with gr.Column(visible=False) as stable_params:
                                    stable_prompt = gr.Textbox(label="Prompt", placeholder="Describe variation...", lines=2, container=False)
                                    stable_neg = gr.Textbox(label="Negative Prompt", placeholder="low quality, static...", lines=1, container=False)
                                    with gr.Row():
                                        stable_steps = gr.Slider(minimum=10, maximum=500, value=100, step=1, label="Steps", container=False, scale=2)
                                        stable_guidance = gr.Slider(minimum=0.1, maximum=100, value=7, step=0.1, label="Guidance", container=False, scale=2)
                                    stable_seed = gr.Number(label="Seed", value=42, container=False)
                                with gr.Column(visible=False) as riffusion_params:
                                    riff_prompt = gr.Textbox(label="Prompt", placeholder="Describe variation...", lines=2, container=False)
                                    riff_neg = gr.Textbox(label="Negative Prompt", placeholder="low quality, static...", lines=1, container=False)
                                    with gr.Row():
                                        riff_steps = gr.Slider(minimum=10, maximum=200, value=50, step=1, label="Steps", container=False, scale=2)
                                        riff_guidance = gr.Slider(minimum=0.1, maximum=100, value=7, step=0.1, label="Guidance", container=False, scale=2)
                                    riff_seed = gr.Number(label="Seed", value=42, container=False)
                                generate_btn = gr.Button("Generate", variant="primary", size="sm")
                            
                            with gr.Column(scale=3):
                                gr.Markdown("#### Variations")
                                @gr.render(inputs=[variation_list, session_list])
                                def render_variations(v_list, s_name):
                                    if not v_list:
                                        gr.Markdown("*No variations generated yet.*")
                                        return
                                    for stem in STEM_NAMES:
                                        stem_lower = stem.lower()
                                        stem_vars = [v for v in v_list if stem_lower in v["name"].lower()]
                                        if stem_vars:
                                            with gr.Accordion(f"{stem}", open=True):
                                                for v in stem_vars:
                                                    with gr.Row():
                                                        gr.Audio(value=v["path"], label=f"{v['prompt'][:30]}...", interactive=False, container=False, scale=4)
                                                        del_btn = gr.Button("🗑️", scale=1, min_width=40, size="sm")
                                                        del_btn.click(
                                                            fn=process_delete_variation, 
                                                            inputs=[gr.State(v["path"]), gr.State(s_name), variation_list], 
                                                            outputs=[variation_list, gen_variation_selection, ext_variation_selection, gen_status]
                                                        )
                                    with gr.Accordion("History", open=False):
                                        for v in v_list: 
                                            with gr.Row():
                                                gr.Audio(value=v["path"], label=f"{v['name']} - {v['prompt']}", interactive=False, container=False, scale=4)
                                                del_btn = gr.Button("🗑️", scale=1, min_width=40, size="sm")
                                                del_btn.click(
                                                    fn=process_delete_variation, 
                                                    inputs=[gr.State(v["path"]), gr.State(s_name), variation_list], 
                                                    outputs=[variation_list, gen_variation_selection, ext_variation_selection, gen_status]
                                                )
                    
                    # Step 3: Stem Extension
                    with gr.Tab("3. Extension", id=2):
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("#### Select Reference")
                                ext_stem_selection = gr.CheckboxGroup(choices=STEM_NAMES, label="Original Stems", container=False)
                                ext_variation_selection = gr.CheckboxGroup(choices=[], label="Generated Variations", container=False)
                                
                                ext_model = gr.Dropdown(choices=["VampNet"], label="Model", value="VampNet", container=False)
                                with gr.Column(visible=True) as vampnet_params:
                                    ext_prompt = gr.Textbox(label="Extension Prompt", placeholder="Describe how to transform/add elements...", lines=2, container=False)
                                    with gr.Row():
                                        ext_mask = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Masking", container=False, scale=2)
                                        ext_temp = gr.Slider(minimum=0.1, maximum=10.0, value=1.0, step=0.1, label="Temp", container=False, scale=2)
                                    with gr.Row():
                                        ext_multiplier = gr.Slider(minimum=1, maximum=20, value=2, step=1, label="Multiplier (Length)", container=False, scale=2)
                                        ext_periodic = gr.Slider(minimum=0, maximum=512, value=0, step=1, label="Periodic Prompting", container=False, scale=2)
                                    with gr.Accordion("Advanced Shaping", open=False):
                                        with gr.Row():
                                            ext_bleed = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Source Bleed", container=False)
                                            ext_synth_depth = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Synth Depth", container=False)
                                        with gr.Row():
                                            ext_chaos = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Chaos Level", container=False)
                                            ext_glitch = gr.Slider(minimum=0, maximum=1, value=0.0, step=0.01, label="Glitch Rate", container=False)
                                        ext_bit_depth = gr.Slider(minimum=1, maximum=16, value=16, step=1, label="Bit Depth", container=False)
                                    ext_typical = gr.Checkbox(label="Typical Filtering", value=True, container=False)
                                extend_btn = gr.Button("Extend", variant="primary", size="sm")
                            with gr.Column(scale=3):
                                gr.Markdown("#### Extended Stems")
                                @gr.render(inputs=[extension_list, session_list])
                                def render_extensions(e_list, s_name):
                                    if not e_list:
                                        gr.Markdown("*No extended stems yet.*")
                                        return
                                    for stem in STEM_NAMES:
                                        stem_lower = stem.lower()
                                        stem_exts = [e for e in e_list if stem_lower in os.path.basename(e).lower()]
                                        if stem_exts:
                                            with gr.Accordion(f"{stem} Extensions", open=True):
                                                for e in stem_exts:
                                                    with gr.Row():
                                                        gr.Audio(value=e, label=os.path.basename(e), interactive=False, container=False, scale=4)
                                                        del_btn = gr.Button("🗑️", scale=1, min_width=40, size="sm")
                                                        del_btn.click(
                                                            fn=process_delete_extension, 
                                                            inputs=[gr.State(e), gr.State(s_name), extension_list], 
                                                            outputs=[extension_list, ext_status]
                                                        )

        # Wiring
        all_outputs = full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio, gen_part_selection, gen_variation_selection, ext_variation_selection, variation_list, extension_list, gen_status]
        
        separate_btn.click(fn=process_separation, inputs=[reference_audio, segment_length], outputs=all_outputs)
        session_list.change(fn=load_session, inputs=[session_list], outputs=all_outputs)
        refresh_btn.click(fn=lambda: gr.update(choices=get_session_list()), outputs=[session_list])
        
        def show_delete_confirm(session):
            if not session: return gr.update(visible=False)
            return gr.update(visible=True)
            
        delete_session_btn.click(fn=show_delete_confirm, inputs=[session_list], outputs=[delete_confirm_col])
        cancel_delete_btn.click(fn=lambda: gr.update(visible=False), outputs=[delete_confirm_col])
        
        def handle_confirmed_delete(session):
            result, msg = process_delete_session(session)
            return result, msg, gr.update(visible=False)

        confirm_delete_btn.click(
            fn=handle_confirmed_delete, 
            inputs=[session_list], 
            outputs=[session_list, gen_status, delete_confirm_col]
        )
        
        generate_btn.click(
            fn=process_generation,
            inputs=[gen_model, gen_prompt, gen_guidance, musicgen_temp, musicgen_topk, musicgen_topp, stable_prompt, stable_neg, stable_steps, stable_guidance, stable_seed, riff_prompt, riff_neg, riff_seed, riff_steps, riff_guidance, gen_part_selection, gen_variation_selection, session_list],
            outputs=[variation_list, gen_variation_selection, ext_variation_selection, gen_status]
        )
        
        extend_btn.click(
            fn=process_extension,
            inputs=[ext_model, ext_prompt, ext_mask, ext_temp, ext_multiplier, ext_typical, ext_periodic, ext_bleed, ext_synth_depth, ext_chaos, ext_glitch, ext_bit_depth, ext_stem_selection, ext_variation_selection, session_list],
            outputs=[extension_list, ext_status]
        )

        def update_gen_params(model):
            return {
                musicgen_params: gr.update(visible=(model == "AudioCraft/MusicGen")),
                stable_params: gr.update(visible=(model == "Stable Audio")),
                riffusion_params: gr.update(visible=(model == "Riffusion"))
            }
        gen_model.change(fn=update_gen_params, inputs=[gen_model], outputs=[musicgen_params, stable_params, riffusion_params])

        def update_ext_params(model):
            return {vampnet_params: gr.update(visible=(model == "VampNet"))}
        ext_model.change(fn=update_ext_params, inputs=[ext_model], outputs=[vampnet_params])
                        
    return demo

if __name__ == "__main__":
    demo = create_ui()
    demo.launch()
