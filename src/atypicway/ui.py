import gradio as gr
import os
import numpy as np
import json
import shutil
import soundfile as sf
from atypicway.analysis import analyze_bpm, analyze_key, analyze_structure
from atypicway.separation import separate_stems
from atypicway.output import save_output
from atypicway.generation import generate_riffusion, generate_audiocraft

MAX_SEGMENTS = 12
STEM_NAMES = ["Drums", "Bass", "Other", "Vocals", "Guitar", "Piano"]

def get_session_list():
    """List all available sessions from the output directory."""
    if not os.path.exists("output"):
        return []
    # Filter for directories only
    return sorted([d for d in os.listdir("output") if os.path.isdir(os.path.join("output", d))])

def get_part_choices(session_name):
    """Generate a list of available parts for selection."""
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
                # e.g., "Drums - Part 1"
                part_idx = int(p.split("_")[-1].split(".")[0]) + 1
                choices.append(f"{stem} - Part {part_idx}")
    return choices

def process_separation(audio_path, segment_bars):
    """
    UI callback for stem separation and analysis.
    Returns: [full_stems... (6), stem1_segs... (12), ..., stem6_segs... (12), BPM, Key, session_list, reference_audio, gen_part_selection]
    Total outputs: 6 + 6*12 + 2 + 1 + 1 + 1 = 83
    """
    if audio_path is None:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["No file uploaded.", "", gr.update(), gr.update(value=None), gr.update(choices=[])]
    
    # 0. Prepare Folder Structure
    track_filename = os.path.basename(audio_path)
    track_name = os.path.splitext(track_filename)[0]
    
    input_dir = os.path.join("input", track_name)
    output_dir = os.path.join("output", track_name)
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Copy original track to input_dir if it's not already there
    dest_audio_path = os.path.join(input_dir, track_filename)
    if not os.path.exists(dest_audio_path):
        shutil.copy(audio_path, dest_audio_path)
        
    # Check for redundancy
    metadata_path = os.path.join(output_dir, "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        bpm = metadata.get('bpm', 120.0)
        key = metadata.get('key', 'Unknown')
    else:
        # 1. Analyze
        bpm = analyze_bpm(dest_audio_path)
        key = analyze_key(dest_audio_path)
        # segment_bars is used to align structure boundaries
        struct = analyze_structure(dest_audio_path, bars_per_segment=segment_bars, bpm=bpm)
        
        # 2. Separate
        stems = separate_stems(dest_audio_path)
        
        # 3. Save
        save_output(output_dir, stems, {'bpm': bpm, 'key': key, 'boundaries': struct}, 44100)
    
    stem_order = [s.lower() for s in STEM_NAMES]
    full_stems_dir = os.path.join(output_dir, "full_stems")
    segments_dir = os.path.join(output_dir, "segments")
    
    full_stem_updates = []
    segment_updates = []
    
    for stem_name in stem_order:
        # Full stem
        stem_path = os.path.join(full_stems_dir, f"{stem_name}.wav")
        if os.path.exists(stem_path):
            full_stem_updates.append(gr.update(value=stem_path, visible=True))
        else:
            full_stem_updates.append(gr.update(value=None, visible=True))
        
        # Segments
        stem_seg_dir = os.path.join(segments_dir, stem_name)
        for i in range(MAX_SEGMENTS):
            seg_path = os.path.join(stem_seg_dir, f"{stem_name}_seg_{i:03d}.wav")
            if os.path.exists(seg_path):
                segment_updates.append(gr.update(value=seg_path, visible=True))
            else:
                segment_updates.append(gr.update(value=None, visible=False))
            
    # Session list and part selection update
    session_update = gr.update(choices=get_session_list(), value=track_name)
    part_choices = get_part_choices(track_name)
    part_update = gr.update(choices=part_choices)
            
    return full_stem_updates + segment_updates + [f"BPM: {bpm:.2f}", f"Key: {key}", session_update, gr.update(value=dest_audio_path), part_update]

def load_session(track_name):
    """Load an existing session's results."""
    if not track_name:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["", "", gr.update(), gr.update(value=None), gr.update(choices=[])]
    
    input_dir = os.path.join("input", track_name)
    
    # We need to find the original track path in input_dir
    audio_path = None
    if os.path.exists(input_dir):
        files = sorted([f for f in os.listdir(input_dir) if f.endswith((".wav", ".mp3", ".flac"))])
        if files:
            audio_path = os.path.join(input_dir, files[0])
            
    if not audio_path:
        return [gr.update(value=None, visible=True)] * 6 + [gr.update(value=None, visible=False)] * (6 * MAX_SEGMENTS) + ["File missing.", "", gr.update(), gr.update(value=None), gr.update(choices=[])]
        
    return process_separation(audio_path, 8)

def process_generation(model, prompt, duration, guidance, stable_prompt, stable_steps, stable_guidance, riff_prompt, riff_duration, riff_seed, selected_parts, session_name):
    """
    UI callback for generating audio variations.
    """
    if not session_name:
        return [[]]*7 + ["Please select or create a session first."]
    
    output_dir = os.path.join("output", session_name, "variations")
    os.makedirs(output_dir, exist_ok=True)
    
    # Select appropriate generation logic
    if model == "AudioCraft/MusicGen":
        audio = generate_audiocraft(prompt, duration=duration)
        gen_info = f"MusicGen: {prompt}"
    elif model == "Stable Audio":
        audio = np.zeros((2, int(duration * 44100)))
        gen_info = f"Stable Audio: {stable_prompt}"
    elif model == "Riffusion":
        audio = generate_riffusion(riff_prompt, duration=riff_duration, seed=riff_seed)
        gen_info = f"Riffusion: {riff_prompt}"
    else:
        return [[]]*7 + ["Unknown model selected."]
    
    # Save the generated audio
    timestamp = int(os.path.getmtime(output_dir))
    file_name = f"variation_{timestamp}.wav"
    
    # If parts were selected, prefix the filename
    if selected_parts:
        # "Drums - Part 1" -> "drums_part1"
        part_prefixes = []
        for p in selected_parts:
            parts = p.split(" - ")
            stem = parts[0].lower()
            idx = parts[1].replace("Part ", "p")
            part_prefixes.append(f"{stem}{idx}")
        file_name = f"{'_'.join(part_prefixes)}_{file_name}"
        
    file_path = os.path.join(output_dir, file_name)
    sf.write(file_path, audio.T if audio.ndim == 2 else audio, 44100)
    
    # Prepare galleries
    all_vars = sorted([f for f in os.listdir(output_dir) if f.endswith(".wav")])
    
    stem_galleries = []
    for stem in STEM_NAMES:
        stem_lower = stem.lower()
        stem_vars = []
        for v in all_vars:
            if stem_lower in v:
                stem_vars.append((os.path.join(output_dir, v), v))
        stem_galleries.append(stem_vars)
        
    all_gallery = []
    for v in all_vars:
        all_gallery.append((os.path.join(output_dir, v), v))
        
    return stem_galleries + [all_gallery, f"Generated: {file_name}"]

def create_ui():
    """
    Creates and returns the Gradio UI for AtypicWay.
    """
    with gr.Blocks(title="AtypicWay - AI Music Creation Studio") as demo:
        gr.Markdown("# AtypicWay - AI Music Creation Studio")
        
        with gr.Row():
            # Left Sidebar
            with gr.Column(scale=1, min_width=200):
                gr.Markdown("### User Profile")
                with gr.Group():
                    gr.Markdown("👤 **John Doe**")
                    gr.Markdown("Producer / Creator")
                
                gr.Markdown("---")
                gr.Markdown("### Sessions")
                session_list = gr.Radio(
                    choices=get_session_list(), 
                    label="Active Sessions",
                    info="Switch between uploaded tracks."
                )
                refresh_btn = gr.Button("Refresh Sessions", size="sm")
            
            # Main Content
            with gr.Column(scale=4):
                with gr.Tabs() as tabs:
                    # Step 1: Track Loading & Stem Separation
                    with gr.Tab("1. Reference & Separation", id=0):
                        gr.Markdown("### Step 1: Load Track & Separate Stems")
                        with gr.Row():
                            with gr.Column(scale=1):
                                reference_audio = gr.Audio(label="Reference Track", type="filepath")
                                
                                segment_length = gr.Slider(
                                    minimum=1, maximum=32, value=8, step=1, 
                                    label="Stem Segment Length (Bars)",
                                    info="Length of segments to split stems into.",
                                    elem_id="seg_slider"
                                )
                                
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
                        
                        # Wire Step 1
                        separate_btn.click(
                            fn=process_separation,
                            inputs=[reference_audio, segment_length],
                            outputs=full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio]
                        )
                        
                        # Wire Session Switching
                        session_list.change(
                            fn=load_session,
                            inputs=[session_list],
                            outputs=full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio]
                        )
                        
                        refresh_btn.click(
                            fn=lambda: gr.update(choices=get_session_list()),
                            inputs=None,
                            outputs=[session_list]
                        )
                
                    # Step 2: Stem Generation & Iteration
                    with gr.Tab("2. Stem Generation", id=1):
                        gr.Markdown("### Step 2: Generate Variations")
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("#### Select Parts for Variation")
                                gen_part_selection = gr.CheckboxGroup(
                                    choices=[], # Populated on track load
                                    label="Select Parts",
                                    info="Choose specific parts to use as reference."
                                )
                                
                                gen_model = gr.Dropdown(
                                    choices=["AudioCraft/MusicGen", "Stable Audio", "Riffusion"],
                                    label="Generation Model",
                                    value="AudioCraft/MusicGen"
                                )
                                
                                # Dynamic parameter containers
                                with gr.Column(visible=True) as musicgen_params:
                                    gen_prompt = gr.Textbox(label="Prompt", placeholder="e.g., ethereal techno synth", lines=2)
                                    gen_duration = gr.Slider(minimum=1, maximum=30, value=10, step=1, label="Duration (s)")
                                    gen_guidance = gr.Slider(minimum=1, maximum=20, value=3, step=0.1, label="Guidance Scale")
                                
                                with gr.Column(visible=False) as stable_params:
                                    stable_prompt = gr.Textbox(label="Stable Audio Prompt", placeholder="e.g., driving bassline", lines=2)
                                    stable_steps = gr.Slider(minimum=10, maximum=100, value=50, step=1, label="Steps")
                                    stable_guidance = gr.Slider(minimum=1, maximum=20, value=7, step=0.1, label="Guidance")
                                    
                                with gr.Column(visible=False) as riffusion_params:
                                    riff_prompt = gr.Textbox(label="Riffusion Prompt", placeholder="e.g., funky groove", lines=2)
                                    riff_duration = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Duration (s)")
                                    riff_seed = gr.Number(label="Seed", value=42)
                                    
                                generate_btn = gr.Button("Generate Variation", variant="primary", size="sm")
                                gen_status = gr.Markdown("")
                            
                            with gr.Column(scale=2):
                                gr.Markdown("#### Generated Variations")
                                
                                stem_galleries = []
                                for name in STEM_NAMES:
                                    with gr.Accordion(f"{name} Variations", open=False):
                                        gal = gr.Gallery(label=f"{name} Variations", show_label=False, columns=[3])
                                        stem_galleries.append(gal)
                                        
                                with gr.Accordion("All Variations", open=True):
                                    variations_gallery = gr.Gallery(
                                        label="All Variations", 
                                        show_label=False, 
                                        elem_id="variations_gallery", 
                                        columns=[4], 
                                        object_fit="contain", 
                                        height="auto",
                                        interactive=False
                                    )
                    
                    # Wire Step 2
                    generate_btn.click(
                        fn=process_generation,
                        inputs=[
                            gen_model, gen_prompt, gen_duration, gen_guidance,
                            stable_prompt, stable_steps, stable_guidance,
                            riff_prompt, riff_duration, riff_seed,
                            gen_part_selection, session_list
                        ],
                        outputs=stem_galleries + [variations_gallery, gen_status]
                    )
                    
                    # Update part choices when track is loaded or session switched
                    # We need to add gen_part_selection to Step 1 outputs
                    # (ALREADY ADDED to process_separation and load_session returns)
                    
                    # RE-WIRING STEP 1 OUTPUTS TO INCLUDE THE NEW COMPONENT
                    separate_btn.click(
                        fn=process_separation,
                        inputs=[reference_audio, segment_length],
                        outputs=full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio, gen_part_selection]
                    )
                    
                    session_list.change(
                        fn=load_session,
                        inputs=[session_list],
                        outputs=full_stems + all_segments + [output_bpm, output_key, session_list, reference_audio, gen_part_selection]
                    )
                    
                    # Step 3: Stem Extension
                    with gr.Tab("3. Stem Extension", id=2):
                        gr.Markdown("### Step 3: Extend Stems")
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("#### Select Stems for Extension")
                                ext_stem_selection = gr.CheckboxGroup(
                                    choices=STEM_NAMES,
                                    label="Select Stems",
                                    info="Select stems to extend."
                                )
                                
                                ext_model = gr.Dropdown(
                                    choices=["VampNet"],
                                    label="Extension Model",
                                    value="VampNet"
                                )
                                
                                with gr.Column(visible=True) as vampnet_params:
                                    ext_mask = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Masking Ratio")
                                    ext_temp = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Temperature")
                                
                                extend_btn = gr.Button("Extend Stems", variant="primary", size="sm")
                                
                            with gr.Column(scale=2):
                                gr.Markdown("#### Final Extended Stems")
                                extended_gallery = gr.Gallery(
                                    label="Extended Stems", 
                                    show_label=False, 
                                    elem_id="extended_gallery", 
                                    columns=[2], 
                                    rows=[4], 
                                    object_fit="contain", 
                                    height="auto",
                                    interactive=False
                                )

        # Dynamic parameter visibility logic
        def update_gen_params(model):
            return {
                musicgen_params: gr.update(visible=(model == "AudioCraft/MusicGen")),
                stable_params: gr.update(visible=(model == "Stable Audio")),
                riffusion_params: gr.update(visible=(model == "Riffusion"))
            }
        
        gen_model.change(
            fn=update_gen_params,
            inputs=[gen_model],
            outputs=[musicgen_params, stable_params, riffusion_params]
        )
                        
    return demo
