import gradio as gr
import os
import numpy as np
from atypicway.analysis import analyze_bpm, analyze_key, analyze_structure
from atypicway.separation import separate_stems
from atypicway.output import save_output

def process_separation(audio_path, segment_bars):
    """
    UI callback for stem separation and analysis.
    """
    if audio_path is None:
        return [None]*6 + ["No file uploaded.", ""]
    
    # 1. Analyze
    bpm = analyze_bpm(audio_path)
    key = analyze_key(audio_path)
    # segment_bars is used to align structure boundaries
    struct = analyze_structure(audio_path, bars_per_segment=segment_bars, bpm=bpm)
    
    # 2. Separate
    stems = separate_stems(audio_path)
    
    # 3. Save & Prepare for UI components
    output_dir = "output/ui_session"
    # samplerate 44100 is standard for the models used
    save_output(output_dir, stems, {'bpm': bpm, 'key': key, 'boundaries': struct}, 44100)
    
    # Return audio paths in a fixed order matching htdemucs_6s
    stem_order = ["drums", "bass", "other", "vocals", "guitar", "piano"]
    outputs = []
    full_stems_dir = os.path.join(output_dir, "full_stems")
    for stem_name in stem_order:
        stem_path = os.path.join(full_stems_dir, f"{stem_name}.wav")
        if os.path.exists(stem_path):
            outputs.append(stem_path)
        else:
            outputs.append(None)
            
    return outputs + [f"BPM: {bpm:.2f}", f"Key: {key}"]

def create_ui():
    """
    Creates and returns the Gradio UI for AtypicWay.
    """
    with gr.Blocks(title="AtypicWay - AI Music Creation Studio") as demo:
        gr.Markdown("# AtypicWay - AI Music Creation Studio")
        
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
                            info="Length of segments to split stems into (aligned to 8-bar musical boundaries)."
                        )
                        
                        separate_btn = gr.Button("Separate Stems", variant="primary")
                        
                        with gr.Row():
                            output_bpm = gr.Label(label="Detected BPM")
                            output_key = gr.Label(label="Detected Key")
                    
                    with gr.Column(scale=2):
                        gr.Markdown("#### Extracted Stems")
                        with gr.Group():
                            stem_drums = gr.Audio(label="Drums", interactive=False)
                            stem_bass = gr.Audio(label="Bass", interactive=False)
                            stem_other = gr.Audio(label="Other", interactive=False)
                            stem_vocals = gr.Audio(label="Vocals", interactive=False)
                            stem_guitar = gr.Audio(label="Guitar", interactive=False)
                            stem_piano = gr.Audio(label="Piano", interactive=False)
                        
                # Wire Step 1
                separate_btn.click(
                    fn=process_separation,
                    inputs=[reference_audio, segment_length],
                    outputs=[
                        stem_drums, stem_bass, stem_other, 
                        stem_vocals, stem_guitar, stem_piano, 
                        output_bpm, output_key
                    ]
                )
                
            # Step 2: Stem Generation & Iteration
            with gr.Tab("2. Stem Generation", id=1):
                gr.Markdown("### Step 2: Generate Variations")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Select Stems for Variation")
                        selected_stems_info = gr.Markdown("No stems selected.")
                        
                        gen_model = gr.Dropdown(
                            choices=["AudioCraft/MusicGen", "Stable Audio", "Riffusion"],
                            label="Generation Model",
                            value="AudioCraft/MusicGen"
                        )
                        
                        with gr.Column(visible=True) as musicgen_params:
                            gen_prompt = gr.Textbox(label="Prompt", placeholder="e.g., ethereal techno synth")
                            gen_duration = gr.Slider(minimum=1, maximum=30, value=10, step=1, label="Duration (s)")
                        
                        with gr.Column(visible=False) as stable_params:
                            stable_prompt = gr.Textbox(label="Stable Audio Prompt", placeholder="e.g., driving bassline")
                            stable_steps = gr.Slider(minimum=10, maximum=100, value=50, step=1, label="Steps")
                            
                        generate_btn = gr.Button("Generate Variation", variant="primary")
                    
                    with gr.Column(scale=2):
                        gr.Markdown("#### Generated Variations")
                        variations_gallery = gr.Gallery(
                            label="Variations", 
                            show_label=False, 
                            elem_id="variations_gallery", 
                            columns=[2], 
                            rows=[3], 
                            object_fit="contain", 
                            height="auto",
                            interactive=False
                        )
            
            # Step 3: Stem Extension
            with gr.Tab("3. Stem Extension", id=2):
                gr.Markdown("### Step 3: Extend Stems")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Select Stems for Extension")
                        selected_ext_info = gr.Markdown("No stems selected.")
                        
                        ext_model = gr.Dropdown(
                            choices=["VampNet"],
                            label="Extension Model",
                            value="VampNet"
                        )
                        
                        with gr.Column(visible=True) as vampnet_params:
                            ext_mask = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Masking Ratio")
                            ext_temp = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Temperature")
                        
                        extend_btn = gr.Button("Extend Stems", variant="primary")
                        
                    with gr.Column(scale=2):
                        gr.Markdown("#### Final Extended Stems")
                        extended_gallery = gr.Gallery(
                            label="Extended Stems", 
                            show_label=False, 
                            elem_id="extended_gallery", 
                            columns=[1], 
                            rows=[4], 
                            object_fit="contain", 
                            height="auto",
                            interactive=False
                        )

        def update_gen_params(model):
            return {
                musicgen_params: gr.update(visible=(model == "AudioCraft/MusicGen")),
                stable_params: gr.update(visible=(model == "Stable Audio"))
            }
        
        gen_model.change(
            fn=update_gen_params,
            inputs=[gen_model],
            outputs=[musicgen_params, stable_params]
        )
                        
    return demo
