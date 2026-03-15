import gradio as gr

def create_ui():
    """
    Creates and returns the Gradio UI for AtypicWay.
    Implements a left-to-right processing pipeline using Gradio Tabs.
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
                        separate_btn = gr.Button("Separate Stems", variant="primary")
                    
                    with gr.Column(scale=2):
                        gr.Markdown("#### Extracted Stems")
                        stems_gallery = gr.Gallery(label="Stems", show_label=False, elem_id="stems_gallery", columns=[2], rows=[3], object_fit="contain", height="auto")
                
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
                        
                        # Dynamic parameters placeholder
                        with gr.Column(visible=True) as gen_params:
                            gen_prompt = gr.Textbox(label="Prompt", placeholder="e.g., ethereal techno synth")
                            gen_duration = gr.Slider(minimum=1, maximum=30, value=10, step=1, label="Duration (s)")
                        
                        generate_btn = gr.Button("Generate Variation", variant="primary")
                    
                    with gr.Column(scale=2):
                        gr.Markdown("#### Generated Variations")
                        variations_gallery = gr.Gallery(label="Variations", show_label=False, elem_id="variations_gallery", columns=[2], rows=[3], object_fit="contain", height="auto")
            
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
                        
                        # Dynamic parameters placeholder
                        with gr.Column(visible=True) as ext_params:
                            ext_mask = gr.Slider(minimum=0, maximum=1, value=0.5, step=0.01, label="Masking Ratio")
                        
                        extend_btn = gr.Button("Extend Stems", variant="primary")
                        
                    with gr.Column(scale=2):
                        gr.Markdown("#### Final Extended Stems")
                        extended_gallery = gr.Gallery(label="Extended Stems", show_label=False, elem_id="extended_gallery", columns=[1], rows=[4], object_fit="contain", height="auto")
                        
    return demo
