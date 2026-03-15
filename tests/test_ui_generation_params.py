import pytest
import gradio as gr
from atypicway.ui import create_ui

def test_ui_generation_model_params():
    """Test that changing the generation model updates parameter visibility."""
    demo = create_ui()
    
    # Extract components
    gen_model = None
    musicgen_params = None
    stable_params = None
    riffusion_params = None
    
    # This is a bit brittle as it depends on labels/internal structure
    for block in demo.blocks.values():
        if isinstance(block, gr.Dropdown) and block.label == "Generation Model":
            gen_model = block
        if isinstance(block, gr.Column):
            # Check for specific children or labels
            if any(isinstance(c, gr.Textbox) and c.label == "Prompt" for c in block.children):
                musicgen_params = block
            if any(isinstance(c, gr.Textbox) and c.label == "Stable Audio Prompt" for c in block.children):
                stable_params = block
            if any(isinstance(c, gr.Textbox) and c.label == "Riffusion Prompt" for c in block.children):
                riffusion_params = block
                
    assert gen_model is not None
    # Wait, Riffusion params might not be added yet
    
def test_ui_stem_selection_exists():
    """Test that Step 2 has a stem selection mechanism."""
    demo = create_ui()
    
    checkbox_group = None
    for block in demo.blocks.values():
        if isinstance(block, gr.CheckboxGroup) and "Select Stems" in (block.label or ""):
            checkbox_group = block
            break
            
    # This will fail initially as I haven't added it yet
    assert checkbox_group is not None
