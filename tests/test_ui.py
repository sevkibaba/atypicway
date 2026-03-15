import pytest
from atypicway.ui import create_ui

def test_ui_importable():
    """Test that the UI module can be imported and create_ui exists."""
    assert callable(create_ui)

def test_ui_initialization():
    """Test that the Gradio interface can be initialized."""
    import gradio as gr
    demo = create_ui()
    assert isinstance(demo, gr.Blocks)
