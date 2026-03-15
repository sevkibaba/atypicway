import pytest
import os
import numpy as np
import soundfile as sf
from atypicway.ui import create_ui

@pytest.fixture
def temp_audio_file(tmp_path):
    """Create a temporary audio file for testing."""
    file_path = tmp_path / "test_ref.wav"
    sr = 44100
    # 1 second of silence
    data = np.zeros((sr, 2))
    sf.write(str(file_path), data, sr)
    return str(file_path)

def test_ui_reference_upload(temp_audio_file):
    """Test that the UI handles a reference track path correctly."""
    demo = create_ui()
    # In Gradio, we want to ensure the audio component exists
    # We can't easily simulate the upload in a unit test without 
    # deeper mock/wrapper, but we can verify the component configuration.
    
    # Extract the audio component from the UI blocks
    audio_comp = None
    for block in demo.blocks.values():
        if hasattr(block, 'label') and block.label == "Reference Track":
            audio_comp = block
            break
            
    assert audio_comp is not None
    assert audio_comp.type == "filepath"
