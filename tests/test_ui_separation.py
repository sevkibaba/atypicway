import pytest
import os
import numpy as np
import soundfile as sf
from unittest.mock import patch, MagicMock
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

def test_ui_separation_wiring(temp_audio_file):
    """Test that the separation button is correctly wired to the separation logic."""
    # We'll mock the internal separation and analysis logic
    with patch("atypicway.ui.separate_stems") as mock_separate, \
         patch("atypicway.ui.analyze_bpm") as mock_bpm, \
         patch("atypicway.ui.analyze_key") as mock_key, \
         patch("atypicway.ui.analyze_structure") as mock_struct, \
         patch("atypicway.ui.save_output") as mock_save:
        
        mock_bpm.return_value = 120.0
        mock_key.return_value = "C"
        mock_struct.return_value = [0.0, 16.0]
        mock_separate.return_value = {"drums": np.zeros((2, 100)), "bass": np.zeros((2, 100))}
        mock_save.return_value = None
        
        from atypicway.ui import process_separation
        
        # Simulate the UI function call
        outputs = process_separation(temp_audio_file, 16)
        
        # Verify mocks were called
        mock_bpm.assert_called_once_with(temp_audio_file)
        mock_struct.assert_called_once_with(temp_audio_file, bars_per_segment=16, bpm=120.0)
        mock_separate.assert_called_once_with(temp_audio_file)
        mock_save.assert_called_once()
        
        # Verify returns
        # outputs = [stem1, stem2, stem3, stem4, stem5, stem6, bpm_str, key_str]
        assert len(outputs) == 8
        assert outputs[6] == "BPM: 120.00"
        assert outputs[7] == "Key: C"
