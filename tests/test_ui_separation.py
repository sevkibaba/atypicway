import pytest
import os
import numpy as np
import soundfile as sf
import json
import shutil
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
    # Use a unique track name for this test
    unique_name = "test_ref_wiring"
    with patch("atypicway.ui.separate_stems") as mock_separate, \
         patch("atypicway.ui.analyze_bpm") as mock_bpm, \
         patch("atypicway.ui.analyze_key") as mock_key, \
         patch("atypicway.ui.analyze_structure") as mock_struct, \
         patch("atypicway.ui.save_output") as mock_save:
        
        # We need to change the filename so process_separation uses the unique name
        unique_audio_path = os.path.join(os.path.dirname(temp_audio_file), f"{unique_name}.wav")
        shutil.copy(temp_audio_file, unique_audio_path)
        
        mock_bpm.return_value = 120.0
        mock_key.return_value = "C"
        mock_struct.return_value = [0.0, 16.0]
        mock_separate.return_value = {"drums": np.zeros((2, 100)), "bass": np.zeros((2, 100))}
        mock_save.return_value = None
        
        from atypicway.ui import process_separation
        
        # Simulate the UI function call
        outputs = process_separation(unique_audio_path, 16)
        
        # Verify mocks were called
        expected_dest = os.path.join("input", unique_name, f"{unique_name}.wav")
        mock_bpm.assert_called_once_with(expected_dest)
        mock_struct.assert_called_once_with(expected_dest, bars_per_segment=16, bpm=120.0)
        mock_separate.assert_called_once_with(expected_dest)
        mock_save.assert_called_once()
        
        # Verify returns
        # outputs = [full_stems (6), segments (6*12=72), bpm_str, key_str, session_list_update, reference_audio_update, gen_part_selection, gen_variation_selection, ext_variation_selection, variation_state, extension_state, gen_status]
        assert len(outputs) == 88
        # Check a few gr.update objects
        assert isinstance(outputs[0], dict) # gr.update returns a dict
        assert outputs[0]['visible'] == True
        
        assert outputs[78] == "BPM: 120.00"
        assert outputs[79] == "Key: C"
        assert isinstance(outputs[80], dict) # session_list update
        assert outputs[80]['value'] == unique_name
        assert isinstance(outputs[81], dict) # reference_audio update
        assert outputs[81]['value'] == expected_dest
        assert isinstance(outputs[82], dict) # gen_part_selection update
        assert isinstance(outputs[83], dict) # gen_variation_selection update
        assert isinstance(outputs[84], dict) # ext_variation_selection update
        assert isinstance(outputs[85], list) # variation_state
        assert isinstance(outputs[86], list) # extension_state
        assert outputs[87] == "✅ Separation Complete"
        
    # Clean up
    shutil.rmtree(f"input/{unique_name}", ignore_errors=True)
    shutil.rmtree(f"output/{unique_name}", ignore_errors=True)

def test_ui_separation_redundancy(temp_audio_file):
    """Test that the separation process skips analysis/separation if metadata exists."""
    unique_name = "test_ref_redundancy"
    unique_audio_path = os.path.join(os.path.dirname(temp_audio_file), f"{unique_name}.wav")
    shutil.copy(temp_audio_file, unique_audio_path)
    
    output_dir = os.path.join("output", unique_name)
    os.makedirs(output_dir, exist_ok=True)
    metadata_path = os.path.join(output_dir, "metadata.json")
    
    metadata = {
        'bpm': 140.0,
        'key': 'Am',
        'boundaries': [0.0, 8.0, 16.0]
    }
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f)
        
    with patch("atypicway.ui.separate_stems") as mock_separate, \
         patch("atypicway.ui.analyze_bpm") as mock_bpm, \
         patch("atypicway.ui.analyze_key") as mock_key, \
         patch("atypicway.ui.analyze_structure") as mock_struct, \
         patch("atypicway.ui.save_output") as mock_save:
        
        from atypicway.ui import process_separation
        
        # Simulate the UI function call
        outputs = process_separation(unique_audio_path, 8)
        
        # Verify analysis/separation were NOT called
        mock_bpm.assert_not_called()
        mock_struct.assert_not_called()
        mock_separate.assert_not_called()
        mock_save.assert_not_called()
        
        # Verify returns match metadata
        assert len(outputs) == 88
        assert outputs[78] == "BPM: 140.00"
        assert outputs[79] == "Key: Am"
        assert outputs[80]['value'] == unique_name
        assert outputs[81]['value'] is not None
        assert isinstance(outputs[82], dict) # gen_part_selection update
        assert isinstance(outputs[83], dict) # gen_variation_selection update
        assert isinstance(outputs[84], dict) # ext_variation_selection update
        assert isinstance(outputs[85], list) # variation_state
        assert isinstance(outputs[86], list) # extension_state
        assert outputs[87] == "✅ Separation Complete"
        
    # Clean up output dir created in test
    shutil.rmtree(f"input/{unique_name}", ignore_errors=True)
    shutil.rmtree(f"output/{unique_name}", ignore_errors=True)
