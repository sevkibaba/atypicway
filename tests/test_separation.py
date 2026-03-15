import unittest
import os
import numpy as np
import soundfile as sf
from atypicway.separation import separate_stems
from unittest.mock import patch, MagicMock
import torch

class TestSourceSeparation(unittest.TestCase):
    def setUp(self):
        self.test_dir = 'tests/data_separation'
        os.makedirs(self.test_dir, exist_ok=True)
        self.audio_file = os.path.join(self.test_dir, 'test_short.wav')
        
        # Create a short audio file (1s)
        sr = 44100
        y = np.random.uniform(-1, 1, sr)
        sf.write(self.audio_file, y, sr)

    @patch('demucs.pretrained.get_model')
    @patch('demucs.apply.apply_model')
    @patch('demucs.audio.AudioFile')
    def test_separate_stems_returns_four_stems(self, mock_audio_file_class, mock_apply_model, mock_get_model):
        # Determine device
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        # Mock model
        mock_model = MagicMock()
        mock_model.sources = ['drums', 'bass', 'vocals', 'other']
        mock_model.samplerate = 44100
        mock_model.audio_channels = 2
        mock_get_model.return_value = mock_model
        
        # Mock AudioFile
        mock_audio_file = MagicMock()
        mock_audio_file.read.return_value = torch.zeros(2, 44100).to(device)
        mock_audio_file_class.return_value = mock_audio_file
        
        # Mock sources (4 sources)
        mock_sources = torch.zeros(4, 2, 44100).to(device)
        mock_apply_model.return_value = [mock_sources]
        
        stems = separate_stems(self.audio_file)
        self.assertIsInstance(stems, dict)
        self.assertEqual(len(stems), 4)
        self.assertIn('drums', stems)
        self.assertIn('bass', stems)
        self.assertIn('vocals', stems)
        self.assertIn('other', stems)

    def tearDown(self):
        # Clean up
        if os.path.exists(self.audio_file):
            os.remove(self.audio_file)
        if os.path.exists(self.test_dir):
            os.rmdir(self.test_dir)

if __name__ == '__main__':
    unittest.main()
