import unittest
import os
import shutil
import numpy as np
import soundfile as sf
from click.testing import CliRunner
from atypicway.cli import main
from unittest.mock import patch, MagicMock
import torch

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()
        self.test_dir = 'tests/integration_test'
        os.makedirs(self.test_dir, exist_ok=True)
        self.audio_file = os.path.join(self.test_dir, 'input.wav')
        self.output_dir = os.path.join(self.test_dir, 'output')
        
        # Create a short audio file (1s)
        sr = 44100
        y = np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr))
        sf.write(self.audio_file, y, sr)

    @patch('demucs.pretrained.get_model')
    @patch('demucs.apply.apply_model')
    @patch('demucs.audio.AudioFile')
    def test_extract_flow(self, mock_audio_file_class, mock_apply_model, mock_get_model):
        # Mock model
        mock_model = MagicMock()
        mock_model.sources = ['drums', 'bass', 'vocals', 'other', 'guitar', 'piano']
        mock_model.samplerate = 44100
        mock_model.audio_channels = 2
        mock_get_model.return_value = mock_model
        
        # Determine device
        device = "cpu" # Force cpu for test
        
        # Mock AudioFile
        mock_audio_file = MagicMock()
        mock_audio_file.read.return_value = torch.zeros(2, 44100).to(device)
        mock_audio_file_class.return_value = mock_audio_file
        
        # Mock sources
        mock_sources = torch.zeros(6, 2, 44100).to(device)
        mock_apply_model.return_value = [mock_sources]
        
        # Run CLI
        result = self.runner.invoke(main, ['extract', self.audio_file, '-o', self.output_dir, '-m', 'htdemucs_6s', '--device', 'cpu'])
        
        if result.exit_code != 0:
            print(result.output)
            print(result.exception)
            import traceback
            traceback.print_exception(type(result.exception), result.exception, result.exception.__traceback__)

        self.assertEqual(result.exit_code, 0)
        self.assertIn('Extraction complete!', result.output)
        
        # Check output
        self.assertTrue(os.path.exists(os.path.join(self.output_dir, 'full_stems', 'drums.wav')))
        self.assertTrue(os.path.exists(os.path.join(self.output_dir, 'segments', 'drums', 'drums_seg_000.wav')))
        self.assertTrue(os.path.exists(os.path.join(self.output_dir, 'metadata.json')))

    def tearDown(self):
        # Clean up
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

if __name__ == '__main__':
    unittest.main()
