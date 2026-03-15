import unittest
import os
import json
import numpy as np
import soundfile as sf
from atypicway.output import save_output

class TestOutputManagement(unittest.TestCase):
    def setUp(self):
        self.output_dir = 'tests/output_test'
        self.stems = {
            'drums': np.zeros((2, 44100)),
            'bass': np.zeros((2, 44100)),
            'vocals': np.zeros((2, 44100)),
            'other': np.zeros((2, 44100)),
        }
        self.metadata = {
            'bpm': 120.0,
            'key': 'A Minor',
            'boundaries': [0.0, 5.0, 10.0]
        }
        self.sr = 44100

    def test_save_output(self):
        save_output(self.output_dir, self.stems, self.metadata, self.sr)
        
        # Check if directory exists
        self.assertTrue(os.path.exists(self.output_dir))
        
        # Check if full stems exist
        full_stems_dir = os.path.join(self.output_dir, 'full_stems')
        for name in self.stems:
            self.assertTrue(os.path.exists(os.path.join(full_stems_dir, f"{name}.wav")))
            
        # Check if segments exist (at least for one stem)
        segments_dir = os.path.join(self.output_dir, 'segments')
        self.assertTrue(os.path.exists(os.path.join(segments_dir, 'drums', 'drums_seg_000.wav')))

        # Check if metadata.json exists
        metadata_path = os.path.join(self.output_dir, 'metadata.json')
        self.assertTrue(os.path.exists(metadata_path))
        
        # Check metadata content
        with open(metadata_path, 'r') as f:
            data = json.load(f)
            self.assertEqual(data['bpm'], 120.0)
            self.assertEqual(data['key'], 'A Minor')

    def tearDown(self):
        # Clean up
        import shutil
        if os.path.exists(self.output_dir):
            shutil.rmtree(self.output_dir)

if __name__ == '__main__':
    unittest.main()
