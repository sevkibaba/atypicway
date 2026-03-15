import unittest
import os
import numpy as np
import soundfile as sf
from atypicway.analysis import analyze_structure
from unittest.mock import patch

class TestArrangementAnalysis(unittest.TestCase):
    def setUp(self):
        self.test_dir = 'tests/data_arrangement'
        os.makedirs(self.test_dir, exist_ok=True)
        self.struct_file = os.path.join(self.test_dir, 'structure.wav')
        
        # Create a track with two distinct parts (5s of 440Hz, 5s of 880Hz)
        sr = 22050
        duration = 10.0
        t = np.linspace(0, duration, int(sr * duration))
        y = np.zeros_like(t)
        # Part 1: 440Hz
        y[:int(5.0 * sr)] = np.sin(2 * np.pi * 440 * t[:int(5.0 * sr)])
        # Part 2: 880Hz
        y[int(5.0 * sr):] = np.sin(2 * np.pi * 880 * t[int(5.0 * sr):])
        sf.write(self.struct_file, y, sr)

    def test_analyze_structure(self):
        # The new logic snaps to 8-bar boundaries.
        # At 120 BPM, 1 bar = 2s, 8 bars = 16s.
        # Our 10s sample is too short for a 16s boundary.
        # Let's mock analyze_bpm to return a high BPM so 8 bars fits in 10s.
        # 120 BPM -> 16s
        # 240 BPM -> 8s
        # 480 BPM -> 4s
        with patch('atypicway.analysis.analyze_bpm') as mock_bpm:
            mock_bpm.return_value = 480.0
            boundaries = analyze_structure(self.struct_file)
            
            # 480 BPM -> 1 bar = 0.5s -> 8 bars = 4s.
            # Rough boundaries should be snapped to 0, 4, 8...
            found = False
            for b in boundaries:
                if abs(b - 4.0) < 0.1 or abs(b - 8.0) < 0.1:
                    found = True
                    break
            self.assertTrue(found, f"No bar-aligned boundary detected. Boundaries: {boundaries}")

    def tearDown(self):
        # Clean up
        if os.path.exists(self.struct_file):
            os.remove(self.struct_file)
        if os.path.exists(self.test_dir):
            os.rmdir(self.test_dir)

if __name__ == '__main__':
    unittest.main()
