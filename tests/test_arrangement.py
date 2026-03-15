import unittest
import os
import numpy as np
import soundfile as sf
from atypicway.analysis import analyze_structure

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
        boundaries = analyze_structure(self.struct_file)
        # Should have at least one boundary around 5 seconds
        # librosa's boundary detection might return multiple points or frames
        # We'll check if any boundary is close to 5.0
        found = False
        for b in boundaries:
            if abs(b - 5.0) < 1.0: # 1 second tolerance
                found = True
                break
        self.assertTrue(found, f"No boundary detected near 5.0s. Boundaries: {boundaries}")

    def tearDown(self):
        # Clean up
        if os.path.exists(self.struct_file):
            os.remove(self.struct_file)
        if os.path.exists(self.test_dir):
            os.rmdir(self.test_dir)

if __name__ == '__main__':
    unittest.main()
