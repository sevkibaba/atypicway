import unittest
import os
import numpy as np
import soundfile as sf
from atypicway.analysis import analyze_bpm, analyze_key

class TestMusicalAnalysis(unittest.TestCase):
    def setUp(self):
        self.test_dir = 'tests/data_analysis'
        os.makedirs(self.test_dir, exist_ok=True)
        self.bpm_file = os.path.join(self.test_dir, 'bpm_120.wav')
        self.key_file = os.path.join(self.test_dir, 'key_a.wav')
        
        # Create a 120 BPM click track (0.5s intervals)
        sr = 22050
        duration = 5.0
        t = np.linspace(0, duration, int(sr * duration))
        y_bpm = np.zeros_like(t)
        # Click every 0.5s (120 BPM)
        for i in range(0, int(duration / 0.5)):
            y_bpm[int(i * 0.5 * sr)] = 1.0
        sf.write(self.bpm_file, y_bpm, sr)
        
        # Create a 440 Hz sine wave (Note A)
        y_key = np.sin(2 * np.pi * 440 * t)
        sf.write(self.key_file, y_key, sr)

    def test_analyze_bpm(self):
        bpm = analyze_bpm(self.bpm_file)
        # librosa's beat tracking might be slightly off due to windowing, 
        # but it should be close to 120.
        self.assertAlmostEqual(bpm, 120.0, delta=5.0)

    def test_analyze_key(self):
        key = analyze_key(self.key_file)
        # Should detect "A"
        self.assertIn('A', key)

    def tearDown(self):
        # Clean up
        if os.path.exists(self.bpm_file):
            os.remove(self.bpm_file)
        if os.path.exists(self.key_file):
            os.remove(self.key_file)
        if os.path.exists(self.test_dir):
            os.rmdir(self.test_dir)

if __name__ == '__main__':
    unittest.main()
