import unittest
import os
import numpy as np
import soundfile as sf
from atypicway.audio import load_audio

class TestAudioLoading(unittest.TestCase):
    def setUp(self):
        self.test_dir = 'tests/data'
        os.makedirs(self.test_dir, exist_ok=True)
        self.valid_wav = os.path.join(self.test_dir, 'test.wav')
        self.invalid_file = os.path.join(self.test_dir, 'nonexistent.wav')
        self.unsupported_file = os.path.join(self.test_dir, 'test.txt')
        
        # Create a valid WAV file (1 second of silence)
        samplerate = 44100
        data = np.zeros(samplerate)
        sf.write(self.valid_wav, data, samplerate)
        
        # Create an unsupported file
        with open(self.unsupported_file, 'w') as f:
            f.write('not an audio file')

    def test_load_valid_audio(self):
        y, sr = load_audio(self.valid_wav)
        self.assertIsNotNone(y)
        self.assertEqual(sr, 44100)

    def test_load_nonexistent_file(self):
        with self.assertRaises(FileNotFoundError):
            load_audio(self.invalid_file)

    def test_load_unsupported_format(self):
        with self.assertRaises(ValueError):
            load_audio(self.unsupported_file)

    def tearDown(self):
        # Clean up test files
        if os.path.exists(self.valid_wav):
            os.remove(self.valid_wav)
        if os.path.exists(self.unsupported_file):
            os.remove(self.unsupported_file)
        if os.path.exists(self.test_dir):
            os.rmdir(self.test_dir)

if __name__ == '__main__':
    unittest.main()
