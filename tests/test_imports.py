import unittest

class TestImports(unittest.TestCase):
    def test_import_torch(self):
        import torch
        self.assertIsNotNone(torch)

    def test_import_librosa(self):
        import librosa
        self.assertIsNotNone(librosa)

    def test_import_demucs(self):
        import demucs
        self.assertIsNotNone(demucs)

if __name__ == '__main__':
    unittest.main()
