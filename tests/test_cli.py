import unittest
from click.testing import CliRunner
import importlib.util

class TestCLI(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()
        # We need to import the CLI after it's created, but for now we expect it to fail
        try:
            from atypicway.cli import main
            self.cli = main
        except ImportError:
            self.cli = None

    def test_extract_command_exists(self):
        if self.cli is None:
            self.fail("CLI not implemented yet")
        
        result = self.runner.invoke(self.cli, ['extract', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('extract', result.output)

if __name__ == '__main__':
    unittest.main()
