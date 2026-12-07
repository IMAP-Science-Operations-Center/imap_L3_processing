import shutil
import tempfile
from pathlib import Path
from unittest import TestCase


class TempFileTestCase(TestCase):
    def setUp(self) -> None:
        self.temp_directory = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_directory)
