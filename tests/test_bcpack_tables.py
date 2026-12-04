from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


CODEC = Path(__file__).resolve().parents[1] / "runtime/xcrdapi/codec"


class BCPackTableTests(unittest.TestCase):
    def test_regenerate_all_measured_tables_without_a_probe(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            subprocess.run([sys.executable, CODEC / "gen_tables.py", output], cwd=output, check=True)
            expected = {f"bc{fmt}.rs" for fmt in (1, 3, 4, 5, 7)}
            self.assertEqual({file.name for file in output.iterdir()}, expected)
            for name in sorted(expected):
                with self.subTest(table=name):
                    # Git can check out the reference files with CRLF on Windows.
                    reference = (CODEC / "src/tables" / name).read_text(encoding="utf-8")
                    self.assertEqual((output / name).read_bytes(), reference.encode("utf-8"))
