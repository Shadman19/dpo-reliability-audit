import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / 'results/threshold-overlap-control-20261130/results.json'


class OverlapControlTests(unittest.TestCase):
    def test_recorded_results_reproduced_in_both_python_modes(self):
        for optimized in (False, True):
            with self.subTest(optimized=optimized), tempfile.TemporaryDirectory() as folder:
                out = Path(folder) / 'result.json'
                result = subprocess.run([sys.executable, *(['-O'] if optimized else []), str(ROOT/'threshold_overlap_control.py'), '--repo', str(ROOT), '--out', str(out), '--check', str(RECORD)], text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads(out.read_text())
                self.assertEqual(data, json.loads(RECORD.read_text()))
                self.assertEqual(data['checks']['sqlite_count_groups'], 242)
                self.assertEqual(len(data['selections']), 120)
                self.assertEqual(data['reference']['without_train_text_overlap']['jailbreak_positives'], 75)

    def test_altered_recorded_count_fails_without_output_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'result.json'
            out.write_bytes(b'PRESERVE')
            data = json.loads(RECORD.read_text())
            data['selections'][0]['without_train_text_overlap']['false_positives'] += 1
            changed = Path(folder)/'changed.json'
            changed.write_text(json.dumps(data))
            result = subprocess.run([sys.executable, '-O', str(ROOT/'threshold_overlap_control.py'), '--repo', str(ROOT), '--out', str(out), '--check', str(changed)], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Recorded overlap control differs', result.stderr)
            self.assertEqual(result.stdout, '')
            self.assertEqual(out.read_bytes(), b'PRESERVE')
