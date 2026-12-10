import json
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import threshold_overlap_control

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / 'results/threshold-overlap-control-20261130/results.json'


class OverlapControlTests(unittest.TestCase):
    def test_partial_write_failure_preserves_previous_output_or_absence(self):
        real_open = io.open

        class PartialWriter:
            def __init__(self, stream):
                self.stream = stream
            def __getattr__(self, name):
                return getattr(self.stream, name)
            def __enter__(self):
                self.stream.__enter__()
                return self
            def __exit__(self, *args):
                return self.stream.__exit__(*args)
            def write(self, text):
                self.stream.write(text[:32])
                self.stream.flush()
                raise OSError('injected partial write failure')

        def fail_writes(*args, **kwargs):
            stream = real_open(*args, **kwargs)
            mode = kwargs.get('mode', args[1] if len(args) > 1 else 'r')
            return PartialWriter(stream) if mode.startswith('w') else stream

        for exists in (False, True):
            with self.subTest(exists=exists), tempfile.TemporaryDirectory() as folder:
                out = Path(folder) / 'result.json'
                if exists:
                    out.write_bytes(b'PRESERVE')
                stdout = io.StringIO()
                with mock.patch('io.open', side_effect=fail_writes), contextlib.redirect_stdout(stdout):
                    with self.assertRaisesRegex(OSError, 'injected partial write failure'):
                        threshold_overlap_control.run(ROOT, out, RECORD)
                self.assertEqual(stdout.getvalue(), '')
                if exists:
                    self.assertEqual(out.read_bytes(), b'PRESERVE')
                else:
                    self.assertFalse(out.exists())
                self.assertEqual(set(Path(folder).iterdir()), {out} if exists else set())

    def test_replace_failure_preserves_output_and_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'result.json'
            out.write_bytes(b'PRESERVE')
            stdout = io.StringIO()
            with mock.patch('os.replace', side_effect=OSError('injected replace failure')), contextlib.redirect_stdout(stdout):
                with self.assertRaisesRegex(OSError, 'injected replace failure'):
                    threshold_overlap_control.run(ROOT, out, RECORD)
            self.assertEqual(stdout.getvalue(), '')
            self.assertEqual(out.read_bytes(), b'PRESERVE')
            self.assertEqual(set(Path(folder).iterdir()), {out})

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
