import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from soarm101_pi05 import cleaning, cli
from tests.test_clean_dataset import episode


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.raw = base / "raw"
        self.raw.mkdir()
        self.work = base / "out"
        self.file = self.work / "review.json"
        self.config = base / "cfg.json"
        self.config.write_text(
            json.dumps(
                {
                    "version": 1,
                    "dataset": {"root": str(self.raw), "cameras": ["a", "b"]},
                    "output_dir": str(self.work),
                }
            )
        )
        features = {}
        row = {}
        for name in ("a", "b"):
            key = "observation.images." + name
            features[key] = {"dtype": "video"}
            (self.raw / key).touch()
            for k in ("chunk_index", "file_index"):
                row[f"videos/{key}/{k}"] = 0
        groups = {0: (episode(range(60)), row, "task")}
        info = {"features": features, "video_path": "{video_key}", "total_frames": 60}
        mock = patch.object(cleaning, "read", return_value=(info, groups))
        mock.start()
        self.addCleanup(mock.stop)
        self.invoke("run")

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()):
            cli.execute(cli.parser().parse_args([*args, "--config", str(self.config)]))

    def test_resume(self):
        self.invoke("review", "--episode", "0", "--decision", "keep", "--start", "2")
        before = self.file.read_bytes()
        self.invoke("plan")
        self.assertEqual(before, self.file.read_bytes())
        with patch.object(cleaning, "export") as export:
            export.side_effect = RuntimeError("called")
            with self.assertRaisesRegex(RuntimeError, "called"):
                self.invoke("run")
        self.invoke("review", "--episode", "0", "--decision", "review")
        self.invoke("run")
        with self.assertRaisesRegex(ValueError, "Review every"):
            self.invoke("export")

    def test_invalid_bounds(self):
        before = self.file.read_bytes()
        with self.assertRaises(ValueError):
            self.invoke(
                "review", "--episode", "0", "--decision", "keep", "--stop", "61"
            )
        self.assertEqual(before, self.file.read_bytes())

    def test_empty_and_source_guard(self):
        self.invoke("review", "--episode", "0", "--decision", "exclude")
        with self.assertRaisesRegex(ValueError, "Empty export"):
            self.invoke("run")
        with self.assertRaises(ValueError):
            self.invoke("plan", "--output-dir", str(self.raw))
        (self.raw / "meta").mkdir()
        (self.raw / "meta" / "change").write_bytes(b"updated")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            self.invoke("run")
