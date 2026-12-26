import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestVisdocReport(unittest.TestCase):
    def test_page_scores_are_counted_once(self):
        for version in ("v2", "v3"):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                visdoc = root / "visdoc"
                visdoc.mkdir()
                for name, score in [
                    ("ViDoSeek-page", 0.2),
                    ("MMLongBench-page-fixed", 0.6),
                    ("MMLongBench-page", 0.1),
                    ("ViDoSeek-doc", 1.0),
                ]:
                    (visdoc / f"{name}_score.json").write_text(
                        json.dumps({"ndcg_linear@5": score})
                    )

                # Fill in the experiment configuration, as a leaderboard submitter would.
                script = Path(__file__).with_name(f"report_score_{version}.py")
                source = script.read_text(encoding="utf-8")
                config = [{"path": tmp, "metadata": {"model_name": "test"}}]
                prefix, _, rest = source.rpartition("EXPERIMENTS = [")
                configured = root / script.name
                configured.write_text(
                    prefix + f"EXPERIMENTS = {config!r}" + rest.split("\n]", 1)[1],
                    encoding="utf-8",
                )
                output = subprocess.check_output(
                    [sys.executable, configured], text=True
                )
                scores = json.loads((root / "test.json").read_text())["metrics"][
                    "visdoc"
                ]
                self.assertEqual(scores["ViDoSeek-page-fixed"]["ndcg_linear@5"], 0.2)
                self.assertEqual(scores["MMLongBench-page-fixed"]["ndcg_linear@5"], 0.6)
                self.assertIn("0.6000 (from 3 datasets)", output)
                self.assertNotIn("NOT_FOUND_IN_RESULTS", output)
