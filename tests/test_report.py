import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cutcheck.report import write_report


class ReportTests(unittest.TestCase):
    def render(self, rows, scores, **extra):
        with TemporaryDirectory() as root:
            folder = Path(root) / "results"
            write_report(folder, rows, {"scores": scores, **extra})
            return (folder / "report.html").read_text(encoding="utf-8")

    def test_empty_run(self):
        page = self.render([], [])
        self.assertIn("没有可统计的任务", page)
        self.assertNotIn("@@DATA@@", page)
        self.assertNotIn("@@SCORES@@", page)
        self.assertNotIn("@@ROUNDS@@", page)

    def test_policy_selection_uses_unsigned_counts(self):
        turn = dict(round=1, baseline=[4, -2, -10], selected="respect_brief",
                    candidates=[dict(change="respect_brief", validation=[5, 0, -8]),
                                dict(change="min_db=-110", validation=[6, 0, -6],
                                     regressions=["D02-1", "D01-2"]),
                                dict(change="check_captions", validation=[1, -1, -3])])
        page = self.render([], [], history=[turn], val_total=8)
        self.assertIn("<td>4 / 8</td><td>2</td><td>10</td>", page)
        self.assertIn("<td>5 / 8</td><td>0</td><td>8</td><td><b>采纳</b>", page)
        self.assertIn("未采纳", page)
        self.assertIn("开发集退步，拒绝", page)
        self.assertIn("D02-1、D01-2", page)
        self.assertIn("保留任务要求的静音或静帧", page)
        self.assertIn("captions.srt", page)

    def test_counts_observations_and_local_media(self):
        attack = '</script><img src=x onerror="alert(1)">'
        paths = ["media/a b/clip.mp4", None, "../secret.mp4",
                 "https://example.org/clip.mp4", r"\\share\clip.mp4"]
        steps = [{"action": "accept", "reason": attack, "media": path,
                  "observation": {"has_audio": False, "rms_db": -100.0},
                  "provider_reply": "not-for-report"} for path in paths]
        row = {"case_id": "T01", "policy": "tuned", "brief": {"duration": 2},
               "split": "test", "faults": ["mute"], "remaining": ["mute"],
               "steps": steps, "passed": False, "edits": 0}
        scores = [{"policy": attack, "split": "test", "total": 3, "passed": 2,
                   "clean": 0, "false_edits": 0, "faulty": 3, "fixed": 2, "edits": 4}]
        page = self.render([row], scores)
        self.assertIn("2 / 3", page)
        self.assertIn("66.7%", page)
        self.assertIn("<td>—</td>", page)
        self.assertNotIn("not-for-report", page)
        self.assertNotIn(attack, page)
        encoded = page.split('<script id="records" type="application/json">')[1].split("</script>")[0]
        saved = json.loads(encoded)["rows"][0]["steps"]
        self.assertEqual(saved[0]["reason"], attack)
        self.assertEqual(saved[0]["observation"]["rms_db"], -100.0)
        self.assertFalse(saved[0]["observation"]["has_audio"])
        self.assertEqual(saved[0]["media"], "media/a%20b/clip.mp4")
        self.assertTrue(all(s["media"] is None for s in saved[1:]))
