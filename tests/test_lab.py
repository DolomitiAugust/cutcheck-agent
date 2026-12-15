import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cutcheck.environment import Lab, valid_captions
from cutcheck.policies import Rules, fit
from cutcheck.report import write_report
from cutcheck.runner import episode, summarize
from cutcheck.tasks import tasks
from cutcheck.vision import VisionError


class DesignTests(unittest.TestCase):
    def test_partitions_and_privacy(self):
        groups = [list(tasks(s)) for s in ("dev", "val", "test")]
        self.assertEqual(list(map(len, groups)), [16, 11, 20])
        seen = set()
        for group in groups:
            families = {t.family for t in group}
            self.assertFalse(seen & families)
            seen.update(families)
            for task in group:
                self.assertEqual(set(task.brief), {"duration", "sound", "motion"})
                self.assertFalse("mute" in task.faults and not task.brief["sound"])
                self.assertFalse("freeze" in task.faults and not task.brief["motion"])
        self.assertEqual(list(tasks("test", 99)), list(tasks("test", 99)))
        with self.assertRaises(ValueError):
            list(tasks("val", 99))

    def test_selection_guard_can_reject_a_higher_validation_score(self):
        # This small stub isolates the optimizer from multimedia I/O.
        def evaluate(rules, split):
            self.assertIn(split, {"dev", "val"})
            if split == "val":
                return [dict(case_id="V", passed=rules.check_captions, edits=0, faults=[])]
            return [dict(case_id="D1", passed=not rules.check_captions, faults=[],
                         edits=0, brief={"sound": True, "motion": True},
                         steps=[{"observation": {"rms_db": -20}}], remaining=[]),
                    dict(case_id="D2", passed=rules.check_captions, faults=["overflow"],
                         edits=0, brief={"sound": True, "motion": True}, remaining=["overflow"])]
        self.assertTrue(fit(evaluate, guard=False)[0].check_captions)
        current, history = fit(evaluate)
        self.assertFalse(current.check_captions)
        self.assertEqual(history[0]["candidates"][0]["regressions"], ["D1"])

    def test_saved_counts_can_be_rebuilt(self):
        for name in ("main", "stress"):
            root = Path(__file__).resolve().parents[1] / "examples"
            rows = [json.loads(line) for line in
                    (root / f"{name}.jsonl").read_text(encoding="utf8").splitlines()]
            summary = json.loads((root / f"{name}.json").read_text(encoding="utf8"))
            self.assertEqual(summarize(rows), summary["scores"])
            self.assertEqual(len(rows), len({(r["case_id"], r["policy"]) for r in rows}))
            for row in rows:
                self.assertLessEqual(row["edits"], summary["budget"])
                self.assertEqual(row["passed"], row["accepted"] and not row["remaining"])


class LoopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.lab = Lab(self.folder)
        self.cases = {t.case_id: t for t in tasks("test")}
        self.rules = Rules(True, -60, True)

    def test_each_tool_changes_one_stream(self):
        task = self.cases["T01-5"]
        current = self.lab.start(task)
        for action, remaining in [
            ("restore_audio", ["freeze", "overflow"]),
            ("restore_motion", ["overflow"]),
            ("trim_captions", []),
        ]:
            current = self.lab.apply(task, current, action)
            self.assertEqual(self.lab.grade(task, current), remaining)
        master = self.lab.masters[task.family]
        (current / "captions.srt").write_text("", encoding="utf8")
        self.assertFalse(valid_captions(current, master, task.spec["duration"]))

    def test_repair_budget(self):
        task = self.cases["T01-5"]
        row = episode(self.lab, task, "tuned", self.rules)
        self.assertEqual(row["remaining"], ["overflow"])
        self.assertEqual(row["steps"][-1]["action"], "stop")
        self.assertFalse(row["passed"])
        self.assertTrue(episode(self.lab, task, "tuned", self.rules, 3)["passed"])

    def test_legitimate_silence(self):
        task = self.cases["T02-0"]
        result = episode(self.lab, task, "tuned", self.rules)
        self.assertTrue(result["passed"])
        self.assertEqual(result["edits"], 0)
        naive = episode(self.lab, task, "naive", Rules())
        self.assertFalse(naive["passed"])
        self.assertEqual(summarize([naive])[0]["false_edits"], 1)

    def test_portable_report_embeds_actual_media(self):
        result = episode(self.lab, self.cases["T01-4"], "tuned", self.rules)
        write_report(self.folder, [result], {"scores": summarize([result])}, portable=True)
        page = (self.folder / "report.html").read_text(encoding="utf8")
        obj = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
        for step in result["steps"]:
            path = step["media"]
            encoded = obj["blobs"][obj["lookup"][path]]
            self.assertEqual(base64.b64decode(encoded.split(",", 1)[1]),
                             (self.folder / path).read_bytes())

    @patch("cutcheck.runner.vision.choose")
    def test_model_calls_are_bounded_and_errors_are_failures(self, choose):
        choose.return_value = ("restore_audio", "demo", {})
        row = episode(self.lab, self.cases["T01-1"], "vision_skill", self.rules, 1)
        self.assertFalse(row["passed"])
        self.assertEqual(choose.call_count, 2)
        self.assertIn("-60", choose.call_args.args[-1])
        choose.side_effect = VisionError("Invalid response")
        row = episode(self.lab, self.cases["T01-0"], "vision")
        self.assertEqual(row["error"], "Invalid response")
        self.assertFalse(row["passed"])
