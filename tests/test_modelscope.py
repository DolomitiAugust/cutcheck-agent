"""No network, credit, GPU or real token is used in these checks."""
import contextlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from cutcheck import modelscope, vision
from cutcheck.__main__ import main

TEST_KEY = "ms-test-value-only"


def response(action, reason="a decision"):
    content = json.dumps(dict(action=action, reason=reason))
    return json.dumps(dict(choices=[{"message": {"content": content}}],
                           usage={"total_tokens": 42})).encode("utf-8")


class ModelScopeTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name) / "test"
        opener = patch("cutcheck.vision.build_opener")
        self.send = opener.start().return_value.open
        self.addCleanup(opener.stop)
        self.read = self.send.return_value.__enter__.return_value.read

    def test_one_blind_decision_repair_and_replay(self):
        self.read.return_value = response("restore_motion", TEST_KEY + " <strong>freeze</strong>")
        r = modelscope.probe(self.out, TEST_KEY)
        self.assertEqual(r["remaining"], [])
        self.assertLess(r["before"]["motion_score"], 0.5)
        self.assertGreater(r["after"]["motion_score"], 0.5)
        self.assertEqual(self.send.call_count, 1)
        req = self.send.call_args.args[0]
        self.assertEqual(req.full_url, "https://api-inference.modelscope.cn/v1/chat/completions")
        body = json.loads(req.data)
        self.assertEqual(body["model"], "Qwen/Qwen3.5-35B-A3B")
        self.assertNotIn("response_format", body)
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        parts = body["messages"][1]["content"]
        state = json.loads(parts[0]["text"])
        self.assertNotIn("motion_score", state["observation"])
        self.assertNotIn("T01-2", parts[0]["text"])
        self.assertEqual([p["type"] for p in parts], ["text", "image_url", "image_url"])
        self.assertNotIn(TEST_KEY, (self.out / "probe.json").read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(StringIO()):
            modelscope.main(["--replay", str(self.out)])
        html = (self.out / "probe.html").read_text(encoding="utf-8")
        self.assertNotIn(TEST_KEY, html)
        self.assertNotIn("<strong>", html)
        self.assertEqual(html.count("data:video/mp4;base64,"), 2)
        self.assertEqual(self.send.call_count, 1)
        with self.assertRaises(FileExistsError):
            modelscope.probe(self.out, TEST_KEY)
        self.assertEqual(self.send.call_count, 1)

    def test_bad_request_not_retried_or_treated_as_a_pass(self):
        self.send.side_effect = HTTPError("https://example.org", 429, TEST_KEY, {}, None)
        result = modelscope.probe(self.out, TEST_KEY)
        self.assertIn("429", result["error"])
        self.assertNotIn(TEST_KEY, str(result))
        self.assertNotIn("action", result)
        self.assertFalse((self.out / "probe.html").exists())
        self.assertEqual(self.send.call_count, 1)

    def test_invalid_token(self):
        for bad in ("", "Bearer test", "ms-a", "ms-test string value"):
            with self.assertRaises(ValueError):
                modelscope.probe(self.out, bad)
        self.send.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_parse_prefix_and_single_fence(self):
        raw = '<think>analysis</think>\n' + chr(96)*3 + 'json\n{"action":"accept","reason":"ok"}\n' + chr(96)*3
        self.assertEqual(vision.parse_decision(raw), ("accept", "ok"))
        with self.assertRaises(vision.VisionError):
            vision.parse_decision(raw + '{"action":"accept","reason":"extra"}')

    def run_cli(self, *options):
        with contextlib.redirect_stdout(StringIO()), contextlib.redirect_stderr(StringIO()):
            return main(["--out", str(self.out), "--frozen", "examples/main.json",
                         "--case", "T01-2", *options])

    @patch("cutcheck.modelscope.prompt_token")
    def test_guard_before_auth(self, prompt):
        for args in ([], ["--max-calls", "1"], ["--max-calls", "5"]):
            with self.assertRaises(SystemExit):
                self.run_cli("--modelscope", *args)
        prompt.assert_not_called()
        self.send.assert_not_called()
        self.assertFalse(self.out.exists())

    @patch("cutcheck.modelscope.prompt_token", return_value=TEST_KEY)
    def test_paired_calls_stop_on_first_error(self, prompt):
        self.send.side_effect = HTTPError("https://example.org", 401, TEST_KEY, {}, None)
        self.assertEqual(self.run_cli("--modelscope", "--max-calls", "6"), 1)
        self.assertEqual(self.send.call_count, 1)
        report = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(report["complete"])
        self.assertEqual(report["decisions_attempted"], 1)
        self.assertIsNone(report["tokens_reported"])
        self.assertNotIn(TEST_KEY, str(report))

    @patch("cutcheck.modelscope.prompt_token", return_value=TEST_KEY)
    def test_two_policies_share_budget_and_observe_distinct_skills(self, prompt):
        self.read.side_effect = [response("restore_motion"), response("accept")] * 2
        self.assertEqual(self.run_cli("--modelscope", "--max-calls", "6", "--hide-motion"), 0)
        report = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue(report["complete"])
        self.assertEqual(report["tokens_reported"], 168)
        self.assertEqual(report["decisions_attempted"], 4)
        self.assertEqual(report["decision_limit"], 6)
        records = [json.loads(json.loads(call.args[0].data)["messages"][1]["content"][0]["text"])
                   for call in self.send.call_args_list]
        self.assertTrue(all("motion_score" not in d["observation"] for d in records))
        self.assertEqual(records[0]["skill"], "")
        self.assertIn("-60", records[2]["skill"])

    @patch("cutcheck.qwen_gpu.load")
    def test_gpu_backend_has_no_network_client(self, load):
        load.return_value.return_value = ("accept", "unrepaired", {})
        self.assertEqual(self.run_cli("--qwen-gpu", "--hide-motion"), 0)
        self.send.assert_not_called()
        self.assertTrue(load.return_value.call_args.kwargs["hide_motion"])
        self.assertEqual(load.return_value.call_count, 2)
