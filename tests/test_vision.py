"""No API key, server or network required."""

import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from cutcheck.vision import VisionError, choose


ENV = {
    "CUTCHECK_API_KEY": "dummy-secret",
    "CUTCHECK_MODEL": "vision-test",
    "CUTCHECK_BASE_URL": "https://example.invalid/v1/",
}
BRIEF = {"sound": True, "motion": True, "duration": 2.0, "hidden": "expected mute"}
OBS = {"duration_s": 2.0, "rms_db": -100, "motion_score": 2.1, "caption_end_s": 1.9,
       "has_audio": True, "faults": ["mute"]}
FRAMES = ["data:image/jpeg;base64,YQ==", "data:image/jpeg;base64,Yg=="]
HISTORY = [{"action": "trim_captions", "reason": "Too late", "gold": "restore_audio"}]
GOOD = '{"action":"restore_audio","reason":"Required audio is silent."}'


class VisionTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, ENV)
        env.start()
        self.addCleanup(env.stop)
        opener = patch("cutcheck.vision.build_opener")
        self.opener = opener.start()
        self.addCleanup(opener.stop)
        self.send = self.opener.return_value.open
        self.read = self.send.return_value.__enter__.return_value.read

    def reply(self, content, **kwargs):
        obj = {"choices": [{"message": {"content": content}}], **kwargs}
        self.read.return_value = json.dumps(obj).encode()

    def call(self):
        return choose(BRIEF, OBS, FRAMES, HISTORY, skill="Check sound.")

    def test_request_observations_only(self):
        self.reply(GOOD, usage={"prompt_tokens": 90, "completion_tokens": 17, "extra": 0})
        self.assertEqual(self.call(), ("restore_audio", "Required audio is silent.",
                                      {"prompt_tokens": 90, "completion_tokens": 17}))
        req = self.send.call_args.args[0]
        self.assertEqual(req.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer dummy-secret")
        self.assertNotIn(b"dummy-secret", req.data)
        self.assertEqual(self.send.call_args.kwargs["timeout"], 30)
        body = json.loads(req.data)
        self.assertEqual(body["model"], "vision-test")
        parts = body["messages"][1]["content"]
        self.assertEqual([p["image_url"]["url"] for p in parts[1:]], FRAMES)
        state = json.loads(parts[0]["text"])
        self.assertEqual(state["skill"], "Check sound.")
        self.assertNotIn("hidden", state["brief"])
        self.assertNotIn("faults", state["observation"])
        self.assertNotIn("gold", state["history"][0])
        self.assertIsNone(self.opener.call_args.args[0].redirect_request())

    def test_missing_usage_and_secret_redaction(self):
        os.environ["CUTCHECK_BASE_URL"] = "http://127.0.0.1:1234/v1"
        self.reply('{"action":"accept","reason":"dummy-secret"}')
        self.assertEqual(self.call(), ("accept", "[redacted]", {}))

    def test_invalid_model_decision_must_not_be_treated_as_accept(self):
        for content in (None, "accept", "[]", "{}", '{"action":"accept","reason":" "}',
                        '{"action":"exec","reason":"bad"}',
                        '{"action":"accept","reason":"ok","command":"bad"}',
                        '{"action":"accept","action":"trim_captions","reason":"ok"}'):
            with self.subTest(content=content), self.assertRaises(VisionError):
                self.reply(content)
                self.call()

    def test_invalid_endpoint(self):
        for base in ("http://example.invalid/v1", "https://example.invalid/no-version",
                     "https://user@example.invalid/v1", "https://example.invalid/v1?key=bad",
                     "https://example.invalid:bad/v1"):
            with self.subTest(base=base), self.assertRaises(VisionError):
                os.environ["CUTCHECK_BASE_URL"] = base
                self.call()
        self.send.assert_not_called()

    def test_missing_key(self):
        del os.environ["CUTCHECK_API_KEY"]
        with self.assertRaises(VisionError):
            self.call()
        self.send.assert_not_called()

    def test_no_remote_images(self):
        with self.assertRaises(VisionError):
            choose(BRIEF, OBS, [FRAMES[0], "https://example.invalid/img"], [])
        self.send.assert_not_called()

    def test_errors_do_not_leak_or_retry(self):
        errors = [URLError("dummy-secret"), TimeoutError("dummy-secret"),
                  HTTPError("https://example.invalid", 302, "dummy-secret", {}, None)]
        for error in errors:
            self.send.side_effect = error
            with self.subTest(error=type(error)), self.assertRaises(VisionError) as result:
                self.call()
            self.assertNotIn("dummy-secret", str(result.exception))
        self.assertEqual(self.send.call_count, len(errors))


if __name__ == "__main__":
    unittest.main()
