"""The optional GPU path is tested without importing torch or fetching weights."""
import json
import sys
import unittest
from unittest.mock import MagicMock, patch

from cutcheck import qwen_gpu, vision


class GPUChooserTests(unittest.TestCase):
    def setUp(self):
        self.torch = MagicMock()
        self.hub = MagicMock()
        self.hf = MagicMock()
        modules = patch.dict(sys.modules, {
            "torch": self.torch, "modelscope": self.hub, "transformers": self.hf,
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.is_bf16_supported.return_value = True
        self.hub.snapshot_download.return_value = "/cloud/cache"
        self.processor = self.hf.AutoProcessor.from_pretrained.return_value
        self.loader = self.hf.Qwen3VLForConditionalGeneration.from_pretrained
        self.model = self.loader.return_value.to.return_value.eval.return_value
        ids = MagicMock(shape=(1, 320))
        self.processor.apply_chat_template.return_value.to.return_value = {"input_ids": ids}
        self.output = self.model.generate.return_value
        self.output.__getitem__.return_value.shape = (1, 17)
        self.processor.batch_decode.return_value = ['{"action":"accept","reason":"Ready"}']
        self.brief = {"duration": 2, "sound": True, "motion": True, "case_id": "hidden"}
        self.obs = {"rms_db": -18, "motion_score": 10, "duration_s": 2,
                    "caption_end_s": 1.9, "has_audio": True, "faults": ["hidden"]}
        self.frames = ["data:image/jpeg;base64,YQ==", "data:image/jpeg;base64,Yg=="]
        self.history = [{"action": "restore_audio", "reason": "Low RMS", "gold": "hidden"}]

    def test_cpu_aborts_before_download(self):
        self.torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(vision.VisionError, "GPU unavailable"):
            qwen_gpu.load()
        self.hub.snapshot_download.assert_not_called()
        self.loader.assert_not_called()

    def test_both_frames_no_labels_and_only_decode_new_tokens(self):
        choose = qwen_gpu.load()
        action, reason, usage = choose(self.brief, self.obs, self.frames, self.history, "Check sound")
        self.assertEqual((action, reason), ("accept", "Ready"))
        self.assertEqual(usage, {"prompt_tokens": 320, "completion_tokens": 17,
                                 "total_tokens": 337})
        self.loader.assert_called_once_with("/cloud/cache", dtype=self.torch.bfloat16,
                                            local_files_only=True)
        messages = self.processor.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[0]["content"], [{"type": "text", "text": vision._SYSTEM}])
        self.assertEqual([p["type"] for m in messages for p in m["content"]],
                         ["text", "text", "image", "image"])
        parts = messages[1]["content"]
        self.assertEqual([item["image"] for item in parts[1:]], self.frames)
        self.assertNotIn("hidden", parts[0]["text"])
        self.assertEqual(json.loads(parts[0]["text"])["skill"], "Check sound")
        self.output.__getitem__.assert_called_once_with((slice(None), slice(320, None)))
        self.assertIs(self.processor.batch_decode.call_args.args[0], self.output.__getitem__.return_value)
        self.assertFalse(self.model.generate.call_args.kwargs["do_sample"])
        choose(self.brief, self.obs, self.frames, [])
        self.hub.snapshot_download.assert_called_once_with(qwen_gpu.MODEL_ID)

    def test_hide_motion_preserves_images_and_original_observation(self):
        choose = qwen_gpu.load()
        choose(self.brief, self.obs, self.frames, [], hide_motion=True)
        messages = self.processor.apply_chat_template.call_args.args[0]
        self.assertNotEqual(messages[0]["content"][0]["text"], vision._SYSTEM)
        parts = messages[1]["content"]
        observed = json.loads(parts[0]["text"])["observation"]
        self.assertNotIn("motion_score", observed)
        self.assertIn("motion_score", self.obs)
        self.assertEqual(observed["rms_db"], -18)
        self.assertEqual([item["image"] for item in parts[1:]], self.frames)

    def test_fp16_fallback_and_invalid_output(self):
        self.torch.cuda.is_bf16_supported.return_value = False
        choose = qwen_gpu.load()
        self.assertIs(self.loader.call_args.kwargs["dtype"], self.torch.float16)
        self.processor.batch_decode.return_value = ['{"action":"run_shell","reason":"test"}']
        with self.assertRaises(vision.VisionError):
            choose(self.brief, self.obs, self.frames, [])

    def test_only_inline_images_and_no_retries(self):
        choose = qwen_gpu.load()
        with self.assertRaises(vision.VisionError):
            choose(self.brief, self.obs, [self.frames[0], "https://example.org"], [])
        self.model.generate.assert_not_called()
        self.model.generate.side_effect = RuntimeError("private path")
        with self.assertRaises(vision.VisionError) as exc:
            choose(self.brief, self.obs, self.frames, [])
        self.assertNotIn("private path", str(exc.exception))
        self.model.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
