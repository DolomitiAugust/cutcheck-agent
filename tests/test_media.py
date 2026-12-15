"""Integration tests that render and decode actual video, audio, and subtitles."""

import base64
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from imageio_ffmpeg import get_ffmpeg_exe

from cutcheck.media import frames, observe, render


class MediaTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "test clip"
        self.spec = {
            "duration": 1.5,
            "tone_hz": 440,
            "volume_db": -45,
            "motion": True,
            "sound": True,
            "pattern": 3,
        }

    def test_quiet_clip_is_audible_and_frames_are_real_jpegs(self):
        render(self.folder, self.spec, set())
        observed = observe(self.folder)
        self.assertTrue(observed["has_audio"])
        self.assertAlmostEqual(observed["rms_db"], -45, delta=1.0)
        self.assertGreater(observed["motion_score"], 0.5)
        self.assertEqual(observed["duration_s"], 1.5)
        self.assertEqual(observed["caption_end_s"], 1.4)
        early, late = frames(self.folder)
        self.assertNotEqual(early, late)
        for url in (early, late):
            prefix, data = url.split(",", 1)
            self.assertEqual(prefix, "data:image/jpeg;base64")
            jpeg = base64.b64decode(data, validate=True)
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))
            self.assertTrue(jpeg.endswith(b"\xff\xd9"))

    def test_joint_faults_and_rerender_in_place(self):
        render(self.folder, self.spec, {"mute", "freeze", "overflow"})
        bad = observe(self.folder)
        self.assertTrue(bad["has_audio"])
        self.assertEqual(bad["rms_db"], -100)
        self.assertLess(bad["motion_score"], 0.5)
        self.assertEqual(bad["caption_end_s"] - bad["duration_s"], 0.5)
        render(self.folder, self.spec, set())
        clean = observe(self.folder)
        render(self.folder, self.spec, set())
        self.assertEqual(clean, observe(self.folder))
        self.assertGreater(clean["rms_db"], -60)
        self.assertGreater(clean["motion_score"], 0.5)
        self.assertLess(clean["caption_end_s"], clean["duration_s"])

    def test_intentional_stillness_and_silence_are_observationally_identical(self):
        render(self.folder, self.spec, {"freeze", "mute"})
        faulty = observe(self.folder)
        render(self.folder, dict(self.spec, motion=False, sound=False), set())
        self.assertEqual(observe(self.folder), faulty)

    def test_missing_audio_is_distinct_from_silent_audio(self):
        render(self.folder, self.spec, {"mute"})
        video = self.folder / "clip.mp4"
        video_only = self.folder / "video_only.mp4"
        subprocess.run(
            [
                get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(video),
                "-an", "-c:v", "copy", str(video_only),
            ],
            check=True,
            timeout=30,
        )
        video_only.replace(video)
        observed = observe(self.folder)
        self.assertFalse(observed["has_audio"])
        self.assertEqual(observed["rms_db"], -100)

    def test_probe_reads_changed_subtitle_file(self):
        render(self.folder, self.spec, set())
        subtitles = self.folder / "captions.srt"
        text = subtitles.read_text(encoding="utf-8")
        subtitles.write_text(text.replace("00:00:00,750", "00:00:04,005", 1), encoding="utf-8")
        self.assertEqual(observe(self.folder)["caption_end_s"], 4.005)


if __name__ == "__main__":
    unittest.main()
