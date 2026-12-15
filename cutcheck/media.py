"""Tiny, reproducible MP4 + SRT fixtures and label-blind media probes.

All media are synthesized locally. No model, font, network or ffprobe needed.
The probes are for these short test clips, not arbitrary long-form media.
"""

import base64
import math
from pathlib import Path
import re
import subprocess

from imageio_ffmpeg import get_ffmpeg_exe


FPS = 20
PIXELS = 80 * 46


def _ffmpeg(*args: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-nostats", *args],
        capture_output=True,
        timeout=30,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-1200:])
    return proc


def _timestamp(seconds: float) -> str:
    minutes, ms = divmod(round(seconds * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{ms // 1000:02},{ms % 1000:03}"


def render(folder: Path, spec: dict, faults: set[str]) -> None:
    """Render the current state from scratch, including any unresolved faults."""
    unknown = set(faults) - {"mute", "freeze", "overflow"}
    if unknown:
        raise ValueError(f"Unknown faults: {sorted(unknown)}")
    folder.mkdir(parents=True, exist_ok=True)
    duration = round(float(spec["duration"]) * FPS) / FPS
    pattern = int(spec["pattern"]) % 12
    # A repeated first frame keeps the same stream length as a moving clip.
    video = f"testsrc2=size=320x180:rate={FPS},hue=h={pattern * 30}"
    if pattern % 2:
        video += ",hflip"
    if not spec["motion"] or "freeze" in faults:
        video += ",loop=loop=-1:size=1:start=0"

    # A sine with peak A has RMS A / sqrt(2). Silence retains an AAC stream.
    wave = "0"
    if spec["sound"] and "mute" not in faults:
        amplitude = math.sqrt(2) * 10 ** (float(spec["volume_db"]) / 20)
        wave = f"{amplitude}*sin(2*PI*{int(spec['tone_hz'])}*t)"
    _ffmpeg(
        "-y", "-f", "lavfi", "-i", video,
        "-f", "lavfi", "-i", f"aevalsrc={wave}:s=16000",
        "-t", str(duration),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "17",
        "-threads:v", "1", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart",
        str(folder / "clip.mp4"),
    )
    end = duration + (0.5 if "overflow" in faults else -0.1)
    captions = (
        f"1\n00:00:00,000 --> {_timestamp(duration / 2)}\nColor study\n\n"
        f"2\n{_timestamp(duration / 2)} --> {_timestamp(end)}\nFinal panel\n"
    )
    (folder / "captions.srt").write_text(captions, encoding="utf-8")


def _caption_end(path: Path) -> float:
    # Inspect all cues; the last one in file order need not finish last.
    ends = re.findall(
        r"-->\s*(\d+):(\d{2}):(\d{2}),(\d{3})\b",
        path.read_text(encoding="utf-8-sig"),
    )
    if not ends:
        raise ValueError("No SRT end times found")
    return max(
        int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
        for h, m, s, ms in ends
    )


def observe(folder: Path) -> dict:
    """Measure the files alone. No case ID, spec or fault labels are read.

    Duration is the decoded frame count at 20 Hz. Motion is the mean absolute
    8-bit luma change from frame 0 to three later frames, in [0, 255].
    Audio RMS is in dBFS, clipped at -100 for silence or a missing track.
    """
    proc = _ffmpeg(
        "-threads", "1", "-i", str(folder / "clip.mp4"), "-filter_threads", "1",
        "-map", "0:v:0", "-vf", f"fps={FPS},scale=80:46,format=gray",
        "-c:v", "rawvideo", "-threads:v", "1", "-f", "rawvideo", "pipe:1",
        "-map", "0:a:0?", "-af",
        "astats=reset=0:measure_perchannel=none:measure_overall=RMS_level",
        "-f", "null", "-",
    )
    raw = proc.stdout
    count, remainder = divmod(len(raw), PIXELS)
    if count < 2 or remainder:
        raise ValueError("Expected at least two complete video frames")
    first = raw[:PIXELS]
    probes = (count // 3, 2 * count // 3, count - 1)
    motion = sum(
        abs(pixel - raw[index * PIXELS + offset])
        for index in probes
        for offset, pixel in enumerate(first)
    ) / (PIXELS * len(probes))

    log = proc.stderr.decode("utf-8", errors="replace")
    has_audio = bool(re.search(r"Stream #0:\d+.*Audio:", log))
    reading = re.search(r"RMS level dB:\s*(-inf|[-+]?\d+(?:\.\d+)?)", log)
    if has_audio and not reading:
        raise ValueError("Missing audio RMS measurement")
    rms = max(-100.0, float(reading[1])) if reading else -100.0
    return {
        "duration_s": count / FPS,
        "rms_db": round(rms, 3),
        "motion_score": round(motion, 4),
        "caption_end_s": _caption_end(folder / "captions.srt"),
        "has_audio": has_audio,
    }


def frames(folder: Path) -> list[str]:
    """Return early and late decoded JPEGs as data URLs for a vision model."""
    proc = _ffmpeg(
        "-threads", "1", "-i", str(folder / "clip.mp4"),
        "-vf", "fps=4", "-c:v", "mjpeg", "-threads:v", "1",
        "-q:v", "3", "-f", "image2pipe", "pipe:1",
    )
    images = re.findall(rb"\xff\xd8.*?\xff\xd9", proc.stdout, re.DOTALL)
    if len(images) < 2:
        raise ValueError("Expected at least two JPEG frames")
    return [
        "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        for image in (images[0], images[-1])
    ]
