"""The environment holds the sources and grades deliverables independently."""
import re
from pathlib import Path
from shutil import copyfile

from . import media

TOOLS = ("restore_audio", "restore_motion", "trim_captions")


def fingerprints(folder: Path):
    # Hash the compressed video and audio packets separately. Remuxing may
    # rewrite container metadata, so comparing the whole MP4 would be wrong.
    output = media._ffmpeg(
        "-loglevel", "error", "-i", str(folder / "clip.mp4"),
        "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
        "-f", "streamhash", "-hash", "sha256", "pipe:1",
    ).stdout.decode("ascii").splitlines()
    video, audio = (line.split("=")[-1] for line in output)
    return video, audio


def trim(text, duration):
    def clamp(match):
        h, m, s, ms = map(int, match.groups())
        t = 3600*h + 60*m + s + ms/1000
        return "--> " + media._timestamp(min(t, duration))
    return re.sub(r"-->\s*(\d+):(\d+):(\d+),(\d+)", clamp, text)


def edit(action: str, current: Path, master: Path, output: Path, duration: float):
    """Each tool edits one asset. It cannot consult the fault injection plan."""
    if action not in TOOLS:
        raise ValueError("Unknown edit")
    output.mkdir(parents=True, exist_ok=False)
    src = current / "clip.mp4"
    dst = output / "clip.mp4"
    captions = current / "captions.srt"
    if action == "trim_captions":
        copyfile(src, dst)
        text = captions.read_text(encoding="utf-8")
        (output / "captions.srt").write_text(trim(text, duration), encoding="utf-8")
        return
    # Input 0 is the current delivery and input 1 the untouched source.
    audio = action == "restore_audio"
    media._ffmpeg(
        "-loglevel", "error", "-i", str(src), "-i", str(master / "clip.mp4"),
        "-map", "0:v:0" if audio else "1:v:0",
        "-map", "1:a:0" if audio else "0:a:0",
        "-c", "copy", "-movflags", "+faststart", str(dst),
    )
    copyfile(captions, output / "captions.srt")


def valid_captions(folder, master, duration):
    """Independent parser for the two-cue fixtures, not a general SRT validator."""
    def read(path):
        return (path / "captions.srt").read_text(encoding="utf-8-sig").strip().split("\n\n")

    def to_ms(stamp):
        h, m, s, ms = map(int, re.split(r"[:,]", stamp))
        return ((h*60 + m)*60 + s)*1000 + ms

    cues, expected = read(folder), read(master)
    if len(cues) != len(expected):
        return False
    prev = 0
    try:
        for cue, original in zip(cues, expected):
            idx, times, content = cue.split("\n", 2)
            old_idx, _, old_content = original.split("\n", 2)
            start, end = map(to_ms, times.split(" --> "))
            if (idx, content) != (old_idx, old_content) or not (
                prev <= start < end <= round(duration * 1000)
            ):
                return False
            prev = end
    except ValueError:
        return False
    return True


class Lab:
    """One run owns all artifacts. Cache only identical physical transitions."""

    def __init__(self, folder):
        self.folder = folder
        self.masters = {}
        self.initial = {}
        self.cache = {}
        self.signatures = {}
        self.readings = {}

    def observe(self, path):
        if path not in self.readings:
            self.readings[path] = media.observe(path)
        return self.readings[path].copy()

    def _signature(self, path):
        if path not in self.signatures:
            self.signatures[path] = fingerprints(path)
        return self.signatures[path]

    def grade(self, task, path):
        master = self.masters[task.family]
        ref_video, ref_audio = self._signature(master)
        video, audio = self._signature(path)
        remaining = []
        if audio != ref_audio:
            remaining.append("mute")
        if video != ref_video:
            remaining.append("freeze")
        if not valid_captions(path, master, task.spec["duration"]):
            remaining.append("overflow")
        return remaining

    def start(self, task):
        if task.family not in self.masters:
            master = self.folder / "media" / task.family / "master"
            media.render(master, task.spec, set())
            self.masters[task.family] = master
        if task.case_id not in self.initial:
            path = self.masters[task.family]
            if task.faults:
                path = self.folder / "media" / task.case_id / "input"
                media.render(path, task.spec, set(task.faults))
            # Reject a broken fixture instead of silently counting an easy pass.
            if set(self.grade(task, path)) != set(task.faults):
                raise RuntimeError(f"Fixture failed injection audit: {task.case_id}")
            self.initial[task.case_id] = path
        return self.initial[task.case_id]

    def apply(self, task, path, action):
        key = (path, action)
        if key not in self.cache:
            out = self.folder / "media" / task.case_id / f"edit-{len(self.cache):03}"
            edit(action, path, self.masters[task.family], out, self.observe(path)["duration_s"])
            self.cache[key] = out
        return self.cache[key]
