"""A family is one brief. Never split its variants across partitions."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    case_id: str
    split: str
    spec: dict
    faults: tuple[str, ...]

    @property
    def family(self):
        return self.case_id.split("-")[0]

    @property
    def brief(self):
        # The policy sees the contract, not the data generator or the labels.
        return {k: self.spec[k] for k in ("sound", "motion", "duration")}


# family, split, sound, motion, target dBFS, seconds
BRIEFS = (
    ("D01", "dev", True, True, -18, 2.0),
    ("D02", "dev", False, True, -20, 1.6),
    ("D03", "dev", True, False, -24, 2.4),
    ("D04", "dev", True, True, -42, 1.8),
    ("V01", "val", False, True, -18, 1.8),
    ("V02", "val", True, False, -21, 2.2),
    ("V03", "val", True, True, -39, 2.6),
    ("T01", "test", True, True, -20, 2.2),
    ("T02", "test", False, True, -24, 2.8),
    ("T03", "test", True, False, -26, 1.6),
    ("T04", "test", True, True, -45, 3.0),
    ("T05", "test", False, False, -18, 2.0),
)


def tasks(split, challenge=None):
    if challenge is not None and split != "test":
        raise ValueError("Challenge only replaces the test partition")
    briefs = BRIEFS
    if challenge is not None:
        # Predeclared stress distribution: quieter sources and new durations.
        # No refitting, fixed assignment of edit types to each brief.
        import random
        rng = random.Random(challenge)
        briefs = tuple(
            (f"H{i:02d}", "test", sound, motion, rng.randint(-70, -35),
             rng.choice([1.55, 1.95, 2.25, 2.55, 2.95]))
            for i, (sound, motion) in enumerate(
                [(True, True), (True, False), (False, True), (True, True),
                 (False, False), (True, False)], start=1
            )
        )
    for i, (key, part, sound, motion, level, seconds) in enumerate(briefs):
        if split != part:
            continue
        spec = dict(duration=seconds, sound=sound, motion=motion, pattern=i,
                    tone_hz=360 + 40 * i, volume_db=level)
        if challenge is not None:
            spec.update(pattern=rng.randrange(12), tone_hz=rng.randint(400, 1300))
        variants = {0: (), 3: ("overflow",)}
        if sound:
            variants[1] = ("mute",)
        if motion:
            variants[2] = ("freeze",)
        if sound and motion:
            variants[4] = ("mute", "freeze")
            # Hard case never used to fit or select checks.
            if split == "test":
                variants[5] = ("mute", "freeze", "overflow")
        for idx, faults in sorted(variants.items()):
            yield Task(f"{key}-{idx}", part, spec.copy(), faults)
