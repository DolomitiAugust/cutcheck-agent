"""Interpretable tool policies. No reference media or fault labels here."""
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Rules:
    respect_brief: bool = False
    min_db: int = -35
    check_captions: bool = False

    def choose(self, brief, obs):
        audio_check = brief["sound"] or not self.respect_brief
        motion_check = brief["motion"] or not self.respect_brief
        if audio_check and (not obs["has_audio"] or obs["rms_db"] < self.min_db):
            return "restore_audio", f"音轨缺失或电平低于 {self.min_db} dBFS"
        if motion_check and obs["motion_score"] < 0.5:
            return "restore_motion", "帧差低于 0.5，检查是否错误定格"
        if self.check_captions and obs["caption_end_s"] > obs["duration_s"] + 0.02:
            return "trim_captions", "字幕终点超过视频时长，允许 20 毫秒容差"
        return "accept", "已启用的检查均通过"

    def to_text(self):
        scope = "只检查任务要求的声音和运动" if self.respect_brief else "检查声音和运动"
        tail = "字幕不能晚于视频结束超过 0.02 秒。" if self.check_captions else ""
        return (f"{scope}。音频低于 {self.min_db} dBFS 或无音轨时恢复音频，"
                f"帧差低于 0.5 时恢复画面。{tail}修复后重新检查。")


def proposals(current, dev):
    """Propose one edit per observed failure class, never inspect test cases."""
    failed = [r for r in dev if not r["passed"] or (not r["faults"] and r["edits"])]
    if not current.respect_brief and any(
        (not r["brief"]["sound"] or not r["brief"]["motion"]) for r in failed
    ):
        yield "respect_brief", replace(current, respect_brief=True)
    if not current.check_captions and any("overflow" in r["remaining"] for r in failed):
        yield "check_captions", replace(current, check_captions=True)
    if current.min_db == -35 and any(
        r["brief"]["sound"] and not r["faults"] and
        r["steps"][0]["observation"]["rms_db"] < current.min_db for r in failed
    ):
        # Two genuinely competing thresholds, including one that can erase recall.
        for threshold in (-60, -110):
            yield f"min_db={threshold}", replace(current, min_db=threshold)


def objective(rows):
    """Maximize exact successes, then minimize edits on clean cases, then cost."""
    return (sum(r["passed"] for r in rows),
            -sum(not r["faults"] and r["edits"] > 0 for r in rows),
            -sum(r["edits"] for r in rows))


def regressions(before, after):
    """Return stable IDs of previously passing tasks that now fail."""
    ok = {r["case_id"] for r in after if r["passed"]}
    return sorted(r["case_id"] for r in before if r["passed"] and r["case_id"] not in ok)


def fit(evaluate, guard=True):
    """evaluate(rules, split) is restricted to dev and val during selection."""
    current = Rules()
    history = []
    for iteration in range(1, 4):
        dev = evaluate(current, "dev")
        baseline = objective(evaluate(current, "val"))
        best, winner, score = current, None, baseline
        trials = []
        for name, candidate in proposals(current, dev):
            quality = objective(evaluate(candidate, "val"))
            lost = regressions(dev, evaluate(candidate, "dev"))
            trials.append(dict(change=name, validation=list(quality), regressions=lost))
            if quality > score and not (guard and lost):
                best, winner, score = candidate, name, quality
        history.append(dict(round=iteration, before=asdict(current), baseline=list(baseline),
                            dev_failures=[r["case_id"] for r in dev if not r["passed"]],
                            candidates=trials, selected=winner, after=asdict(best)))
        if not winner:
            break
        current = best
    return current, history
