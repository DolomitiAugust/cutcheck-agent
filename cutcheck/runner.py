"""Run a closed observe -> choose -> edit -> inspect loop with a hard budget."""
import time

from . import media, vision
from .environment import TOOLS


def episode(lab, task, policy, rules=None, budget=2, *, choose_fn=None):
    path = lab.start(task)
    history, edits, error, accepted = [], 0, None, False
    while True:
        obs = lab.observe(path)
        usage = {}
        called_at = None
        try:
            if policy == "blind":
                action, reason = "accept", "导出成功即提交"
            elif policy in ("naive", "greedy", "tuned"):
                action, reason = rules.choose(task.brief, obs.copy())
            elif policy in ("vision", "vision_skill"):
                hint = rules.to_text() if policy == "vision_skill" else ""
                images = media.frames(path)
                called_at = time.monotonic()
                action, reason, usage = (choose_fn or vision.choose)(
                    task.brief, obs.copy(), images, history, hint
                )
            else:
                raise ValueError("Unknown policy")
        except vision.VisionError as exc:
            error = str(exc)
            action, reason = "stop", "模型请求或输出异常，停止本题"
        step = dict(observation=obs, action=action, reason=reason,
                    media=(path / "clip.mp4").relative_to(lab.folder).as_posix(),
                    usage=usage)
        if called_at is not None:
            step["decision_seconds"] = round(time.monotonic() - called_at, 3)
        if action in TOOLS and edits >= budget:
            step.update(action="stop", proposed=action,
                        reason="已用完修复预算，未执行 " + action)
        history.append(step)
        if step["action"] == "stop":
            break
        if action == "accept":
            accepted = True
            break
        path = lab.apply(task, path, action)
        edits += 1

    remaining = lab.grade(task, path)
    return dict(case_id=task.case_id, split=task.split, policy=policy, brief=task.brief,
                faults=list(task.faults), steps=history, edits=edits, remaining=remaining,
                accepted=accepted, passed=accepted and not remaining, error=error)


def summarize(rows):
    scores = []
    for split, policy in dict.fromkeys((r["split"], r["policy"]) for r in rows):
        group = [r for r in rows if r["split"] == split and r["policy"] == policy]
        clean = [r for r in group if not r["faults"]]
        faulty = [r for r in group if r["faults"]]
        scores.append(dict(split=split, policy=policy, total=len(group),
                           passed=sum(r["passed"] for r in group), clean=len(clean),
                           false_edits=sum(r["edits"] > 0 for r in clean),
                           faulty=len(faulty), fixed=sum(r["passed"] for r in faulty),
                           edits=sum(r["edits"] for r in group),
                           failures_api=sum(bool(r["error"]) for r in group)))
    return scores
