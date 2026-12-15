"""One visual decision on ModelScope. Credentials stay in process memory."""
import argparse
from datetime import datetime, timezone
import getpass
import json
from pathlib import Path
import sys
import time

from . import media, vision
from .environment import Lab
from .probe_report import write_probe_report
from .tasks import tasks


def verify_token(token):
    token = token.strip()
    if not token.startswith("ms-") or len(token) < 12 or not token.isascii() or not all(
        c.isalnum() or c in "-_." for c in token
    ):
        raise ValueError("需要完整的魔搭访问令牌（ms- 开头），不要带引号或 Bearer。")
    return token


def probe(folder, token, case_id="T01-2"):
    """Only one POST. An independent local verifier handles the chosen action."""
    key = verify_token(token)
    task = next(t for t in tasks("test") if t.case_id == case_id)
    folder.mkdir(parents=True, exist_ok=False)
    lab = Lab(folder)
    source = lab.start(task)
    before = lab.observe(source)
    images = media.frames(source)
    record = dict(model=vision.MS_MODEL, case_id=task.case_id, brief=task.brief,
                  started_utc=datetime.now(timezone.utc).isoformat(), before=before,
                  withheld=["motion_score"], frame_count=len(images), requests_attempted=1)
    start = time.monotonic()
    try:
        action, reason, usage = vision.request_decision(
            (vision.MS_BASE + "/chat/completions", vision.MS_MODEL, key),
            task.brief, before, images, [], hide_motion=True,
        )
        record.update(action=action, reason=reason, usage=usage)
    except vision.VisionError as exc:
        record.update(error=str(exc))
    record["request_seconds"] = round(time.monotonic() - start, 3)
    if "action" in record:
        final = source if action == "accept" else lab.apply(task, source, action)
        record.update(after=lab.observe(final), remaining=lab.grade(task, final),
                      input_file=(source / "clip.mp4").relative_to(folder).as_posix(),
                      output_file=(final / "clip.mp4").relative_to(folder).as_posix())
    (folder / "probe.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)
                                       + "\n", encoding="utf-8")
    if "action" in record:
        write_probe_report(folder)
    return record


def describe(record):
    if "error" in record:
        error = record["error"]
        hints = {"401": "检查令牌是否有效。", "403": "检查账户权限、认证和模型是否开放。",
                 "429": "检查频率和魔粒余额。", "400": "检查模型接口是否支持双图和参数。",
                 "402": "检查免费余额，勿切到付费服务。"}
        hint = next((v for k, v in hints.items() if k in error), "本次已停止，没有重试。")
        return f"未得到有效决策。{error}\n{hint}"
    verdict = "通过" if not record["remaining"] else "仍有问题"
    return (f"模型返回 {record['action']}，本地验收{verdict}。\n"
            f"{record['reason'][:130]}\n本次仅调用一次，未再次请求模型。")


def gui(folder, case_id):
    import tkinter as tk
    from tkinter import ttk
    from queue import Queue
    from threading import Thread

    root = tk.Tk()
    root.title("CutCheck · 魔搭 Qwen 单次测试")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    root.after(1800, lambda: root.attributes("-topmost", False))
    box = ttk.Frame(root, padding=22)
    box.pack()
    ttk.Label(box, text="CutCheck    /    Qwen 视觉测试", font=("Microsoft YaHei", 15, "bold")).pack(anchor="w")
    ttk.Label(box, text=f"{vision.MS_MODEL}   ·   {case_id}\n"
              "只向 api-inference.modelscope.cn 发 1 次请求，无自动重试。\n"
              "发送两帧合成测试图和声音、字幕测量值。请先确认可以使用免费魔粒。\n"
              "粘贴魔搭访问令牌（ms- 开头）。令牌仅用于本次认证，不写入文件。",
              justify="left", padding=(0, 10), font=("Microsoft YaHei", 10)).pack(anchor="w")
    field = ttk.Entry(box, show="*", width=64, exportselection=False)
    field.pack(fill="x", pady=5)
    status = tk.StringVar(value="确认后点击按钮。不想调用时直接关闭。")
    ttk.Label(box, textvariable=status, wraplength=492, justify="left").pack(anchor="w", pady=9)
    queue = Queue()

    def run(token):
        try:
            result = probe(folder, token, case_id)
            queue.put(describe(result))
        except Exception:
            queue.put("本地文件或媒体处理异常，已停止。请勿重复提交。")

    def poll():
        if queue.empty():
            root.after(150, poll)
            return
        status.set(queue.get() + "\n结果目录：" + str(folder))
        button.configure(text="关闭", state="normal", command=root.destroy)

    def submit():
        try:
            token = verify_token(field.get())
        except ValueError as exc:
            status.set(str(exc))
            return
        field.delete(0, "end")
        field.configure(state="disabled")
        button.configure(state="disabled")
        status.set("正在生成测试片并调用魔搭，请等待结果。")
        Thread(target=run, args=(token,), daemon=False).start()
        root.after(150, poll)

    button = ttk.Button(box, text="确认使用免费额度 · 只发送 1 次", command=submit)
    button.pack(anchor="e")
    field.focus_set()
    root.mainloop()


def prompt_token():
    if not sys.stdin.isatty():
        raise ValueError("Use an interactive terminal or python -m cutcheck.modelscope --gui.")
    return verify_token(getpass.getpass("ModelScope access token (hidden): "))


def main(argv=None):
    p = argparse.ArgumentParser(description="One ModelScope visual decision. No retries.")
    p.add_argument("--gui", action="store_true", help="Open a masked local token prompt")
    p.add_argument("--replay", type=Path, help="Export an existing probe without calling a model")
    p.add_argument("--case", choices=("T01-0", "T01-2"), default="T01-2")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if args.replay:
        print(write_probe_report(args.replay))
        return
    folder = args.out or Path("runs") / datetime.now().strftime("qwen-%Y%m%d-%H%M%S-%f")
    if folder.exists():
        p.error("Pick a new output directory.")
    if args.gui:
        gui(folder, args.case)
        return
    print(vision.MS_MODEL, args.case, "1 request. Check free credits before proceeding.")
    try:
        key = prompt_token()
    except ValueError as exc:
        p.error(str(exc))
    record = probe(folder, key, args.case)
    print(describe(record), folder / "probe.json", sep="\n")
    return int("error" in record)


if __name__ == "__main__":
    raise SystemExit(main())
