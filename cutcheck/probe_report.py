"""Self-contained replay of an actual one-request trace. Never queries a model."""
import base64
from html import escape
import json
from pathlib import Path


def write_probe_report(folder: Path):
    record = json.loads((folder / "probe.json").read_text(encoding="utf-8"))
    if "error" in record:
        raise ValueError("No valid decision in this probe")
    labels = {"restore_audio": "恢复音轨", "restore_motion": "恢复运动画面",
              "trim_captions": "裁剪字幕", "accept": "直接交付"}
    action = record["action"]
    result = "交付物符合要求" if not record["remaining"] else "交付物仍有问题"
    remaining = escape("、".join(record["remaining"]) or "无")
    brief = record["brief"]
    tokens = record["usage"].get("total_tokens", "未返回")
    model = escape(record["model"])
    reason = escape(record["reason"])

    def panel(title, key, values):
        file = (folder / record[key]).resolve()
        if not file.is_relative_to((folder / "media").resolve()) or file.name != "clip.mp4":
            raise ValueError("Invalid local clip")
        encoded = base64.b64encode(file.read_bytes()).decode("ascii")
        obs = record[values]
        return f"""<article><h2>{title}</h2>
<video controls muted playsinline preload="metadata" src="data:video/mp4;base64,{encoded}"></video>
<dl><dt>画面变化</dt><dd>{float(obs['motion_score']):.4f}</dd>
<dt>音量</dt><dd>{float(obs['rms_db']):.2f} dBFS</dd>
<dt>字幕终点</dt><dd>{float(obs['caption_end_s']):.2f} s</dd></dl></article>"""

    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'">
<title>CutCheck · 双帧实测</title><style>
*{{box-sizing:border-box}} body{{background:#f1f6f4;color:#183436;margin:auto;max-width:970px;
font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;padding:36px 20px}}
header{{border-top:4px solid #09776f;padding:12px 0;color:#00675b;font-weight:600}}
h1,h2{{margin:6px 0 12px}} h1{{font-size:28px}} h2{{font-size:18px}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px}}
article,aside{{background:white;padding:18px 22px;border-radius:12px;border:1px solid #ccdcd6}}
video{{width:100%;border-radius:6px}}dl{{display:grid;grid-template-columns:auto 1fr;margin:8px 0}}
dd{{text-align:right;font-weight:600;font-variant-numeric:tabular-nums}}aside{{margin:18px 0;overflow-wrap:anywhere}}
small{{color:#445b62}}b{{color:#00675b}}</style>
<header>CutCheck　/　Qwen 单步实验　·　{escape(record['case_id'])}</header>
<h1>{labels[action]} · {result}</h1><small>{model}　/　1 次请求　/　{float(record['request_seconds']):.2f} 秒　/　总 token 数 {escape(str(tokens))}</small>
<p>要求为 {float(brief['duration']):.1f} 秒、有声且画面运动。模型看到两张不同时间的图和音频、字幕数据，未收到画面变化数值。播放器初始静音，音量列来自文件。</p>
<section>{panel("执行前", "input_file", "before")}{panel("本地动作后", "output_file", "after")}</section>
<aside><b>模型选择　{escape(action)}</b><p>{reason}</p>本地验收的剩余问题　{remaining}</aside>
<small>验收由本机核对音视频流与字幕。未再次请求模型，不能据此计算多轮任务成功率或证明模型一定使用了图像。</small></html>"""
    target = folder / "probe.html"
    target.write_text(body, encoding="utf-8")
    return target
