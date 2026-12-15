"""Write the offline evaluation report. It reads only recorded steps, never an API."""

from base64 import b64encode
from html import escape
import hashlib
import json
from pathlib import Path
from urllib.parse import quote


_NAMES = {
    "blind": "直接交付",
    "naive": "初始规则",
    "greedy": "仅按验证集择优",
    "tuned": "改进规则（防退步）",
    "vision": "视觉模型",
    "vision_skill": "视觉模型 + 技能",
    "dev": "开发集",
    "test": "测试集",
    "train": "训练集",
    "val": "验证集",
    "validation": "验证集",
}


def _media_path(value: object) -> str | None:
    """Allow only a local MP4 below the report directory, even in imported logs."""
    if not value:
        return None
    path = str(value).replace("\\", "/")
    if (not path.lower().endswith(".mp4") or ":" in path
            or any(p in ("", ".", "..") for p in path.split("/"))):
        return None
    return quote(path, safe="/-_.")


def _record(row: dict) -> dict:
    # Do not embed provider responses, inline JPEGs, prompts or run configuration.
    record = {k: row.get(k) for k in (
        "case_id", "split", "policy", "faults", "remaining", "passed", "edits", "error"
    )}
    record["brief"] = {k: row["brief"].get(k) for k in ("sound", "motion", "duration")}
    record["steps"] = []
    for step in row["steps"]:
        obs = step.get("observation") or {}
        record["steps"].append({
            "action": step.get("action"),
            "reason": step.get("reason"),
            "media": _media_path(step.get("media")),
            "observation": {k: obs.get(k) for k in (
                "duration_s", "rms_db", "motion_score", "caption_end_s", "has_audio"
            )},
        })
    return record


def _scores(scores: list[dict]) -> str:
    def ratio(top: int, bottom: int) -> str:
        return f"{top} / {bottom}" if bottom else "—"

    parts = []
    for s in sorted(scores, key=lambda s: s["split"] != "test"):
        split, policy = s["split"], s["policy"]
        total, passed = int(s["total"]), int(s["passed"])
        pct = f"{passed / total:.1%}" if total else "—"
        parts.append(
            f'<tr><td>{escape(_NAMES.get(split, split))}</td>'
            f'<td>{escape(_NAMES.get(policy, policy))}'
            f'<small>{escape(policy)}</small></td>'
            f'<td><b>{ratio(passed, total)}</b> · {pct}'
            f'<progress aria-label="通过率" max="{max(total, 1)}" value="{passed}"></progress></td>'
            f'<td>{ratio(int(s["fixed"]), int(s["faulty"]))}</td>'
            f'<td>{ratio(int(s["false_edits"]), int(s["clean"]))}</td>'
            f'<td>{int(s["edits"])}</td></tr>'
        )
    return "".join(parts) or '<tr><td colspan="6">本轮没有可统计的任务。</td></tr>'


def _rounds(summary: dict) -> str:
    """Show validation decisions in natural units instead of signed objectives."""
    if not summary.get("history"):
        return ""
    total = int(summary["val_total"])
    changes = {
        "check_captions": "检查字幕是否越界",
        "respect_brief": "保留任务要求的静音或静帧",
    }

    def title(name):
        return escape(changes.get(name, name.replace("min_db=", "音量下限（dBFS） ")))

    def line(name, quality, decision):
        passed, neg_extra, neg_edits = map(int, quality)
        fraction = f"{passed} / {total}" if total else "—"
        return (f"<tr><td>{title(name)}</td><td>{fraction}</td>"
                f"<td>{-neg_extra}</td><td>{-neg_edits}</td><td>{decision}</td></tr>")

    sections = []
    for turn in summary["history"]:
        selected = turn["selected"]
        choice = title(selected) if selected else "保留原规则"
        rows = [line("本轮起点", turn["baseline"], "对照")]
        for trial in turn["candidates"]:
            name = trial["change"]
            decision = "<b>采纳</b>" if name == selected else "未采纳"
            if trial.get("regressions"):
                lost = escape("、".join(trial["regressions"]))
                decision = f'<span class="bad">开发集退步，拒绝</span><small>{lost}</small>'
            rows.append(line(name, trial["validation"], decision))
        sections.append(
            f'<details><summary>第 {int(turn["round"])} 轮　{choice}</summary>'
            '<div class="scroll"><table><thead><tr><th>候选修改</th><th>验证集通过</th>'
            '<th>正常样本误改数</th><th>编辑次数</th><th>决策</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></details>'
        )
    return ('<h2>规则如何改进</h2><div class="panel"><p class="help">'
            '下表只展示防退步策略（tuned）。从开发集错误生成候选，若原本通过的开发样本失败，则拒绝该修改。'
            '对照策略 greedy 跳过此检查。两者都优先比较验证集通过数，平局时依次选择误改更少、编辑次数更少的方案。'
            '展开各轮可查看未采纳的候选。</p>' + "".join(sections) + "</div>")


def _assets(folder, rows):
    """Inline only generated artifacts, deduplicated across policy replays."""
    lookup, blobs = {}, {}
    media = (folder / "media").resolve()
    for row in rows:
        for step in row["steps"]:
            path = step["media"]
            for name, mime in [("clip.mp4", "video/mp4"), ("captions.srt", "text/plain")]:
                raw = Path(path).with_name(name)
                key = _media_path(path)
                if key is None or not key.startswith("media/"):
                    raise ValueError("Invalid step media path")
                key = key.rsplit("/", 1)[0] + "/" + name
                if key in lookup:
                    continue
                local = (folder / raw).resolve()
                if not local.is_relative_to(media) or not local.is_relative_to(folder.resolve()):
                    raise ValueError("Artifact outside of run")
                blob = local.read_bytes()
                digest = hashlib.sha256(blob).hexdigest()
                lookup[key] = digest
                if digest not in blobs:
                    blobs[digest] = f"data:{mime};base64," + b64encode(blob).decode("ascii")
    return lookup, blobs


def write_report(folder: Path, rows: list[dict], summary: dict, portable=False) -> None:
    """Save report.html alongside the run's optional local media files."""
    folder.mkdir(parents=True, exist_ok=True)
    lookup, blobs = _assets(folder, rows) if portable else ({}, {})
    data = json.dumps({"names": _NAMES, "rows": [_record(row) for row in rows],
                       "lookup": lookup, "blobs": blobs},
                      ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Prevent a quoted model response such as </script> from leaving the data block.
    data = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    context = []
    if "budget" in summary:
        context.append(f"每题最多编辑 {int(summary['budget'])} 次")
    if summary.get("challenge_seed") is not None:
        context.append(f"低音量压力测试 · 种子 {int(summary['challenge_seed'])}")
    if summary.get("frozen"):
        context.append("沿用已选规则")
    if summary.get("model"):
        context.append("模型 " + escape(summary["model"]))
        context.append("对模型隐藏画面变化数值" if summary.get("hide_motion") else "模型可见数值")
        context.append(f"模型决策 {summary['decisions_attempted']} / {summary['decision_limit']}")
        if summary.get("tokens_reported") is not None:
            context.append(f"已报告 {summary['tokens_reported']} tokens（{summary['decisions_with_token_counts']} 次有记录）")
        if not summary.get("complete"):
            context.append("模型异常后提前停止，本次对照不完整")
    body = (_HTML.replace("@@CONTEXT@@", "　/　".join(context))
            .replace("@@ROUNDS@@", _rounds(summary), 1)
            .replace("@@SCORES@@", _scores(summary["scores"]), 1)
            .replace("@@DATA@@", data, 1))
    (folder / "report.html").write_text(body, encoding="utf-8")


_HTML = """<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file: data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>CutCheck · 多媒体交付评测</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#182f37;background:#f2f5f5;
 font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1170px;margin:auto;padding:28px 24px 56px}
header{border-top:4px solid #09776f;display:flex;align-items:center;gap:12px;padding:15px 0 0}
header b{font-size:19px;letter-spacing:.5px}header small{margin-left:auto}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,4vw,34px);margin:12px 0 2px}
h2{font-size:20px;margin:23px 0 8px}h3{font-size:17px}
small,.note{font-size:13px;color:#50656e}small{display:block}p{overflow-wrap:anywhere}
.panel{background:white;border:1px solid #d6e0e0;border-radius:12px;overflow:hidden}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;min-width:690px}
td,th{padding:10px 16px;text-align:left;border-bottom:1px solid #e1e7e7}
th{font-size:13px;background:#e8efee}td:nth-child(3){width:25%}
progress{display:block;width:95%;height:7px;accent-color:#00796f;margin-top:3px}
.help{padding:12px 16px;color:#50656e;font-size:13px}
summary{border-top:1px solid #e1e7e7;padding:9px 16px;font-weight:600;cursor:pointer}
summary:hover{background:#e1f4ef}a{color:#006761;text-underline-offset:3px}
button,select,input{font:inherit;color:inherit;border:1px solid #c3d2d3;background:white;
 border-radius:7px;padding:6px 10px;max-width:100%;cursor:pointer}
button:hover,button[aria-pressed=true]{border-color:#087368;background:#e1f4ef;color:#075c55}
:focus-visible{outline:3px solid #cb762d;outline-offset:1px}
.line{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#filters{margin:0 0 12px}#filters input{flex:1;min-width:120px;cursor:text}
.reader{display:grid;grid-template-columns:270px minmax(0,1fr)}
#list{max-height:565px;overflow:auto;padding:10px;border-right:1px solid #d6e0e0;background:#f9fbfb}
#list button{text-align:left;display:block;width:100%;margin-bottom:5px;overflow-wrap:anywhere;font-size:14px}
#list span{float:right;font-size:13px}
section{min-width:0;padding:20px}section .line{margin:12px 0}
.ok{color:#006761}.bad{color:#a2321e}#status{margin-left:auto;font-weight:600}
#steps button{font-size:14px}#reason{background:#f0f5f4;padding:9px 13px;border-radius:6px}
.evidence{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:10px}
video{width:100%;max-height:235px;display:block;background:#102b33;border-radius:8px}
#placeholder{background:#e9eff0;border-radius:8px;padding:25px 18px}
dl{margin:0}dl div{display:flex;gap:6px;justify-content:space-between;border-bottom:1px solid #e2eaea;padding:5px 0}
dd{margin:0;font-weight:600}dt{color:#50656e}#verdict{margin-top:12px}
[hidden]{display:none!important}
@media(max-width:780px){main{padding:15px 12px}.reader,.evidence{grid-template-columns:1fr}
 #list{max-height:175px;border-right:0;border-bottom:1px solid #d6e0e0}section{padding:14px}
 #filters>*{flex:1 1 40%}#filters input{flex-basis:100%}td,th{padding:8px 11px}}
</style></head>
<body><main>
<header><b>CutCheck</b><small>评测记录　/　离线回放</small></header>
<h1>多媒体交付评测</h1>
<p>@@CONTEXT@@</p>
<p class="note">先看策略能否修好故障，再看它会不会误改正常素材。每个样本只在同一数据划分内比较。</p>
<h2>策略对照</h2>
<div class="panel"><div class="scroll"><table>
<thead><tr><th>数据划分</th><th>策略</th><th>通过 / 全部</th><th>修复 / 故障样本</th><th>误改 / 正常样本</th><th>编辑次数</th></tr></thead>
<tbody>@@SCORES@@</tbody></table></div>
<p class="help">分母为零时显示「—」。编辑次数按动作累计。规则策略不调用模型，视觉模型策略需要单独启用。运行异常可在下方筛选。</p></div>
@@ROUNDS@@
<h2>逐步回放</h2>
<p class="note">选择同一任务的不同策略，检查它在哪一步改变了决定。故障标签和剩余问题来自评测记录。</p>
<div class="line" id="filters">
<select id="split" aria-label="数据划分"><option value="">所有划分</option></select>
<select id="policy" aria-label="策略"><option value="">所有策略</option></select>
<select id="fault" aria-label="故障"><option value="">所有故障类型</option></select>
<select id="result" aria-label="结果"><option value="">所有结果</option><option value="pass">通过</option>
<option value="fail">未通过</option><option value="extra">误改正常样本</option><option value="error">运行异常</option></select>
<input id="query" type="search" placeholder="输入任务编号" aria-label="任务编号">
<button id="clear">重置</button></div>
<div class="panel reader"><div id="list"></div>
<section><p id="count" class="note" role="status"></p>
<noscript>查看逐步记录需要在浏览器中启用 JavaScript。</noscript>
<div id="detail" hidden>
<div class="line"><h3 id="case"></h3><span id="status"></span></div>
<p id="brief"></p><div class="line" id="alternates"></div>
<div class="line" id="steps"></div><p id="reason"></p>
<div id="observed"><div class="evidence">
<div><video controls playsinline preload="metadata" aria-label="该步素材"></video>
<p class="note" id="sidecar"><a id="srt" download="captions.srt">本步外置字幕（SRT）</a> · 播放器不会自动显示外置字幕。</p>
<p class="note" id="placeholder">这一步没有随报告保存视频，仍可查阅观测数值。</p></div>
<dl id="metrics"></dl></div>
<p class="note">这是执行该动作前的素材。音量越低，声音越轻。画面变化是采样帧相对首帧的灰度平均绝对差。字幕独立保存，请用字幕结束时间与视频时长比较。</p></div>
<p id="verdict"></p></div></section></div></main>
<script id="records" type="application/json">@@DATA@@</script>
<script>
const byId=id=>document.getElementById(id);
const {rows,names,lookup,blobs}=JSON.parse(byId('records').textContent);
const asset=path=>blobs[lookup[path]]||path;
const labels=new Map(Object.entries({...names, mute:'意外静音',freeze:'意外冻结',overflow:'字幕越界',
 clean:'正常样本',restore_audio:'恢复音轨',restore_motion:'恢复画面动态',
 trim_captions:'裁剪字幕',accept:'交付',stop:'停止'}));
const nameOf=k=>labels.get(k)??k;
const desc=items=>items?.length?items.map(nameOf).join('、'):'无';
const filters=['split','policy','fault','result','query'];
const video=document.querySelector('video');
function node(tag,text){
 const elem=document.createElement(tag);elem.textContent=text;return elem;
}
function button(label,active,clicked){
 const b=node('button',label);b.setAttribute('aria-pressed',active);b.onclick=clicked;return b;
}
function addOptions(id,values){
 for(const key of new Set(values)) byId(id).add(new Option(nameOf(key),key));
}
addOptions('split',rows.map(r=>r.split));
addOptions('policy',rows.map(r=>r.policy));
addOptions('fault',rows.flatMap(r=>r.faults?.length?r.faults:['clean']));
function showVideo(path){
 video.pause();video.removeAttribute('src');
 video.hidden=!path;byId('placeholder').hidden=!!path;
 byId('sidecar').hidden=!path;
 if(path){
  video.src=asset(path);
  byId('srt').href=asset(path.slice(0,path.lastIndexOf('/')+1)+'captions.srt');
 }
 video.load();
}
video.onerror=()=>{
 if(!video.hasAttribute('src'))return;
 video.hidden=true;byId('sidecar').hidden=true;byId('placeholder').hidden=false;
 byId('placeholder').textContent='无法播放素材。请确认报告与媒体目录保留了原来的相对位置。';
};
function drawStep(row,index){
 const current=row.steps[index],o=current.observation;
 byId('steps').replaceChildren(...row.steps.map((step,i)=>button(
  (i+1)+' · '+nameOf(step.action),i===index,()=>drawStep(row,i))));
 byId('reason').textContent=current.reason||'本步未记录原因。';
 byId('placeholder').textContent='这一步没有随报告保存视频，仍可查阅观测数值。';
 showVideo(current.media);
 const fmt=(value,suffix='')=>Number.isFinite(value)?value.toFixed(2)+suffix:'—';
 const pairs=[['视频时长',fmt(o.duration_s,' 秒')],['音轨',o.has_audio==null?'—':o.has_audio?'有':'无'],
  ['音量',fmt(o.rms_db,' dBFS')],['画面变化',fmt(o.motion_score)],['字幕结束',fmt(o.caption_end_s,' 秒')]];
 byId('metrics').replaceChildren(...pairs.map(([k,v])=>{
  const div=document.createElement('div');div.append(node('dt',k),node('dd',v));return div;
 }));
}
function outcome(r){return r.error?'运行异常':r.passed?'通过':'未通过'}
function matches(r){
 const [s,p,f,v,q]=filters.map(k=>byId(k).value.trim());
 return (!s||s===r.split)&&(!p||p===r.policy)&&(!f||(f==='clean'?!r.faults.length:r.faults.includes(f)))
  &&(!v||(v==='pass'&&r.passed)||(v==='fail'&&!r.passed)||(v==='extra'&&!r.faults.length&&r.edits>0)
  ||(v==='error'&&r.error))&&r.case_id.toLowerCase().includes(q.toLowerCase());
}
function draw(active){
 const visible=rows.filter(matches);
 const row=visible.includes(active)?active:
  visible.find(r=>r.split==='test'&&r.policy==='tuned'&&r.faults.length>1&&r.passed)||
  visible.find(r=>r.split==='test'&&r.steps.length>1&&r.passed)||
  visible.find(r=>r.steps.length>1)||visible[0];
 byId('count').textContent='当前筛选 '+visible.length+' / '+rows.length+' 条运行记录';
 byId('list').replaceChildren(...visible.map(r=>{
  const btn=button(r.case_id,row===r,()=>draw(r)),mark=node('span',outcome(r));
  mark.className=r.passed?'ok':'bad';
  btn.prepend(mark);btn.append(node('small',[nameOf(r.split),nameOf(r.policy),desc(r.faults)].join(' · ')));
  return btn;
 }));
 byId('detail').hidden=!row;
 if(!row){showVideo(null);return}
 const list=byId('list'),selected=list.querySelector('[aria-pressed=true]');
 const bounds=list.getBoundingClientRect(),item=selected.getBoundingClientRect();
 if(item.top<bounds.top||item.bottom>bounds.bottom)list.scrollTop+=item.top-bounds.top-10;
 byId('case').textContent=[row.case_id,nameOf(row.policy)].join(' · ');
 byId('status').textContent=outcome(row);byId('status').className=row.passed?'ok':'bad';
 const b=row.brief;
 byId('brief').textContent='任务要求　'+[b.duration+' 秒',b.sound?'需要声音':'有意静音',
  b.motion?'需要动态画面':'有意静帧'].join(' · ');
 const peers=rows.filter(r=>r.case_id===row.case_id&&r.split===row.split);
 byId('alternates').replaceChildren(...peers.map(r=>button(nameOf(r.policy)+' · '+outcome(r),row===r,()=>{
  for(const k of ['policy','result'])byId(k).value='';
  draw(r);
 })));
 byId('observed').hidden=!row.steps.length;
 if(row.steps.length)drawStep(row,0);
 else{showVideo(null);byId('steps').replaceChildren();byId('reason').textContent='无步骤记录。'}
 byId('verdict').textContent='注入故障　'+desc(row.faults)+'　 /　编辑 '+row.edits+' 次　 /　剩余问题　'+
  desc(row.remaining)+(row.error?'　 /　运行异常　'+row.error:'');
}
for(const id of filters)byId(id).oninput=()=>draw();
byId('clear').onclick=()=>{for(const id of filters)byId(id).value='';draw()};
draw();
</script></body></html>"""
