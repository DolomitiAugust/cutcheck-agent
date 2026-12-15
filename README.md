# CutCheck · 多模态 Agent 的交付评测与自动改进

[![Offline checks](https://github.com/DolomitiAugust/cutcheck-agent/actions/workflows/verify.yml/badge.svg)](https://github.com/DolomitiAugust/cutcheck-agent/actions/workflows/verify.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DolomitiAugust/cutcheck-agent/blob/main/notebooks/first_run.ipynb)

音轨存在但全程静音，视频已经导出却卡在第一帧，字幕还在播放而画面已经结束。如果一个 Agent 只能编辑两次，它会选择修哪一步？在任务原本就要求静音时，它能否克制多余的修改？

[中文实验手册](docs/lab.md) · [逐格练习](notebooks/first_run.ipynb) · [下载主实验回放](https://github.com/DolomitiAugust/cutcheck-agent/releases/download/v0.1.0/cutcheck-main.html) · [低音量压力测试](https://github.com/DolomitiAugust/cutcheck-agent/releases/download/v0.1.0/cutcheck-stress.html)

**实验范围**　CPU 可复现的合成短片实验。FFmpeg 实际生成并修复 MP4 与外置 SRT。默认决策器是可解释规则，改进器从有限的候选规则中搜索。已实现可选视觉模型接口，当前表格没有大模型实测结果，也没有训练模型权重。

## 第四阶段 · 用 Qwen 判断两帧画面是否被冻结

[魔搭分步指南](docs/modelscope.md) · [单次调用实现](cutcheck/modelscope.py) · [云端 GPU 笔记本](notebooks/modelscope_gpu.ipynb)

试用前先核对[可用魔粒](https://www.modelscope.cn/magicube/usage)和[模型页](https://modelscope.cn/models/Qwen/Qwen3.5-35B-A3B)的扣减规则。在已安装依赖的项目目录内运行：

```bash
python -m cutcheck.modelscope --gui
```

确认后仅发 1 次请求给魔搭托管的 Qwen3.5-35B-A3B。模型收到两张合成帧、任务要求与部分观测，画面变化数值被隐藏。程序在本地执行动作、验收并生成 `probe.html`，不上传令牌或模型返回到 GitHub。命令行和 GPU 推理两条替代路径见指南。需要多轮评测时可另行启用配对模式并明确请求上限。

## 看一个案例

在回放中搜索 **T01-4**，切换到 `tuned`。任务要求有声、动态、2.2 秒，原文件有音轨却无声，画面也被冻结。

| 决策前 | 音量 dBFS | 画面变化 | 下一步 |
|---|---:|---:|---|
| 初始交付 | −100.000 | 0.0883 | 从母版恢复音轨 |
| 仅音频恢复 | −20.085 | 0.0883 | 从母版恢复视频流 |
| 再次检查 | −20.085 | 10.4389 | 交付 |

每步只修一条流，未选中的流原样保留。工具能读母版，决策器只拿到任务要求、当前测量和允许的动作。最终用母版的音视频流哈希和独立字幕解析器验收。原始轨迹见 [main.jsonl](examples/main.jsonl)。

## 结果与反例

12 个任务按家庭分组，每个家庭是同一创作要求的正常版与故障变体。4 个开发任务产生 16 个样本，3 个验证任务产生 11 个，5 个测试任务产生 20 个。主实验每题最多编辑 2 次，最后还可以检查并提交。

| 策略 | 通过 | 修好并提交 | 在正常样本上误操作 | 总编辑次数 |
|---|---:|---:|---:|---:|
| 直接交付 blind | 5/20 | 0/15 | 0/5 | 0 |
| 初始规则 naive | 4/20 | 3/15 | 4/5 | 34 |
| 仅按验证集择优 greedy | 13/20 | 8/15 | 0/5 | 14 |
| 增加开发集防退步检查 tuned | 18/20 | 13/15 | 0/5 | 19 |

**为什么规则会越改越差？** 第一轮若只看验证集，通过数和误改数相同的两个候选中，关闭静音检查可少做三次编辑。算法会倾向这一方案，但它让两个原本会修的开发样本失败。增加防退步检查后，第一轮改为先尊重任务意图。随后两轮分别放宽低音量阈值和增加字幕检查。[每轮候选与取舍](examples/main.json)

**剩下的两题为什么失败？** T01-5、T04-5 同时有三处故障。只把预算从 2 提到 3 次，冻结后的规则即通过 20/20，不能把这部分差异归给策略改进。[预算对照](examples/three.json)

**遇到更轻的声音呢？** 冻结策略后更换音量与时长分布，`tuned` 在 23 个变体中仅通过 18 个。H06-0 正常音轨约 −66 dBFS，被重复修复到超出预算。其音视频内容已经合格，策略没有交付。[压力测试](examples/stress.json) · [逐题记录](examples/stress.jsonl)

开发过程中查看过第一版的主实验表现，之后增加了防退步检查。主表属于探索性对照。压力测试仍使用同一个素材生成器。样本共享模板，不能将 20 个变体当成 20 个独立真实项目，也不能据此推断通用视频理解能力。

## 复现

直接在 [Colab 练习](https://colab.research.google.com/github/DolomitiAugust/cutcheck-agent/blob/main/notebooks/first_run.ipynb) 中使用 CPU，或在本机使用 Python 3.10+，安装唯一直接依赖。首次安装须联网。默认实验无需 API 密钥，媒体在运行时生成。

```bash
git clone https://github.com/DolomitiAugust/cutcheck-agent.git
cd cutcheck-agent
python -m pip install -r requirements.txt
python -m cutcheck --out runs/main --portable
python -m unittest discover -s tests -v
```

打开 `runs/main/report.html`。输出目录已存在时可省略 `--out`，程序会另建目录。只想看一题或验证压力测试可使用已保存的选择结果。

```bash
python -m cutcheck --frozen examples/main.json --case T01-4 --portable
python -m cutcheck --frozen examples/main.json --budget 3 --portable
python -m cutcheck --frozen examples/main.json --challenge 20261215 --portable
```

| 代码 | 可检查的问题 |
|---|---|
| [tasks.py](cutcheck/tasks.py) 与 [media.py](cutcheck/media.py) | 故障如何注入？观测能否区分有意静音与异常静音？ |
| [environment.py](cutcheck/environment.py) | 选错工具能否侥幸过关？验收器是否偷用了决策规则？ |
| [policies.py](cutcheck/policies.py) | 哪些候选来自失败反馈？如何选择、拒绝与停止？ |
| [runner.py](cutcheck/runner.py) 与 [vision.py](cutcheck/vision.py) | 模型看到什么？预算耗尽、异常返回如何计分？ |
| [report.py](cutcheck/report.py) | 如何从逐步 JSON 记录重放策略？ |

## 研究背景与贡献边界

实验设计参考 [StudioBench](https://github.com/OpenRaiser/StudioBench) 的媒体工具与交付评测、[SkillLens](https://github.com/microsoft/SkillLens) 的经验到技能流程，以及 [GEPA](https://github.com/gepa-ai/gepa) 的反馈驱动优化思路。这里独立实现受控媒体环境、评测器、有限候选搜索和回放，未复现上述论文或提交官方成绩。

当前版本更新执行规则，提案器和筛选程序固定。它展示了规则层的自动改进，尚不能证明递归自改进。初版实现、测试与文档由 OpenAI Codex 辅助完成。运行记录按实测保留，后续人工实验可按[实验记录模板](docs/experiment.md)单独提交。
