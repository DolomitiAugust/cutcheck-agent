# 第四阶段 · 接入 Qwen 视觉模型

第一次建议只发 **1 次** API 请求。先确认真实模型能收到图片并做出合法决策，再看是否值得花更多额度跑多轮对照。另一条路线是直接在魔搭 GPU 实例里加载权重，见本文最后一节。

## 1. 查账户和模型

1. 登录[魔搭中国站](https://modelscope.cn/)，进入[我的魔粒](https://www.modelscope.cn/magicube/usage)，确认有可用余额。首次使用请按页面提示完善信息、验证邮箱。
2. 打开 [Qwen/Qwen3.5-35B-A3B](https://modelscope.cn/models/Qwen/Qwen3.5-35B-A3B)。找到「推理 API-Inference」，查看 ModelScope 提供的推理选项与预计魔粒扣减。若只有需要另行开通或付费的选项，请停在这一步。
3. 在[访问令牌](https://modelscope.cn/my/myaccesstoken)复制可用于推理的 ModelScope 令牌。它以 `ms-` 开头。不要用云厂商的 API Key，不要把令牌发到聊天、截图、Notebook 或 GitHub。
4. 保留余额页。完成一次请求后可刷新「消耗明细」，核实该模型实际扣了多少。

2026-12-15 查到的[魔搭公告](https://www.modelscope.cn/posts/435591)说明每日登录可领 200 魔粒，绑定阿里云可再领 50。上述模型页当时显示预计扣 1 魔粒。不同账户、模型和时段的实际规则可能变化。魔粒、token 数、调用次数和 GPU 小时要分开记录。代码使用中国站的官方接口，固定模型 ID，没有其他服务商后缀，不能读取你的账户余额或强制平台按指定价格计费。

## 2. 第一次只发一条请求

已经下载了项目的 Windows 用户在项目根目录打开 PowerShell。新用户先根据[首页](../README.md)安装依赖。默认测试不需要在电脑上安装模型。

```powershell
python -m cutcheck.modelscope --gui
```

将令牌贴进带星号的输入框。确认窗口显示 `Qwen/Qwen3.5-35B-A3B` 和 `T01-2`，点击「确认使用免费额度 · 只发送 1 次」。等待结果。不要在请求过程中关掉窗口或双开第二个窗口。

没有图形界面的环境可在交互式终端使用下面的命令。两种入口二选一，分别运行会各发一次请求。

```bash
python -m cutcheck.modelscope
```

输入时终端不显示字符属于正常行为。程序不会把令牌写到文件或放入命令行参数。用完可复制一段无关文字替换剪贴板内容。若令牌曾出现在公开位置，请在魔搭撤销并重建。

## 3. 模型究竟看到了什么

T01-2 的创作要求是 2.2 秒、有声、动态。这里用的是合成测试图和单音。程序将两个时刻的 JPEG 帧、时长、字幕结束时间、音轨状态和音量作为输入。画面变化数值、任务编号、故障答案、干净母版都不发给模型。模型不会直接听到音频。可选动作限制为恢复音频、恢复画面、裁剪字幕或直接交付。

**先预测，再查结果。** T01-2 的画面意外冻结，合理动作是 `restore_motion`。如果模型选错，也请保留这次记录。程序会在本机执行它选择的动作，核对压缩视频流、音频流与外置字幕。一次调用不要求模型再看修复后的成品。

新运行会在 `runs/qwen-…/` 下产生以下文件。

- `probe.json` 记录请求模型、用量、耗时、动作、理由和前后测量。若接口报错，则记录错误类型，无有效动作。
- `probe.html` 在收到有效动作后生成，包含执行前后视频和结果。播放器默认静音。画面变化值展示给实验者，单次请求已经把它对模型隐藏。
- `media/` 存放实际短片、字幕、母版与执行中间文件。

如果早期版本只生成了成功的 JSON，可以用下列命令离线补报告。把路径换成你的结果目录。重放不会调用模型。

```bash
python -m cutcheck.modelscope --replay runs/qwen-first-1215
```

## 4. 把一次判断变成可检验的对照

先检查余额和第一条记录，再决定是否继续。下面是**额外调用**，程序不会自动执行。

| 实验 | 额外请求上限 | 观察重点 |
|---|---:|---|
| `python -m cutcheck.modelscope --gui --case T01-0` | 1 | 正常运动时，模型是否仍然总选恢复画面？ |
| 单题两组策略，每题允许修 2 次 | 6 | 有无规则提示，能否改变决策和交付结果？ |
| 两道题、两组策略、每题允许修 2 次 | 12 | T01-0 和 T01-2 是否能同时做对？ |

下面只跑单题配对实验。不要用这个命令做首次试连。

```bash
python -m cutcheck --modelscope --case T01-2 --frozen examples/main.json --hide-motion --max-calls 6 --portable
```

模型组 `vision` 只看基础规则与当前状态，`vision_skill` 另收到从开发、验证样本选出的规则说明。两组使用同一模型、工具和预算。四个原有的离线基线不占 API 请求。最多请求数为 **题数 × 2 ×（每题允许的编辑次数 + 1）**。实际可能提前完成。上限不足时会在读取令牌前退出。第一个接口错误会停止整批运行，不自动重试。

`--hide-motion` 仅隐藏两组模型看到的数值。规则基线仍使用画面变化数值，因此不能把模型和规则的差异单纯归因于能力。去掉该选项会同时改变模型提示里的说明。配对对比要记录条件。若研究模型是否依赖图片，建议额外加入相同文本配不同帧、遮图等实验。

运行完成后用浏览器打开结果目录中的 `report.html`。看 `summary.json` 的 `complete`、`decisions_attempted`、`tokens_reported` 和 `decisions_with_token_counts`。用量由接口提供，缺项不能当零。若对照没跑完整，先检查错误，不能直接比较两组总分。

## 5. 常见问题

| 现象 | 先检查 |
|---|---|
| 登录后看不到可用魔粒 | 个人资料与邮箱是否完成验证。按魔搭的实际提示检查实名认证或阿里云绑定。 |
| 令牌输入框提示格式错误 | 只复制完整访问令牌，不带引号、空格或 Bearer 前缀。不要提供截图中的令牌。 |
| 401 或 403 | 令牌是否有效、账号是否有模型权限、是否需额外认证。 |
| 402 或 429 | 看魔粒明细、限额和调用频率。不要连续重复请求。 |
| 400、404、未返回合法决策 | 核对[实时模型列表](https://api-inference.modelscope.cn/v1/models)、模型页的图片输入与参数要求。模型可能已下线，或推理服务没有按要求输出 JSON。 |
| 连接超时 | 超时不等于服务端未执行，先查消耗记录。 |
| 只有模型动作，没有修复成功 | 对照前后文件、任务要求和剩余问题。调用成功和判断正确是不同指标。 |

## 6. 备选方案 · 直接在魔搭 GPU 上跑

当 API 排队、不可用或想自己控制推理时再选。模型改为 [Qwen/Qwen3-VL-2B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct)，模型规模和运行方式都不同，成绩需要独立记录。

1. 打开[我的 Notebook](https://www.modelscope.cn/my/mynotebook)，查可用 GPU 时长。选有剩余额度、带 PyTorch 的 NVIDIA GPU 环境，确认后启动并进入 Jupyter。实例可能在空闲时也消耗额度。
2. 把[GPU 笔记本](../notebooks/modelscope_gpu.ipynb)通过 GitHub 的 Download raw file 下载，然后上传到云端 Jupyter。也可以将仓库 ZIP 上传到云端解压，打开 `notebooks/modelscope_gpu.ipynb`。
3. 逐格运行。先检查 GPU，再安装额外依赖和抽帧。仅在确认实例和剩余额度后，把 `RUN_ON_GPU` 改为 `True`。权重约 4.26 GB，下载到当前实例。显存使用量还包括中间计算。
4. 在云端项目的 `runs` 中下载独立 HTML 与两份记录。回到实例列表停止 Notebook，确认状态已停止。

如使用 GPU 实例的终端，在项目根目录执行以下命令。不要再重复运行笔记本的加载格。

```bash
python -m pip install -r requirements.txt modelscope Pillow "transformers==4.57.3"
python -m cutcheck --qwen-gpu --frozen examples/main.json --case T01-2 --hide-motion --portable
```

GPU 模块采用 [Qwen3-VL 的 Transformers 接口](https://github.com/QwenLM/Qwen3-VL)。本项目的离线自动测试会模拟模型返回，覆盖两帧输入、动作校验、预算与错误路径。离线测试通过不代表任何线上模型的实测成绩。
