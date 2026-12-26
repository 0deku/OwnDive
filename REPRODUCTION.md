# OwnDive 复现与踩坑记录

本文档记录在 **Windows 客户端 + Linux GPU 服务端（SGLang + 本地 Qwen 视觉模型）** 环境下复现桌面 Computer-Use Agent（OwnDive）的完整步骤、模型实测对比，以及 20 个实际踩坑与修复方案。

---

## 1. 系统架构

```text
Windows 客户端（本地）                         Linux GPU 服务端
┌───────────────────────────────────┐         ┌──────────────────────────────────────┐
│ Qt6 悬浮 HUD + 透明标注层          │         │ qwen35_gateway.py (CPU, 0 MiB 显存)  │
│ 截屏 (1280x720 巡航 / 1600 高清)  │─HTTP──▶ │  ├─ /lifecycle/*  按需启停 + 心跳     │
│ 麦克风 → Faster-Whisper 本地转写   │  SSE    │  └─ /v1/*  反向代理 (SSE 流式透传)    │
│ Win32 SendInput + 剪贴板/窗口控制  │◀──────  │          │                           │
│ 双层安全审核 + 人工优先让权         │         │          ▼                           │
└───────────────────────────────────┘         │ SGLang (按需拉起，闲置 300s 自动释放) │
                                              │ Qwen/Qwen3-VL-32B-Instruct-FP8       │
                                              └──────────────────────────────────────┘
```

- 模型推理跑在远端 Linux GPU，零 API 费用；空闲时服务端只跑 CPU 网关，不占显存。
- 语音识别（`faster-whisper-large-v3-turbo`）和键鼠控制在 Windows 本机执行。
- 推理协议采用 SSE 流式紧凑行式 DSL（替代全量 JSON），降低首动作延迟。

---

## 2. 环境要求与快速复现

### 2.1 硬件要求

| 节点 | 要求 |
|---|---|
| Windows 客户端 | Windows 10 22H2 / Windows 11，Python 3.10–3.13，16 GB 内存，麦克风；可选独立显卡（如 6 GB 显存）用于本地 Whisper 加速 |
| Linux GPU 服务端 | Linux + CUDA，单卡空闲显存 ≥ 44 GB（支持 FP8，如 A800/H100/L40S/RTX 6000 Ada 等），已安装 `sglang`、`aiohttp` |

### 2.2 服务端部署（Linux）

1. 下载模型权重至本地目录，例如 `/data/<user>/models/Qwen3-VL-32B-Instruct-FP8`。
2. 放置并检查启动脚本：
   - `scripts/start_qwen3vl_sglang.sh`：自动挑选空闲显存最多的 GPU（默认阈值 `MIN_FREE_MIB=44000`，支持 `GPU_ID` 指定），不传 `--reasoning-parser`。注意脚本必须保持 Unix `LF` 换行。
   - `scripts/qwen35_gateway.py`：常驻 CPU，监听 `8000` 端口；客户端连接 `/lifecycle/session/start` 时拉起内部 SGLang（`8001`），退出或心跳超时后闲置 `300s` 自动发送 `SIGTERM`/`SIGKILL` 释放显存。
3. 将 `scripts/start_qwen35_gateway.sh` 与 `scripts/qwen35_gateway.py` 中的 `VENV_PY`、`START_SCRIPT`、`BACKEND_LOG`、`MODEL_DIR` 改为你的实际路径后启动网关：

```bash
chmod +x scripts/start_qwen3vl_sglang.sh scripts/start_qwen35_gateway.sh
bash scripts/start_qwen35_gateway.sh
```

### 2.3 客户端部署（Windows）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

1. **下载 Whisper 权重**：将 `faster-whisper-large-v3-turbo` 放到 `models/faster-whisper-large-v3-turbo`。如直连 Hugging Face 较慢，可从 ModelScope 下载，pip 安装可使用国内镜像。
2. **配置 `.env`**：

```env
OPENAI_API_KEY=EMPTY
# 局域网直连填服务器 IP；跨网段走 SSH 隧道则保持 http://127.0.0.1:8000/v1
OPENAI_BASE_URL=http://<GPU_SERVER_IP>:8000/v1
OWNDIVE_MODEL=Qwen/Qwen3-VL-32B-Instruct-FP8
OWNDIVE_SAFETY_MODEL=Qwen/Qwen3-VL-32B-Instruct-FP8
OWNDIVE_ENABLE_THINKING=
OWNDIVE_AUTO_MANAGE_SERVER=true
```

若无法局域网直连，另开一个 PowerShell 窗口保持 SSH 端口转发：

```powershell
ssh -N -L 8000:127.0.0.1:8000 <user>@<GPU_SERVER_IP>
```

3. **运行测试与启动**：

```powershell
pytest -v                               # 当前 72 项单元测试全部通过
python -m owndive.main --mode local --audio
```

常用热键：`Ctrl+Space` 暂停/恢复，`Ctrl+Shift+Space` 唤出 HUD，双击 `Esc` 紧急停止。

---

## 3. 本地基模选型与实测对比

在同一套代码、键鼠控制、语音前端和分辨率配置下实测对比：

| 方案 | 思考模式 | 单步延迟 | 冷启动 | 坐标精度与体验 | 结论 |
|---|---|---|---|---|---|
| 云端 Computer-Use 旗舰 API | 默认 | 低 | — | 定位准，长链路规划和语音纠偏强 | 上限最高，但有 API 费用 |
| `Qwen/Qwen3.5-35B-A3B-FP8`（3B 激活 MoE） | 关 | `0.4–0.8s` | ~85s | 只能估整十/整五十坐标（如 `150,500`、`120,160`、`450,820`），小图标经常点偏 | 不适合直接做 GUI 点击 |
| `Qwen/Qwen3.5-35B-A3B-FP8`（3B 激活 MoE） | 开 | `13–17s` | ~85s | 语义纠错变好，但延迟暴涨 20 倍且偶发思考耗尽无动作；坐标依然粗糙（`180,460`、`500,820`） | 性价比低，放弃 |
| **`Qwen/Qwen3-VL-32B-Instruct-FP8`**（32B 稠密 VLM） | 无 | **`1.1–1.4s`** | **~55s** | 精细像素坐标（如 `604,513`、`739,763`、`148,710`），可结合 `inspect` 高清帧发现未点中并自纠 | **当前最佳免费本地方案** |

结论：
- 3B 激活 MoE 模型卡在自身 GUI 视觉定位上限，开思考换不来像素级精度，反而严重拖慢实时体验。
- 32B 稠密 Instruct VLM 在免费部署、响应速度、点击精度三者之间最均衡。
- 工程（Harness）决定系统下限（不死于解析、切窗、代理、复读等低级故障），基模仍决定陌生复杂界面的泛化上限。

---

## 4. 复现踩坑与迭代优化记录

以下按模块列出复现过程中实际遇到的 20 个问题。每条均按 **现象 / 根因 / 方案 / 文件** 记录。

### 一、Windows 10 环境与底层控制

#### 1. PySide6 6.12 在 Windows 10 启动报 DLL 错误
- **现象**：导入 `QtWidgets` 报 `ImportError: DLL load failed while importing QtWidgets [WinError 127]`。
- **根因**：Qt 6.12 依赖 Windows 11 系统 API，Windows 10 22H2（19045）缺失对应导出。
- **方案**：在依赖中锁定 LTS 版本 `PySide6-Essentials>=6.8.0,<6.9.0`。
- **文件**：`requirements.txt`、`pyproject.toml`

#### 2. Faster-Whisper CUDA 缺 `cublas64_12.dll`
- **现象**：启动时静默通过，真实开口说话时崩溃报 `Library cublas64_12.dll is not found`。
- **根因**：`ctranslate2` 检测到 CUDA，但未把 `site-packages/nvidia/*/bin` 加入 Windows DLL 搜索路径；且静音预热被 VAD 过滤，掩盖了初始化失败。
- **方案**：加载前通过 `os.add_dll_directory()` 注册 `nvidia/*/bin`，并在运行期捕获 CUDA 异常自动回退到 CPU。
- **文件**：`owndive/capture/stt.py`

#### 3. 鼠标移动被判定为“人工抢权”导致动作链中断
- **现象**：AI 移动鼠标后立刻触发暂停，后续连招全部被跳过。
- **根因**：`pynput` 默认调用 `SetCursorPos`，该 API 不会设置 `LLMHF_INJECTED` 标志，低级钩子把 AI 移动误认为人类物理操作。
- **方案**：Windows 下改用 Win32 `SendInput`（40 字节 x64 `INPUT` 结构体，`MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`），并在 `on_move` 中叠加 `_synthetic_until` 保护窗口。
- **文件**：`owndive/control/hid.py`、`owndive/control/interrupt.py`

#### 4. 64 位剪贴板粘贴中文偶发崩溃或粘出旧内容
- **现象**：中文输入失败、崩溃或粘贴出上一次的剪贴板内容。
- **根因**：`ctypes` 未显式声明 `argtypes`/`restype`，64 位句柄被默认截断为 32 位 `c_int`；且粘贴后 `0.06s` 就恢复剪贴板，Electron 应用还没读完。
- **方案**：补齐 `GlobalAlloc`/`GlobalLock`/`GetClipboardData`/`SetClipboardData` 的 64 位 `c_void_p` 签名；粘贴等待延长至 `0.30s`；32 字以内无换行文本优先走 `KEYEVENTF_UNICODE`。
- **文件**：`owndive/control/clipboard.py`、`owndive/control/hid.py`

#### 5. Windows 系统代理拦截局域网请求报 `502 Bad Gateway`
- **现象**：浏览器/PowerShell 可直连服务器，但 Python `httpx` 请求 `http://<GPU_SERVER_IP>:8000` 返回 `502 Bad Gateway`。
- **根因**：本机开启了 Windows 系统代理（如 `127.0.0.1:7890`），`httpx` 默认读取系统代理并将内网 IP 转发给代理。
- **方案**：新增 `should_bypass_proxy(url)` 判断回环/私网/链路本地地址，命中时向 `httpx.AsyncClient` 传 `trust_env=False`，不影响公网 API。
- **文件**：`owndive/config.py`、`owndive/brain/lifecycle.py`、`owndive/brain/vlm_stream.py`、`owndive/safety/two_tier.py`

#### 6. WebRTC 本地 STUN 超时与 UIPI 权限边界
- **现象**：存在 VPN/虚拟网卡时 WebRTC 连接超时；无法点击以管理员身份运行的游戏/客户端窗口。
- **根因**：默认 Google STUN 在内网/代理网卡下不可达；Windows UIPI 禁止普通权限进程向提权进程注入输入。
- **方案**：本地测试可清空 `stun_servers: []`；需操作提权窗口时，客户端需同步以管理员身份启动。
- **文件**：`config.yaml`

---

### 二、语音输入、VAD 与同音字纠偏

#### 7. 开口提示音清空人声 + 双层 VAD 截断尾音
- **现象**：说话刚开始就被吞掉，或句尾常被切掉半截。
- **根因**：`on_speech_start` 播放提示音触发 `is_mic_suppressed()` 直接 `reset()` 切句器；同时采集层和切句层两套静音超时叠加，导致切句器等不到尾静音帧。
- **方案**：移除开口提示音；统一单层 `UtteranceSegmenter` 切句，增加 `pre_roll_sec: 0.30` 和 `barge_in_onset_sec: 0.18` 防抖。
- **文件**：`owndive/capture/audio.py`、`owndive/capture/stt.py`、`owndive/engine.py`

#### 8. 短噪声触发 `voice_barge_in_active` 死锁
- **现象**：环境轻微异响后，Agent 永久停住不再执行任何步骤。
- **根因**：50ms 噪声毛刺将 `voice_barge_in_active` 置为 `True`，但未达到 `min_speech_sec` 被丢弃时未清除该标志。
- **方案**：增加 `on_speech_cancel` 回调复位，并在 `_reasoning_loop` 与异常处理路径加兜底清除。
- **文件**：`owndive/capture/stt.py`、`owndive/engine.py`

#### 9. 中文语音同音误识
- **现象**：联系人名、应用名、常见动词易转错（如应用名/人名出现近音字，或“播放”转成“剥饭”）。
- **根因**：通用 Whisper 缺少当前桌面上下文先验。
- **方案**：配置简体中文 `stt_initial_prompt` 和常用 `stt_hotwords`，并在每次转写时动态采集可见窗口标题注入热词；Prompt 中引导模型结合当前屏幕 UI 与上下文做近音纠偏。
- **文件**：`config.yaml`、`owndive/engine.py`、`owndive/brain/base.py`

---

### 三、流畅度与视觉清晰度优化

#### 10. 全量 JSON + TTS 播报导致交互迟缓
- **现象**：每步等待时间长，语音播报期间还阻塞/干扰收音。
- **根因**：等待整段 JSON 返回后才执行第一个动作，且默认开启 TTS 播报拉长回声抑制窗口。
- **方案**：参考 Skydive 架构改为 **SSE 流式紧凑行式 DSL**（逐行解析即刻执行）+ **Audio-In-Only**（默认 `tts_enabled: false`）。
- **文件**：`owndive/protocol.py`、`owndive/brain/vlm_stream.py`、`config.yaml`

#### 11. SGLang 忽略 `detail: "high"` 导致 `inspect` 无效
- **现象**：模型请求 `inspect` 高清检视后，小字依然模糊。
- **根因**：SGLang 会忽略 OpenAI 接口中的 `image_url.detail` 字段，巡航帧和高清帧实际收到的是同一张低分图。
- **方案**：巡航分辨率提至 `1280×720`（JPEG 质量 `88`）；模型发出 `inspect` 时，截屏端真正抓取最高 `1600px` 宽（`LANCZOS` 缩放、质量 ≥ `85`）的高清帧，且不覆盖普通巡航帧的差分基准 `_prev_arr`。
- **文件**：`config.yaml`、`owndive/capture/screen.py`、`owndive/engine.py`

---

### 四、模型输出解析与 Harness 鲁棒性

#### 12. DSL 解析静默吞包导致卡顿 30–100 秒
- **现象**：执行完第 1 次点击后，连续 20–90 次 HTTP `200 OK` 但既无动作也无日志输出，体感像“卡死”或“找不到目标”。
- **根因**：`action_history` 回喂的是带括号像素格式（如 `click(739, 763)`），模型被带偏后也输出括号/列表前缀/反引号/别名/JSON；原 `parse_dsl_line()` 严格只认顶格 `click 739,763`，不匹配直接丢弃且无任何警告日志。
- **方案**：
  - `action_history` 统一改为 `0..1000` 纯 DSL 格式（如 `click 739,763`），不再把像素括号格式喂回模型。
  - `parse_dsl_line()` 宽容解析函数括号、列表符（`- `/`1. `）、反引号、动词别名（`focus_window`/`open_app`/`unicode_type`/`hotkey`/`press`）、空格分隔坐标及 `wait(1.5s)`。
  - `step_stream()` 若 0 条 DSL 命中，自动尝试 JSON 解析兜底；仍为空时打 `WARNING` 并记录前 300 字原始输出。
  - 连续空轮自动注入格式提醒，达 4 轮则暂停并提示用户补充指引。
- **文件**：`owndive/protocol.py`、`owndive/brain/vlm_stream.py`、`owndive/engine.py`

#### 13. Prompt 硬编码示例词引发模型幻觉
- **现象**：用户只说“给联系人A发消息”未给正文时，模型自动输入并发送了 Prompt 里的示例词。
- **根因**：`SKYDIVE_DSL_PROMPT` 示例里写了具体问候语，小激活模型将其当成默认内容直接照抄。
- **方案**：移除具体问候语示例，新增“禁止编造未提及的消息内容/参数”硬规则，缺少关键信息时直接 `ask` 追问并多轮续接上下文。
- **文件**：`owndive/brain/base.py`、`owndive/engine.py`

#### 14. 低温度单轮复读连点
- **现象**：`temperature: 0.2` 下，模型在单次 SSE 回复里连续吐出 56 条完全相同的 `click(154, 221)` 直到打满 `max_tokens`。
- **根因**：低温度自回归重复退化，客户端未限制单轮重复动作。
- **方案**：单轮流内新增连续相同动作签名检测（`scroll` 除外），命中即刻 `break` 截断并重新截屏观察；同时限制单轮最多执行 `8` 个动作（`DONE`/`ASK` 除外）。
- **文件**：`owndive/engine.py`

#### 15. `done` 后竞态多发一次重复请求
- **现象**：日志打印 `Goal completed` 后约 0.3s 又完成了一次多余的 `/v1/chat/completions`。
- **根因**：`frame_queue.get()` 等待期间入队的意图未在当轮排空，导致 `DONE` 后残余意图再次触发推理。
- **方案**：在 `frame_queue.get()` 之后再次排空 `intent_queue`，并在 `ActionType.DONE` 中校验 `self._intent_epoch == step_epoch` 后排空队列再清空 `current_goal`。
- **文件**：`owndive/engine.py`

#### 16. 误切浏览器标签页 & 切窗 80 次死循环
- **现象**：切“飞书”时误切进浏览器里的云文档标签页；或切窗后模型连续 80 次重复调用 `focus`/`open`。
- **根因**：Edge 标题含 `\ufeff`/`\u200b` 等零宽字符且含应用关键词；Electron 存在极小辅助窗口；`SetForegroundWindow` 可能受 Windows 前台锁影响未生效；客户端无切窗循环熔断。
- **方案**：
  - 清洗零宽字符并剥掉首尾引号；匹配原生桌面应用时过滤浏览器标签页，并排除 `WS_EX_TOOLWINDOW` 与非最小化小窗口（`w<200` 或 `h<120`），同级优先面积最大窗口。
  - 切窗后用 `GetForegroundWindow()`（支持同进程 PID 匹配）校验是否真在前台，未生效则用 `HWND_TOPMOST`/`HWND_NOTOPMOST` 切换重试，仍失败则返回 `None` 走启动回退。
  - `open_app` 启动后轮询 `focus_window` 最多 `3s` + `0.4s` 绘制等待；窗口列表给当前前台窗口加 `[ACTIVE] ` 前缀。
  - 补充 `QQ音乐`/`QQMusic`/`汽水音乐` 等别名；连续聚焦同一目标第 2 次注入提示，第 3 次若已在前台则强制抓高清帧继续操作，否则熔断暂停提示用户。
- **文件**：`owndive/control/windows.py`、`owndive/control/hid.py`、`owndive/engine.py`

#### 17. 鼠标停手后 HUD 一直卡在“已让权”
- **现象**：用户移动鼠标后已完全停手，但 HUD 仍长期停留在“已让权 · 等待用户停手”。
- **根因**：空闲/问答态移动鼠标也会覆写 HUD 状态；没有到期恢复分支；光电鼠标微抖动持续续期 `_paused_until`。
- **方案**：仅在活跃任务且非手动暂停时显示让权提示；`on_move` 忽略 `< 6px` 微抖动；`_reasoning_loop` 在 `guard.is_paused()` 到期后自动恢复 HUD 状态；新指令进入时立即调用 `clear_yield()`。
- **文件**：`owndive/control/interrupt.py`、`owndive/engine.py`

---

### 五、按需 GPU 网关与推理适配

#### 18. 冷启动超过 60s 导致会话过期
- **现象**：模型刚加载完成（耗时 ~85s），网关却显示 `active_sessions: 0` 并开始 300s 倒计时。
- **根因**：服务端 `SESSION_TTL_SEC=60`，而客户端 `heartbeat_loop` 是在就绪后先 sleep `20s` 才发首次心跳。
- **方案**：`wait_until_ready()` 轮询等待期间定时发续租心跳；`heartbeat_loop()` 启动后立即先发一次心跳。
- **文件**：`owndive/brain/lifecycle.py`

#### 19. `GET /v1/models` 误重置空闲计时器 & SSE 断连报错
- **现象**：探活请求导致 5 分钟自动停服失效；客户端中途打断 SSE 时网关抛未捕获异常；上游开启压缩时客户端解压失败。
- **根因**：`/v1/models` 走了普通代理逻辑刷新了 `last_active_ts`；`stream_resp.write` 未捕获客户端断连；透传头未过滤 `content-encoding`。
- **方案**：`/v1/models` 转发时传 `touch_activity=False`（不刷新活跃时间、不触发唤醒、不计入 `in_flight_requests`）；捕获 `ConnectionResetError`/`BrokenPipeError`/`aiohttp.ClientError`；`_HOP_BY_HOP_HEADERS` 加入 `"content-encoding"`。
- **文件**：`scripts/qwen35_gateway.py`

#### 20. 思考模式预算截断与 `<think>` 标签泄漏
- **现象**：使用思考模型时，`step_stream()` 思考过程耗尽 512 token 预算吐不出动作，或分片拆开的 `<think>...</think>` 污染 DSL 解析。
- **根因**：流式接口硬编码了 `min(max_tokens, 512)` 且未做跨分片标签剥离。
- **方案**：`enable_thinking=True` 时放开完整 `max_tokens`（如 `2048`）；新增流式 `_ThinkTagFilter` 跨分片剥离 `<think>...</think>`（同时忽略 SGLang 分离出的 `reasoning_content`）；Tier-2 安全复核始终强制 `enable_thinking: false` 保证亚秒级拦截。
- **文件**：`owndive/brain/vlm_stream.py`、`owndive/safety/two_tier.py`

---

## 5. 已知局限与后续通用优化方向

当前已验证可稳定跑通日常任务（如打开桌面应用、IM 发消息、音乐搜歌点播与视觉悬停自纠）。若继续提升跨软件泛化鲁棒性，优先级最高的 3 项通用能力为：

1. **跨轮同坐标停滞检测**：现有防复读只拦同一轮内；当模型连续 2–3 轮点击同一坐标且画面差分几乎无变化时（例如在桌面误点文件夹底部文字触发了重命名），应自动提醒模型偏移位置或改用快捷键/资源管理器。
2. **Windows UI Automation（控件树 / SoM 编号）**：从系统 API 读取可点击控件的精确边界框并编号，让视觉模型直接选编号而非纯肉眼估像素，可显著抬高开源 VLM 的点击泛化精度。
3. **补充常用系统别名与语音降错**：如将 `"文件资源管理器"` 加入 `explorer.exe` 别名；进一步优化中文语音前端热词与断句阈值，减少后端模型纠错负担。
