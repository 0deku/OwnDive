# OwnDive

**Own your Skydive** — 可本地/自部署的实时语音 + 视觉桌面 Computer-Use Agent。

使用自有 GPU 服务器部署开源视觉模型（推荐 `Qwen/Qwen3-VL-32B-Instruct-FP8`），配合 CPU 常驻按需启停网关，**零 API 费用、空闲 0 显存占用、退出 5 分钟自动停服**。

详细踩坑、模型实测对比与 20 个工程优化记录见 [`REPRODUCTION.md`](./REPRODUCTION.md)。

---

## 核心特性

- **零 API 成本 + 按需 GPU 网关**（`scripts/qwen35_gateway.py`）：网关常驻 CPU 监听 `8000` 端口；客户端启动自动唤醒 SGLang（`8001`），退出或心跳超时后闲置 `300s` 自动释放显存。
- **SSE 流式紧凑行式 DSL**（`owndive/protocol.py`、`owndive/brain/vlm_stream.py`）：逐行解析即刻执行，配合 `1280×720`（质量 `88`）巡航帧与按需 `1600px` `LANCZOS` 高清 `inspect` 帧，单步延迟约 **`1.1–1.4s`**。
- **宽容解析与防卡死护栏**（`owndive/engine.py`、`owndive/control/windows.py`）：
  - 兼容括号/列表符/反引号/别名/空格坐标，0 命令自动 JSON 兜底并记录告警日志；
  - 单轮重复动作签名截断 + 单轮 `8` 步上限 + 连续空轮熔断；
  - 原生桌面应用切窗过滤浏览器标签与极小辅助窗口，支持 `[ACTIVE]` 前台感知、`GetForegroundWindow()` 校验及切窗循环熔断。
- **全时语音 + 同音字纠偏**（`owndive/capture/stt.py`）：本机 `faster-whisper-large-v3-turbo` 转写（支持 CUDA DLL 自动注册与 CPU 回退）、`0.30s` `pre_roll`、动态窗口标题热词、语音打断（barge-in）。
- **人工优先让权 & 双层安全栈**（`owndive/control/`、`owndive/safety/`）：Win32 `SendInput`（带 `LLMHF_INJECTED`）、64 位剪贴板 + `KEYEVENTF_UNICODE` 中文输入、微抖动过滤与让权自动恢复、两层同步安全审核（高风险动作 Review Pause）。
- **Qt6 透明悬浮 HUD**（`owndive/overlay/qt_hud.py`）：兼容 Windows 10/11（锁定 `PySide6-Essentials 6.8.x` LTS），实时状态、对话记录、点击标注。
- **自动绕过系统代理**（`owndive/config.py`）：回环/私网/链路本地地址自动使用 `trust_env=False`，避免本机代理拦截内网推理服务器报 `502`。

---

## 快速开始

### 1. Linux GPU 服务端（推荐 ≥ 44 GB 空闲显存）

```bash
export VENV_PY=/path/to/sglang-venv/bin/python
export MODEL_DIR=/path/to/models/Qwen3-VL-32B-Instruct-FP8
chmod +x scripts/start_qwen3vl_sglang.sh scripts/start_qwen35_gateway.sh
bash scripts/start_qwen35_gateway.sh
```

### 2. Windows 客户端

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

1. 将 `faster-whisper-large-v3-turbo` 权重放置到 `models/faster-whisper-large-v3-turbo`。
2. 编辑 `.env`：
   - 局域网直连：设置 `OPENAI_BASE_URL=http://<GPU_SERVER_IP>:8000/v1`
   - SSH 端口转发：保持 `http://127.0.0.1:8000/v1`，并另开终端运行：
     ```powershell
     ssh -N -L 8000:127.0.0.1:8000 <user>@<GPU_SERVER_IP>
     ```
3. 运行测试并启动：

```powershell
pytest -v
python -m owndive.main --mode local --audio
```

### 常用热键

| 热键 | 作用 |
|---|---|
| `Ctrl+Space` | 暂停 / 恢复 |
| `Ctrl+Shift+Space` | 唤出 HUD 并取消静音 |
| 双击 `Esc` | 紧急停止 |

---

## 本地模型对比摘要

| 模型 | 思考模式 | 单步延迟 | 定位精度与体验 |
|---|---|---|---|
| `Qwen/Qwen3.5-35B-A3B-FP8` | 关 | `0.4–0.8s` | 仅能粗估整十坐标，小图标易点偏 |
| `Qwen/Qwen3.5-35B-A3B-FP8` | 开 | `13–17s` | 语义纠错变好，但延迟过高且精度未质变 |
| **`Qwen/Qwen3-VL-32B-Instruct-FP8`** | 无 | **`1.1–1.4s`** | **精细坐标 + 可自纠，当前默认推荐** |

更多细节与完整踩坑清单请阅读 [`REPRODUCTION.md`](./REPRODUCTION.md)。

---

## License

MIT License — see [`LICENSE`](./LICENSE).
