---
AIGC:
  Label: '1'
  ContentProducer: '中移九天人工智能科技（北京）有限公司'
  ProduceID: '656d2828-ec6f-4b5e-81cc-158f53c65d50'
  ReservedCode1: '1.0'
  ContentPropagator: '中移九天人工智能科技（北京）有限公司'
  PropagateID: 'dbff6e8a-a4dd-4387-a2d5-ed38341fc691'
  ReservedCode2: ''
---
# 大模型对话博弈系统（Dual-LLM Debate Arena）

一个 Windows 桌面应用：由**两个可独立配置的大模型**分别担任「提问方」与「回答方」，
围绕用户给定的辩题**持续自动对话/辩论、永不自行停止**，直到用户点击停止。
全过程留痕**每一次发送给每一个大模型的完整提示词**。

- GUI：PySide6
- 语言：Python 3.11（项目自带虚拟环境）
- 唯一第三方依赖：PySide6；其余全部标准库
- 模型接入：**任意 OpenAI 兼容端点**（MobileWork 本机通道 / 本地服务 / 第三方均可）

---

## 一、快速开始

### 1.1 启动

```powershell
cd D:\workbuddy开发项目\大模型博弈系统
.venv\Scripts\python.exe main.py
```

> ⚠️ **必须用 `.venv\Scripts\python.exe` 运行。**
> 本机默认的 `python` 是 3.13，而 PySide6 在 3.13 下无法安装（源无匹配版本）。
> 项目虚拟环境固定为 Python 3.11 + PySide6 6.12.0，已就绪。
> 若直接双击 `main.py` 或用系统 python 运行，入口会给出明确提示而非崩溃。

### 1.2 首次配置

1. 右侧「提问方 A」标签填入：接口地址、API Key、模型名、系统提示词
2. 切到「回答方 B」标签填另一套配置（可点「复制 A 配置到 B」快速复用）
3. 点各自面板的「连接测试」确认通路可用
4. 填写「辩题」
5. 点「开始对话」

配置会自动保存。**密钥以 Windows DPAPI 加密存于 `secrets.dat`，`config.json` 内只存脱敏值。**

---

## 二、模型通道

本项目通过**标准 OpenAI 兼容协议**接入任意大模型端点。三种可选通道：

### 2.1 本机 MobileWork Web API 服务（推荐，当前已配置）

这是上一阶段交付的 `mobilework-openai-api` 服务，为 MobileWork 本机模型
提供标准 OpenAI 接口（`/v1/chat/completions`）。

**启动服务端**：

```powershell
cd D:\MobileWork\2026-11-26-17-19-41\mobilework-openai-api
python server.py                    # 默认 127.0.0.1:8788
python server.py --self-test        # 自检：配置 + 上游健康 + 模型清单
```

**本项目对应的配置**：

| 字段 | 值 |
| --- | --- |
| 接口地址 | `http://127.0.0.1:8788/v1` |
| API Key | 留空（服务端默认不校验） |
| 模型名 | `auto`（自动路由；也可写 `mw-auto/auto`） |

一键写入该配置：

```powershell
.venv\Scripts\python.exe setup_webapi_config.py
```

**服务端能力**：

| 路由 | 说明 |
| --- | --- |
| `/v1/chat/completions` | 对话补全 |
| `/v1/models` | 模型清单 |
| `/health` | 服务与上游健康检查 |

> 服务端背后仍是本机 MobileWork 上游代理（端口 7820），
> 因此**消耗的是当前登录账号的算力**，且需客户端处于运行状态。

### 2.2 直连本机上游代理（不经 8788）

| 字段 | 值 |
| --- | --- |
| 接口地址 | `http://127.0.0.1:7820/p/mw-auto/chat/completions` |
| API Key | 留空 |
| 模型名 | `auto` |

说明：端口由 `%USERPROFILE%\.mobilework\model-proxy-port` 决定，客户端重启后可能变化。
该上游没有 `/v1/models` 端点，根路径返回 404 属正常。

### 2.3 任意第三方 OpenAI 兼容端点

按目标服务填写 `base_url`（含 `/v1`）、`api_key`、`model` 即可。

---

## 三、界面说明

```
┌────────────────────────────────────────────────────────────┐
│ 运行指标（实时）：状态 / 运行时长 / 完成轮次                 │
│                  A 累计 tokens / B 累计 tokens / 合计 tokens │
├──────────────────────────────┬─────────────────────────────┤
│ 对话展示区                    │ 配置区                      │
│  · 提问方 A（蓝）             │  · 提问方 A 标签页           │
│  · 回答方 B（绿）             │  · 回答方 B 标签页           │
│  · 轮次分隔与系统提示          │  · 辩题与运行设置            │
│  · 自动滚动                   │  · 操作（保存/加载/复制）     │
├──────────────────────────────┴─────────────────────────────┤
│ [开始对话] [暂停] [停止对话]   [导出记录] [清空显示]  日志路径 │
└────────────────────────────────────────────────────────────┘
```

**统计条常驻可见**（按需求：不设自动熔断，但成本与时长始终透明）：

| 指标 | 含义 |
| --- | --- |
| 运行时长 | `HH:MM:SS`，**暂停期间不计入** |
| 完成轮次 | 1 轮 = A 提问 + B 回答 |
| A / B 累计 tokens | 优先取上游返回的真实值；上游未返回时按字符估算并标注 |
| 合计 tokens | 双方总和 |

---

## 四、运行设置

| 设置 | 默认 | 说明 |
| --- | --- | --- |
| 滑动窗口(轮) | 10 | 发往模型时只保留最近 N 轮；**日志始终存全量原文** |
| 停止模式 | 优雅停止 | 优雅＝当前回答完成后再停；立即＝立刻中断 |
| 失败重试次数 | 3 | 仅对连接类/5xx/429 重试，指数退避 1→2→4→8s |
| 保存原始响应全文 | 开 | 是否把上游原始 JSON 也写入日志 |

> 关于「失败重试」：对话**永不因长度而停止，也永不因失败自动暂停**。
> 模型调用失败会按次数重试，重试仍失败则计为该轮失败并继续下一轮
> （失败轮不计入上下文），由你手动决定暂停或停止。

---

## 五、日志（本项目重点）

每次运行生成独立目录：

```
logs/<会话id>/
├── events-YYYY-MM-DD.jsonl  当日结构化事件流（逐行 JSON，每日一个文件）
├── transcript.md            人类可读对话稿
├── session.json             本次会话配置快照（密钥脱敏）
└── _checkpoint.json         断点续跑进度快照
```

> **每日一个日志文件（v1.5.0）**：当天所有调用的 `llm_call` 事件都追加到
> 同一个 `events-YYYY-MM-DD.jsonl`。不再按 64MB 轮转 `events.NNNNN.jsonl` 分卷，
> 也不再为每次调用单独生成 `prompts/*.txt` 小文件（旧版曾单会话产生数千个小文件，
> 把小文件目录写满）。**同时只保留最近 30 天的日志**：启动时
> `prune_old_logs()` 会清理超过 `log_retention_days`（默认 30 天）的过期会话目录、
> 归档目录与每日事件文件；当前正在使用的会话永不删除（`keep_dirs` 保护）。
> 旧的 `events.jsonl` / `events.NNNNN.jsonl` 布局仍可被读取与续跑（完全兼容）。
>
> **成本模型优化（v1.5.1）**：失败调用轻量化（`status != ok` 时只记
> `prompt_digest`/`prompt_chars`，不再重复存提示词全文）；`response_raw` 仅失败时
> 保留；新增 `max_total_log_gb`（默认 50GB）总量上限；启动时 `migrate_legacy_logs()`
> 自动拆分旧单文件事件、清理重复 prompts 小文件、把外来文件移入 `attachments/`。

### 5.1 完整提示词

**每一次发送给任何一个大模型的完整提示词，都会原样落盘。**
这是项目的核心可追溯性承诺。

- 完整提示词内联在每条 `llm_call` 事件的 **`prompt_messages`** 字段
  （逐条 role + content），随每日事件文件一并留存。

一次 `llm_call` 事件包含：

| 字段 | 含义 |
| --- | --- |
| `seq` / `turn` / `speaker` | 全局序号 / 轮次 / 说话人 |
| `timestamp` | 调用发起时间（ISO8601 带时区） |
| `endpoint` / `model` | 实际调用的 URL 与模型名 |
| `params` | temperature / max_tokens / timeout |
| **`prompt_messages`** | **完整提示词（逐条 role + content）** |
| `response_text` | 模型返回正文 |
| `latency_ms` / `usage` | 耗时 / token 用量 |
| `status` / `error` | ok 或 error 及错误详情 |

### 5.2 安全

- API Key 在任何落盘文件（含日志、配置）中**一律脱敏**
- 即使密钥意外出现在提示词或响应正文里，写盘前也会被抹除
- 真实密钥仅存于 `secrets.dat`（Windows DPAPI 按当前用户加密）

自查是否有明文泄漏：

```powershell
.venv\Scripts\python.exe -c "import config; print(config.verify_no_plaintext_secret())"
```

---

## 六、测试

两套离线测试，合计 **231 项断言**，全部离线运行（用 Mock 上游），不消耗真实算力：

```powershell
.venv\Scripts\python.exe tests\test_core.py          # 核心 177 项
.venv\Scripts\python.exe tests\test_gui.py           # GUI 62 项（离屏渲染）
.venv\Scripts\python.exe tests\check_render.py       # 界面渲染像素检查（含配置防污染校验）
```

真实通道验证（需先启动对应服务）：

```powershell
.venv\Scripts\python.exe tests\verify_live.py         # 直连上游 7820
.venv\Scripts\python.exe tests\test_webapi_live.py    # 经 Web API 8788
.venv\Scripts\python.exe tests\verify_gui_webapi.py   # GUI × Web API 全链路
```

| 测试 | 断言数 | 覆盖 |
| --- | --- | --- |
| `test_core.py` | 177 | 协议构造、滑动窗口、日志留痕与对话稿结构、错误重试、推理模型截断自愈、无限循环、停止/暂停、失败不自动暂停、配置持久化 |
| `test_gui.py` | 62 | 控件齐备、配置校验、真实按钮链路（含复合主按钮状态机）、事件流渲染、导出、**防污染护栏** |
| `test_webapi_live.py` | 24 | 经 Web API 的真实双模型博弈、留痕核查、停止及时性 |
| `verify_gui_webapi.py` | 17 | GUI 加载 Web API 配置、连接测试、界面真实对话、渲染检查 |

**实测结果（v1.3.0）**：

- 核心 177 项通过，0 失败
- GUI 62 项通过，0 失败
- 经 Web API 真实双模型博弈 3 轮通过，0 失败
- GUI × Web API 全链路 17 项通过，0 失败
- 状态保持/配置自动保存端到端验证通过（A1–A5 状态保持 + B1–B3 配置自动保存 + 防污染护栏）

> 注意：`check_render.py` 会向界面填入 mock 配置并触发开始对话，因此内置了
> **config.json 防污染校验**（测试前后快照比对），并强制关闭自动保存，避免覆盖用户真实配置。

---

## 七、目录结构

```
大模型博弈系统/
├── .venv/                 虚拟环境（Python 3.11 + PySide6 6.12.0）
├── main.py                入口（含解释器与依赖自检）
├── gui.py                 PySide6 界面（支持 --resume/--headless/--no-autosave；状态保持/自动保存接线）
├── orchestrator.py        编排状态机（无限循环 / 停止 / 暂停 / 断点续跑）
├── llm_client.py          OpenAI 兼容客户端（超时 / 重试 / 截断自愈 / 连接测试）
├── context.py             滑动窗口 + 摘要 / 回锚 / 离题检测
├── journal.py             日志与完整提示词留痕（每日事件文件 + 30 天保留）
├── stats.py               运行时统计（token / 时长）
├── models.py              数据模型与脱敏
├── config.py              配置读写与 DPAPI 密钥保护
├── state.py               状态保持（state.json：会话目录/运行状态/窗口几何/模型摘要）
├── version.py             版本号与变更历史（HISTORY）
├── start_resume.py        断点续跑守护启动器（可选 --watchdog 卡死自愈）
├── tests/
│   ├── mock_llm.py        Mock 上游（含故障剧本）
│   ├── test_core.py       核心测试
│   ├── test_gui.py        GUI 冒烟测试
│   ├── check_render.py    渲染检查（含 config.json 防污染校验）
│   └── verify_live.py     真实通道验证
├── logs/                  运行日志（自动生成；每日一个事件文件，保留最近 30 天）
├── config.json            配置（密钥脱敏；热更新/连接测试成功后自动保存）
├── secrets.dat            密钥（DPAPI 加密）
├── state.json             状态保持文件（退出时写入，重启自动恢复）
└── 对话博弈系统_工作计划.md
```

---

## 八、实现要点

### 8.0 状态保持与配置自动保存（v1.1.0）

- **状态保持**：`state.py` 在会话开始/暂停/继续/退出时写入 `state.json`
  （最后会话目录、运行状态 RUNNING/PAUSED、窗口几何、双方模型摘要）。
  下次启动 `run_app` 自动检测 `should_restore()` 并 `auto_start_resume` 断点续跑，
  历史对话先渲染再自动继续；会话**自然结束**或空闲退出会清除恢复标记。
- **配置自动保存**：`_on_start` 开始对话、四个热更新参数（滑动窗口/上下文预算/
  回锚间隔/摘要间隔）、连接测试成功均自动写回 `config.json`，
  密钥始终走 `secrets.dat` DPAPI 加密（配置内脱敏）。
  界面加载配置时有 `_loading_config` 抑制，避免"加载≠修改"误写盘。
- 窗口标题带版本号（`v{__version__}`，见 `version.py`）。

### 8.1 无限循环与及时停止如何共存

- 循环条件只有 `while not stop_event.is_set()`，**没有轮次上限**
- 停止用 `threading.Event`，重试等待被切成 0.1s 片段，保证信号能及时响应
- 优雅停止：A 问完若已收到停止信号，不再请求 B，该轮记为「中断」（与「完成」「失败」区分统计）

### 8.2 滑动窗口不损伤可追溯性

裁剪**只发生在构造请求时**（`context.build_messages`），全量历史始终保留在
`ConversationContext._turns` 中并写入日志。因此：

> 发给模型的上下文会随窗口裁剪，但**日志里的完整提示词永远是未裁剪的原貌**。

### 8.3 线程模型

网络调用全在后台线程；事件经 Qt `Signal`（`QueuedConnection`）回主线程渲染。
主线程只做界面更新，因此长时间运行界面不会卡死。

### 8.4 失败分类

只有**连接类瞬时错误**（超时、断连、5xx、429、畸形响应）才重试；
4xx 参数/鉴权错误立即上抛，不浪费配额在必然失败的重试上。

### 8.5 推理模型截断自愈

许多大模型（如 `dsv4_910C`）是**推理模型**：先产出 `reasoning` 再产出 `content`。
若 `max_tokens` 偏小，token 会被 `reasoning` 全部吃掉，导致 `content` 为 `null`、
`finish_reason` 为 `length`。

程序对此有两层处理：

1. **识别而非误判**：明确报告「输出被 token 上限截断」，而不是含糊地说
   「未找到 content」（那会把用户引向根本不存在的协议问题）
2. **自动放大重试**：把 `max_tokens` 逐级翻倍（300 → 600 → 1200 → …，上限 32768）
   重新生成；调用结束后复位，不污染配置

若回答**有正文但被截断**（半句话），同样会被标记为不完整并提示用户，
而不会把半截内容当成完整论点静默使用。

---

## 九、已知边界

1. **依赖所选端点可用性**：第三方 Key 失效、余额不足会导致调用失败（会退避重试并最终计入失败轮）
2. **本机通道随客户端升级可能变化**：端口与路径基于实测，非官方公开契约
3. **token 估算**：上游未返回 `usage` 时按字符估算，界面会标注「token 含估算值」
4. **单轮内不流式**：为便于稳定统计与重试，当前采用非流式调用
5. **仅限本机使用**：本机通道等同当前登录账号算力，请勿对外暴露

---

## 十、常见问题

**Q：启动报错找不到 PySide6**
用 `.venv\Scripts\python.exe main.py` 运行，不要用系统 python。

**Q：连接测试失败**
检查接口地址是否完整（第三方需含 `/v1`；本机通道用 `/p/mw-auto/chat/completions`），
以及模型名是否正确。

**Q：模型一直失败怎么办**
对话不会自动暂停，失败轮会持续重试并计为该轮失败。若端点确实不可用
（网络/Key/端点宕机），建议手动暂停排查；日志
`events-YYYY-MM-DD.jsonl` 中有每条错误的详情。

**Q：想立即中止正在进行的漫长回答**
把「停止模式」改为「立即停止」。

**Q：日志占空间**
v1.5.0 起每日只生成一个事件文件 `events-YYYY-MM-DD.jsonl`，且启动时自动清理
超过 30 天的旧日志（`log_retention_days`，可在 `config.json` 调整）。
v1.5.1 起再叠加：失败调用轻量化（不再重复存提示词全文）、
日志总量上限 `max_total_log_gb`（默认 50GB，超限自动清理最旧会话）。
若仍需进一步节省空间，可在「运行设置」关闭「保存原始响应全文」。

---

*本项目位于 `D:\workbuddy开发项目\大模型博弈系统`。*
> MobileWork AI生成
