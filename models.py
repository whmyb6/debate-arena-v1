"""数据模型：说话人配置、对话轮次、日志事件。

设计原则：
1. 全部使用 dataclass，可序列化、可复现；
2. 任何含有密钥的字段在导出时统一走 mask_secret()，绝不落盘明文；
3. 模型通道统一为 OpenAI 兼容协议，故配置项以 base_url/api_key/model 为核心。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


# --------------------------------------------------------------------------
# 脱敏
# --------------------------------------------------------------------------

def mask_secret(value: str | None) -> str:
    """把密钥脱敏为可安全落盘的字符串。

    规则：保留前 3 位与后 2 位，中间固定为 ***；过短则整体遮蔽。
    """
    if not value:
        return ""
    text = str(value)
    if len(text) <= 6:
        return "***"
    return f"{text[:3]}***{text[-2:]}"


# --------------------------------------------------------------------------
# 枚举
# --------------------------------------------------------------------------

class Speaker(str, Enum):
    """对话双方。"""

    A = "A"  # 提问方
    B = "B"  # 回答方

    @property
    def label(self) -> str:
        return "提问方" if self is Speaker.A else "回答方"


class RunState(str, Enum):
    """编排状态机的全部状态。"""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"

    @property
    def label(self) -> str:
        return {
            RunState.IDLE: "空闲",
            RunState.RUNNING: "运行中",
            RunState.PAUSED: "已暂停",
            RunState.STOPPING: "停止中",
            RunState.STOPPED: "已停止",
            RunState.ERROR: "错误",
        }[self]


class StopMode(str, Enum):
    """停止模式。"""

    GRACEFUL = "graceful"  # 等当前回答完成后再停
    IMMEDIATE = "immediate"  # 立即中断

    @property
    def label(self) -> str:
        return "优雅停止" if self is StopMode.GRACEFUL else "立即停止"


# --------------------------------------------------------------------------
# 模型通道配置
# --------------------------------------------------------------------------

@dataclass
class SpeakerConfig:
    """单个说话人所用的模型配置（OpenAI 兼容）。"""

    name: str = "A"
    label: str = "提问方"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    system_prompt: str = ""
    temperature: float = 0.7
    #: 默认给足预算：推理模型会把大量 token 花在 reasoning 字段上，
    #: 预算过小会导致 content 为 null（finish_reason=length）。
    max_tokens: int = 4096
    timeout: float = 180.0
    #: 附加请求头，形如 {"X-Foo": "bar"}，用于特殊网关
    extra_headers: dict[str, str] = field(default_factory=dict)
    #: 重试退避封顶秒数（指数退避 1,2,4,... 不超过该值）；从 SessionConfig 透传
    retry_backoff_max: float = 30.0

    # -- 派生 --------------------------------------------------------------

    @property
    def chat_url(self) -> str:
        """规范化出真正的补全地址。

        兼容用户填写的多种形态：
          https://api.x.com          -> https://api.x.com/v1/chat/completions
          https://api.x.com/v1       -> https://api.x.com/v1/chat/completions
          https://api.x.com/v1/chat/completions -> 原样
        """
        raw = (self.base_url or "").strip().rstrip("/")
        if not raw:
            return ""
        if raw.endswith("/chat/completions"):
            return raw
        if raw.endswith("/v1"):
            return f"{raw}/chat/completions"
        return f"{raw}/v1/chat/completions"

    def to_dict(self, *, mask: bool = True) -> dict[str, Any]:
        """导出为字典；mask=True 时对密钥脱敏（落盘用）。"""
        data = asdict(self)
        data["api_key"] = mask_secret(self.api_key) if mask else self.api_key
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeakerConfig":
        """从字典还原；忽略未知字段以免旧配置直接崩。"""
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in (data or {}).items() if k in known}
        return cls(**clean)


# --------------------------------------------------------------------------
# 会话配置
# --------------------------------------------------------------------------

@dataclass
class SessionConfig:
    """一次完整博弈会话的配置。"""

    topic: str = ""
    speaker_a: SpeakerConfig = field(default_factory=lambda: SpeakerConfig(
        name="A", label="提问方",
    ))
    speaker_b: SpeakerConfig = field(default_factory=lambda: SpeakerConfig(
        name="B", label="回答方",
    ))
    #: 滑动窗口保留的最近轮数
    window_turns: int = 10
    #: 上下文预算（字符数）：窗口内消息超限时从远向近裁剪；0 = 不启用
    context_budget_chars: int = 0
    #: 回锚间隔（轮）：每 N 轮在指令中重申辩题；0 = 不启用
    anchor_interval: int = 0
    #: 摘要间隔（轮）：每 N 轮对窗口外历史生成滚动摘要；0 = 不启用
    summary_interval: int = 0
    #: 停止模式
    stop_mode: StopMode = StopMode.GRACEFUL
    #: 单次调用失败的最大重试次数
    max_retries: int = 3
    #: 是否保存原始响应全文到日志
    log_raw_response: bool = True
    #: 单场会话的轮次上限；达到后按 volume_roll_enabled 决定归档开新卷或停止。
    #: 0 表示不限制（保持旧行为）。默认 20000，避免单目录无限膨胀。
    max_turns_per_session: int = 20000
    #: 归档日志卷保留上限（份数）；超出时从最旧的开始删除。0 = 不保留归档卷。
    #: 防止 v1.4.0 的"只归档不清理"把磁盘写满（曾累积 28 卷 / 767GB）。
    max_archived_volumes: int = 2
    #: 归档日志卷总量上限（GB）；与份数上限同时生效。0 = 不限制。
    max_archived_total_gb: float = 80.0
    #: 达到轮次上限时是否自动归档并开新卷（.v2 跨卷续跑）。
    #: 默认 False：到达上限即停止会话，不再产生新卷。
    volume_roll_enabled: bool = False
    #: 启动时是否按保留上限清理历史归档卷（对已存在的旧归档同样生效）。
    prune_archives_on_start: bool = True
    #: 单卷事件日志体积上限（MB）；0 表示不分卷（旧行为）。
    max_event_volume_mb: float = 64.0
    #: 单次调用重试退避的封顶秒数（指数退避 1,2,4,... 不超过该值）。
    #: 防止网关持续不可用时无限退避拖死系统。
    retry_backoff_max: float = 30.0
    #: 断点续跑时回放为上下文历史的最近轮数。
    #: 超长会话（数万轮）只回放最近 N 轮，避免启动时内存/IO 爆炸；
    #: 其余仅做统计与轮次定位。0 表示回放全部（旧行为，测试用）。
    resume_replay_turns: int = 120
    #: checkpoint 落盘间隔（轮）：每 N 轮写一次轻量进度快照，
    #: 供断点续跑做增量恢复（避免重读几十 GB 历史）。0 表示关闭。
    checkpoint_interval: int = 100
    #: 日志保留天数（v1.5.0）：超过该天数的会话目录 / 每日事件文件在启动时
    #: 自动清理；0 表示不清理（保留全部）。
    log_retention_days: int = 30
    #: 日志总量上限（GB，v1.5.1）：超过时从最旧的会话开始清理；0 表示不限制。
    max_total_log_gb: float = 50.0

    def to_dict(self, *, mask: bool = True) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "speaker_a": self.speaker_a.to_dict(mask=mask),
            "speaker_b": self.speaker_b.to_dict(mask=mask),
            "window_turns": self.window_turns,
            "context_budget_chars": self.context_budget_chars,
            "anchor_interval": self.anchor_interval,
            "summary_interval": self.summary_interval,
            "stop_mode": self.stop_mode.value,
            "max_retries": self.max_retries,
            "log_raw_response": self.log_raw_response,
            "max_turns_per_session": self.max_turns_per_session,
            "max_archived_volumes": self.max_archived_volumes,
            "max_archived_total_gb": self.max_archived_total_gb,
            "volume_roll_enabled": self.volume_roll_enabled,
            "prune_archives_on_start": self.prune_archives_on_start,
            "max_event_volume_mb": self.max_event_volume_mb,
            "retry_backoff_max": self.retry_backoff_max,
            "resume_replay_turns": self.resume_replay_turns,
            "checkpoint_interval": self.checkpoint_interval,
            "log_retention_days": self.log_retention_days,
            "max_total_log_gb": self.max_total_log_gb,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionConfig":
        data = data or {}
        cfg = cls(topic=data.get("topic", ""))
        if isinstance(data.get("speaker_a"), dict):
            cfg.speaker_a = SpeakerConfig.from_dict(data["speaker_a"])
        if isinstance(data.get("speaker_b"), dict):
            cfg.speaker_b = SpeakerConfig.from_dict(data["speaker_b"])
        cfg.window_turns = int(data.get("window_turns", cfg.window_turns))
        cfg.context_budget_chars = int(
            data.get("context_budget_chars", cfg.context_budget_chars)
        )
        cfg.anchor_interval = int(data.get("anchor_interval", cfg.anchor_interval))
        cfg.summary_interval = int(data.get("summary_interval", cfg.summary_interval))
        try:
            cfg.stop_mode = StopMode(data.get("stop_mode", cfg.stop_mode.value))
        except ValueError:
            pass
        cfg.max_retries = int(data.get("max_retries", cfg.max_retries))
        cfg.log_raw_response = bool(data.get("log_raw_response", True))
        cfg.max_turns_per_session = int(
            data.get("max_turns_per_session", cfg.max_turns_per_session)
        )
        cfg.max_archived_volumes = max(0, int(
            data.get("max_archived_volumes", cfg.max_archived_volumes)
        ))
        cfg.max_archived_total_gb = max(0.0, float(
            data.get("max_archived_total_gb", cfg.max_archived_total_gb)
        ))
        cfg.volume_roll_enabled = bool(
            data.get("volume_roll_enabled", cfg.volume_roll_enabled)
        )
        cfg.prune_archives_on_start = bool(
            data.get("prune_archives_on_start", cfg.prune_archives_on_start)
        )
        cfg.max_event_volume_mb = float(
            data.get("max_event_volume_mb", cfg.max_event_volume_mb)
        )
        cfg.retry_backoff_max = float(
            data.get("retry_backoff_max", cfg.retry_backoff_max)
        )
        cfg.resume_replay_turns = int(
            data.get("resume_replay_turns", cfg.resume_replay_turns)
        )
        cfg.checkpoint_interval = int(
            data.get("checkpoint_interval", cfg.checkpoint_interval)
        )
        cfg.log_retention_days = max(0, int(
            data.get("log_retention_days", cfg.log_retention_days)
        ))
        cfg.max_total_log_gb = max(0.0, float(
            data.get("max_total_log_gb", cfg.max_total_log_gb)
        ))
        return cfg

    def get_speaker(self, speaker: Speaker) -> SpeakerConfig:
        return self.speaker_a if speaker is Speaker.A else self.speaker_b


# --------------------------------------------------------------------------
# 对话轮次与消息
# --------------------------------------------------------------------------

@dataclass
class Turn:
    """一轮对话：A 的提问 + B 的回答。"""

    index: int
    question: str = ""
    answer: str = ""
    #: 本轮是否发生了调用失败
    failed: bool = False
    #: 失败原因（失败时非空）
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChatMessage:
    """一条待发送给模型的消息。"""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


# --------------------------------------------------------------------------
# 日志事件
# --------------------------------------------------------------------------

@dataclass
class LlmCallRecord:
    """一次模型调用的完整留痕记录。

    核心字段是 prompt_messages —— 发送给该模型的完整提示词（逐条 role+content）。
    这是本项目"可追溯"要求的落点，任何裁剪逻辑都不得影响它。
    """

    seq: int
    turn: int
    speaker: str
    endpoint: str
    model: str
    params: dict[str, Any]
    prompt_messages: list[dict[str, str]]
    response_text: str = ""
    response_raw: Any = None
    latency_ms: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).astimezone().isoformat()
    )

    @property
    def prompt_full_text(self) -> str:
        """把完整提示词渲染为人类可读文本（用于 prompts/ 分档存档）。"""
        lines: list[str] = []
        for i, msg in enumerate(self.prompt_messages, 1):
            role = msg.get("role", "?")
            content = msg.get("content", "")
            lines.append(f"===== message[{i}] role={role} =====")
            lines.append(content if isinstance(content, str) else str(content))
            lines.append("")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # prompt_messages 保留结构化形态，便于程序化比对
        return data


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------

def now_stamp() -> str:
    """本地时间戳，用于目录名。"""
    return time.strftime("%Y-%m-%d_%H-%M-%S")


def new_session_id() -> str:
    """生成会话 id：时间戳 + 毫秒，避免同一秒重复。"""
    return f"{now_stamp()}_{int(time.time() * 1000) % 1000:03d}"
