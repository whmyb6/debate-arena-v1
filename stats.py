"""运行时统计：运行时长、轮次、token 累计。

用户明确要求：界面必须显示累计 token 预算与运行时长（且不设自动熔断）。
本模块只负责"统计与展示"，不做任何限制性判断。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

#: 粗略估算：中文约 1 字 ≈ 1 token，英文约 4 字符 ≈ 1 token。
#: 仅在上游未返回 usage 时使用，且会在界面标注为"估算"。
_CHARS_PER_TOKEN = 1.6


def estimate_tokens(text: str) -> int:
    """按字符数粗略估算 token。仅作兜底。"""
    if not text:
        return 0
    return max(1, int(len(text) / _CHARS_PER_TOKEN))


def format_duration(seconds: float) -> str:
    """把秒格式化为 HH:MM:SS。"""
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@dataclass
class SpeakerUsage:
    """单个说话人的累计用量。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    failures: int = 0
    #: 是否至少有一次是估算值
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class RunStats:
    """整场运行的统计。线程安全（内部加锁）。"""

    started_at: float | None = None
    #: 累计暂停时长（不计入运行时长）
    paused_accum: float = 0.0
    #: 本次进入暂停的时刻
    paused_since: float | None = None
    turns_completed: int = 0
    turns_failed: int = 0
    #: 因用户停止而未走完的轮次（既非完成也非失败，单独统计，避免误导）
    turns_interrupted: int = 0
    a: SpeakerUsage = field(default_factory=SpeakerUsage)
    b: SpeakerUsage = field(default_factory=SpeakerUsage)
    #: 必须用 RLock：snapshot() 持锁期间会调用 elapsed_seconds()，
    #: 后者也需要加锁，普通 Lock 会造成自锁死锁。
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # -- 生命周期 ----------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            self.started_at = time.time()
            self.paused_accum = 0.0
            self.paused_since = None

    def mark_paused(self) -> None:
        with self._lock:
            if self.paused_since is None:
                self.paused_since = time.time()

    def mark_resumed(self) -> None:
        with self._lock:
            if self.paused_since is not None:
                self.paused_accum += time.time() - self.paused_since
                self.paused_since = None

    @property
    def elapsed_seconds(self) -> float:
        """净运行时长：总时长减去暂停时长。"""
        with self._lock:
            if self.started_at is None:
                return 0.0
            now = time.time()
            total = now - self.started_at - self.paused_accum
            if self.paused_since is not None:
                total -= now - self.paused_since
            return max(0.0, total)

    # -- 记账 --------------------------------------------------------------

    def record_call(
        self,
        speaker_key: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated: bool = False,
        failed: bool = False,
    ) -> None:
        """记录一次模型调用。speaker_key 为 'a' 或 'b'。"""
        with self._lock:
            usage = self.a if speaker_key == "a" else self.b
            usage.calls += 1
            if failed:
                usage.failures += 1
                return
            usage.prompt_tokens += int(prompt_tokens)
            usage.completion_tokens += int(completion_tokens)
            if estimated:
                usage.estimated = True

    def record_turn(self, *, failed: bool = False) -> None:
        with self._lock:
            if failed:
                self.turns_failed += 1
            else:
                self.turns_completed += 1

    def record_interrupted(self) -> None:
        """记录一次因用户停止而未走完的轮次。"""
        with self._lock:
            self.turns_interrupted += 1

    # -- 快照 --------------------------------------------------------------

    def snapshot(self) -> dict[str, object]:
        """给界面用的统计快照。"""
        with self._lock:
            total = self.a.total_tokens + self.b.total_tokens
            return {
                "elapsed": format_duration(self.elapsed_seconds),
                "elapsed_seconds": self.elapsed_seconds,
                "turns_completed": self.turns_completed,
                "turns_failed": self.turns_failed,
                "turns_interrupted": self.turns_interrupted,
                "a_tokens": self.a.total_tokens,
                "b_tokens": self.b.total_tokens,
                "total_tokens": total,
                "a_prompt": self.a.prompt_tokens,
                "a_completion": self.a.completion_tokens,
                "b_prompt": self.b.prompt_tokens,
                "b_completion": self.b.completion_tokens,
                "estimated": self.a.estimated or self.b.estimated,
            }
