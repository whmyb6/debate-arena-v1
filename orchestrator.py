"""对话编排：状态机 + 无限循环 + 停止/暂停控制。

设计要点（对应需求）：
- FR-3 永不自行停止：循环体不设轮次上限，仅在停止信号或不可恢复错误时退出；
- FR-4 停止及时：threading.Event 双重检查 + 可中断等待；
- FR-12 失败不中断：单次失败按退避重试，仍失败则记为该轮失败并继续；
- 空转保护：连续失败达阈值自动暂停（非长度限制，避免静默烧配额）。

断点续跑（resume_from）：
  把旧会话 events.jsonl 的轮次/seq/用量读回内存，写入**原会话目录**
  （追加模式），并从旧的最大轮次之后继续。这样：
    1. 上下文（window 内历史）与先前完全连续；
    2. seq 不重号，审计可全量拼接；
    3. transcript/events 单文件一体化，方便一次导出。

线程模型：
  run() 在后台线程中执行；所有对外通知通过 on_event 回调发回，
  由 GUI 侧转成 Qt Signal 派发到主线程，绝不在本线程碰界面。
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from config import LOG_DIR
from context import ConversationContext
from journal import Journal, create_session_dir
from llm_client import LlmClient
from models import (
    ChatMessage,
    LlmCallRecord,
    RunState,
    SessionConfig,
    Speaker,
    StopMode,
    Turn,
    new_session_id,
)
from stats import RunStats, estimate_tokens


#: 事件回调签名：(event_type: str, payload: dict) -> None
EventCallback = Callable[[str, dict[str, Any]], None]


class Orchestrator:
    """驱动双方模型无限对话。"""

    def __init__(
        self,
        config: SessionConfig,
        *,
        on_event: EventCallback | None = None,
        log_root: Path | None = None,
        resume_from: Path | None = None,
    ) -> None:
        self.config = config
        self.on_event = on_event or (lambda *_: None)
        self.log_root = Path(log_root or LOG_DIR)

        self.ctx = ConversationContext(window_turns=config.window_turns)
        # 上下文增强配置（热生效）
        self.ctx.set_context_budget(config.context_budget_chars)
        self.ctx.set_anchor_interval(config.anchor_interval)
        self.ctx.set_summary_interval(config.summary_interval)
        self.stats = RunStats()

        self.client_a = LlmClient(config.speaker_a)
        self.client_b = LlmClient(config.speaker_b)

        # -- 断点续跑准备：决定会话目录与初始轮次/seq --
        self._resume_ctx: dict[str, Any] = {}
        self._resume_last_turn: int = 0
        if resume_from is not None:
            self._resume_ctx = self._load_resume_state(Path(resume_from))
            self._resume_last_turn = int(self._resume_ctx.get("last_turn", 0) or 0)

        # 续跑时沿用旧会话目录（追加写），否则新建会话目录
        if resume_from is not None and self._resume_ctx.get("session_dir"):
            self.session_dir = Path(self._resume_ctx["session_dir"])
            self.session_id = self.session_dir.name
        else:
            self.session_id = new_session_id()
            self.session_dir = create_session_dir(self.log_root, self.session_id)

        self.journal = Journal(
            self.session_dir,
            config,
            append=resume_from is not None,
            seed_seq=self._resume_last_turn * 2,  # 每轮两条调用，作为起始兜底
        )

        # 若续跑：把旧轮次灌回上下文 + 恢复 seq 计数器（以事件流实测为准）
        if resume_from is not None and self._resume_ctx.get("turns"):
            for t in self._resume_ctx["turns"]:
                self.ctx.append_turn(t)
        max_seq = int(self._resume_ctx.get("max_seq", 0) or 0)
        if max_seq:
            # Journal 内部 seq 直接接续到已用最大值
            self.journal._seq = max_seq  # type: ignore[attr-defined]
        self._resume_summaries: dict[int, str] = dict(
            self._resume_ctx.get("summaries") or {}
        )

        self._state = RunState.IDLE
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._immediate_event = threading.Event()
        self._pause_event = threading.Event()  # 置位 = 暂停中
        self._thread: threading.Thread | None = None
        self._consecutive_failures = 0
        self.ctx.set_topic(config.topic)
        # 承接旧统计（断点续跑时界面数字与历史衔接）
        if resume_from is not None:
            self.stats.turns_completed = int(
                self._resume_ctx.get("turns_completed", 0) or 0
            )
            self.stats.turns_failed = int(self._resume_ctx.get("turns_failed", 0) or 0)
            self.stats.turns_interrupted = int(
                self._resume_ctx.get("turns_interrupted", 0) or 0
            )
            au = self._resume_ctx.get("a_usage") or {}
            bu = self._resume_ctx.get("b_usage") or {}
            self.stats.a.prompt_tokens = int(au.get("prompt_tokens", 0) or 0)
            self.stats.a.completion_tokens = int(au.get("completion_tokens", 0) or 0)
            self.stats.a.calls = int(au.get("calls", 0) or 0)
            self.stats.a.failures = int(au.get("failures", 0) or 0)
            self.stats.b.prompt_tokens = int(bu.get("prompt_tokens", 0) or 0)
            self.stats.b.completion_tokens = int(bu.get("completion_tokens", 0) or 0)
            self.stats.b.calls = int(bu.get("calls", 0) or 0)
            self.stats.b.failures = int(bu.get("failures", 0) or 0)

    # -- 断点续跑状态加载 ------------------------------------------------

    @staticmethod
    def _load_resume_state(session_dir: Path) -> dict[str, Any]:
        """读取旧会话目录，重建续跑所需的全部状态。

        返回字段：
          turns            list[Turn]       按时间序的完整历史（含失败轮占位）
          last_turn        int              最大轮次
          max_seq          int              最大 seq
          turns_completed / turns_failed / turns_interrupted  int
          a_usage / b_usage  dict           两侧用量
          session_dir      str              原会话目录（绝对路径）
          summaries        dict[int, str]   [§区间] 摘要（可由 ctx 重建，仅作冗余）
        """
        session_dir = Path(session_dir)
        events_path = session_dir / "events.jsonl"
        out: dict[str, Any] = {
            "turns": [],
            "last_turn": 0,
            "max_seq": 0,
            "turns_completed": 0,
            "turns_failed": 0,
            "turns_interrupted": 0,
            "a_usage": {},
            "b_usage": {},
            "session_dir": str(session_dir),
            "summaries": {},
        }
        # 兼容事件流分卷：events.jsonl 为首卷，其余 events.NNNNN.jsonl 按卷号追加。
        # 读取时按卷号升序拼接（保证时序），跳过缺失卷号。
        vol_paths: list[Path] = [events_path]
        for n in range(2, 10000):
            p = session_dir / f"events.{n:05d}.jsonl"
            if p.exists():
                vol_paths.append(p)
            else:
                break
        text_parts: list[str] = []
        for p in vol_paths:
            if p.exists() and p.stat().st_size > 0:
                try:
                    text_parts.append(p.read_text(encoding="utf-8"))
                except OSError:
                    continue
        if not text_parts:
            return out

        # 按 (turn, seq) 分组：每轮最多两条调用（A 提问 / B 回答）
        turn_map: dict[int, list[dict[str, Any]]] = {}
        max_seq = 0
        last_turn = 0
        for line in "\n".join(text_parts).splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") != "llm_call":
                continue
            seq = int(ev.get("seq", 0) or 0)
            turn = int(ev.get("turn", 0) or 0)
            max_seq = max(max_seq, seq)
            last_turn = max(last_turn, turn)
            turn_map.setdefault(turn, []).append(ev)

        # 重建 Turn
        for t in sorted(turn_map):
            calls = sorted(turn_map[t], key=lambda e: int(e.get("seq", 0)))
            turn = Turn(index=t)
            for e in calls:
                spk = str(e.get("speaker", ""))
                text = str(e.get("response_text") or "")
                ok = str(e.get("status", "")) == "ok"
                if spk == Speaker.A.value:
                    if ok:
                        turn.question = text
                    else:
                        turn.question = ""
                    if not ok:
                        turn.failed = True
                        turn.error = str(e.get("error") or "提问方调用失败")
                elif spk == Speaker.B.value:
                    if ok:
                        turn.answer = text
                    else:
                        turn.answer = ""
                    if not ok:
                        turn.failed = True
                        turn.error = str(e.get("error") or "回答方调用失败")
            # 若两条都失败但 error 为空，补一个默认占位
            if turn.failed and not turn.error:
                turn.error = "双方调用失败"
            out["turns"].append(turn)

        # 统计归集
        completed = failed = interrupted = 0
        for turn in out["turns"]:
            if turn.failed:
                failed += 1
            elif turn.question and turn.answer:
                completed += 1
            # 只有提问没有回答且未标记失败 → 中断轮
            elif turn.question and not turn.answer:
                interrupted += 1
        out["turns_completed"] = completed
        out["turns_failed"] = failed
        out["turns_interrupted"] = interrupted
        out["last_turn"] = last_turn
        out["max_seq"] = max_seq

        # 两侧用量
        usage_sum: dict[str, dict[str, int]] = {
            "a": {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "failures": 0},
            "b": {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "failures": 0},
        }
        for ev in turn_map.values():
            for e in ev:
                key = "a" if str(e.get("speaker", "")) == Speaker.A.value else "b"
                usage_sum[key]["calls"] += 1
                if str(e.get("status", "")) != "ok":
                    usage_sum[key]["failures"] += 1
                    continue
                u = e.get("usage") or {}
                if isinstance(u, dict):
                    usage_sum[key]["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
                    usage_sum[key]["completion_tokens"] += int(
                        u.get("completion_tokens", 0) or 0
                    )
        out["a_usage"] = usage_sum["a"]
        out["b_usage"] = usage_sum["b"]
        out["max_seq"] = max_seq
        return out

    # -- 状态 --------------------------------------------------------------

    @property
    def state(self) -> RunState:
        with self._state_lock:
            return self._state

    def _set_state(self, state: RunState) -> None:
        with self._state_lock:
            self._state = state
        self._emit("state", {"state": state.value, "label": state.label})

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            self.on_event(event_type, payload)
        except Exception:
            # 回调异常绝不能影响编排主流程
            pass

    # -- 控制 --------------------------------------------------------------

    def start(self) -> bool:
        """启动后台对话线程。已在运行则返回 False。"""
        if self._thread is not None and self._thread.is_alive():
            return False
        self._stop_event.clear()
        self._immediate_event.clear()
        self._pause_event.clear()
        self._consecutive_failures = 0
        self.stats.start()
        self._thread = threading.Thread(
            target=self._run_loop, name="debate-orchestrator", daemon=True
        )
        self._thread.start()
        return True

    def stop(self, *, immediate: bool = False) -> None:
        """发出停止信号。

        immediate=True：置位立即中断标志，正在进行的等待会被打断；
        否则等当前回答完成后再退出（优雅停止）。
        """
        self._emit("log", {"message": f"收到停止指令（{'立即' if immediate else '优雅'}）"})
        self.journal.log_event(
            "stop_requested", mode="immediate" if immediate else "graceful"
        )
        self._stop_event.set()
        if immediate:
            self._immediate_event.set()
        # 停止时顺带解除暂停，否则永久等待
        self._pause_event.clear()
        # 状态由循环体负责推进到 STOPPED；若线程已死则直接置位
        if self._thread is None or not self._thread.is_alive():
            self._set_state(RunState.STOPPED)

    def pause(self) -> None:
        if self.state is RunState.RUNNING:
            self._pause_event.set()
            self.stats.mark_paused()
            self._set_state(RunState.PAUSED)
            self.journal.log_event("paused")

    def resume(self) -> None:
        if self.state is RunState.PAUSED:
            self._pause_event.clear()
            self.stats.mark_resumed()
            self._set_state(RunState.RUNNING)
            self.journal.log_event("resumed")

    # -- 运行中热更新（GUI 调用，线程安全） --------------------------------

    def update_window_turns(self, window_turns: int) -> int:
        """运行中热更新滑动窗口大小。返回实际生效值。"""
        value = self.ctx.update_window_turns(window_turns)
        self.config.window_turns = value
        self.journal.log_event(
            "config_hot_updated", field="window_turns", value=value
        )
        self._emit("log", {"message": f"滑动窗口已热更新为 {value} 轮（运行中生效）"})
        return value

    def update_context_budget(self, budget_chars: int) -> None:
        """运行中热更新上下文预算（字符数）。"""
        self.ctx.set_context_budget(budget_chars)
        self.config.context_budget_chars = budget_chars
        self.journal.log_event("config_hot_updated", field="context_budget_chars",
                               value=budget_chars)
        self._emit("log", {"message": f"上下文预算已热更新为 {budget_chars} 字符"})

    def update_anchor_interval(self, interval: int) -> None:
        """运行中热更新回锚间隔（0 关闭）。"""
        self.ctx.set_anchor_interval(interval)
        self.config.anchor_interval = interval
        self.journal.log_event("config_hot_updated", field="anchor_interval",
                               value=interval)
        self._emit("log", {"message": f"回锚间隔已热更新为每 {interval} 轮"})

    def update_summary_interval(self, interval: int) -> None:
        """运行中热更新摘要间隔（0 关闭）。"""
        self.ctx.set_summary_interval(interval)
        self.config.summary_interval = interval
        self.journal.log_event("config_hot_updated", field="summary_interval",
                               value=interval)
        self._emit("log", {"message": f"摘要间隔已热更新为每 {interval} 轮"})

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: float = 3.0) -> bool:
        """等待线程收敛。返回是否已结束。"""
        if self._thread is None:
            return True
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    # -- 主循环 ------------------------------------------------------------

    def _run_loop(self) -> None:
        self._set_state(RunState.RUNNING)
        resume_note = ""
        if self._resume_ctx:
            # 续跑模式：先清掉中断残留的孤立轮次标题，避免重复
            orphan = self.journal.trim_orphan_turn_title()
            self._emit("log", {
                "message": (
                    f"（已从中断点恢复：第 {self._resume_last_turn} 轮结束后继续。"
                    f"历史 {self.ctx.total_turns} 轮 / seq ≤ {self._resume_ctx.get('max_seq', 0)}"
                    + ("；已清理残留的空轮次标题" if orphan is not None else "")
                    + "）"
                ),
                "level": "info",
            })
            resume_note = f"｜断点续跑（原轮次 {self._resume_last_turn}）"
        self.journal.log_event(
            "session_start",
            topic=self.config.topic,
            speaker_a=self.client_a.describe(),
            speaker_b=self.client_b.describe(),
            window_turns=self.config.window_turns,
            resuming_from=str(self.session_dir),
            resumed_turn=self._resume_last_turn,
        )
        self._emit("log", {
            "message": (
                f"会话开始{resume_note}，日志目录：{self.session_dir}"
            )
        })

        turn_index = self._resume_last_turn
        try:
            # >>> 无限循环：不设轮次上限，仅由停止信号或致命错误终止 <<<
            while not self._stop_event.is_set():
                if not self._wait_if_paused():
                    break  # 暂停期间收到停止

                turn_index += 1
                self._run_one_turn(turn_index)

                # 空转保护：连续失败过多则暂停并明确告知，而非静默狂试
                threshold = max(2, int(self.config.stall_pause_threshold or 5))
                if self._consecutive_failures >= threshold:
                    self.journal.log_event(
                        "auto_paused", consecutive_failures=self._consecutive_failures
                    )
                    self._emit("log", {
                        "message": (
                            f"连续失败 {self._consecutive_failures} 轮，已自动暂停。"
                            "请检查模型配置或网络后手动继续。"
                        ),
                        "level": "warning",
                    })
                    self._pause_event.set()
                    self.stats.mark_paused()
                    self._set_state(RunState.PAUSED)
        except Exception as exc:  # 编排层兜底，保证线程干净退出
            self.journal.log_event("fatal_error", error=str(exc))
            self._emit("log", {"message": f"发生致命错误：{exc}", "level": "error"})
            self._set_state(RunState.ERROR)
            return

        # 收尾
        self._emit("stats", self.stats.snapshot())
        self.journal.log_event("session_end", turns=turn_index)
        self._set_state(RunState.STOPPED)
        self._emit("finished", {
            "session_dir": str(self.session_dir),
            "turns": turn_index,
            "stats": self.stats.snapshot(),
        })

    def _wait_if_paused(self) -> bool:
        """若处于暂停则等待。返回 False 表示等待期间收到停止。"""
        while self._pause_event.is_set():
            if self._stop_event.is_set():
                return False
            time.sleep(0.1)
        return not self._stop_event.is_set()

    def _run_one_turn(self, turn_index: int) -> None:
        """执行一轮：A 提问 → B 回答。"""
        turn = Turn(index=turn_index)
        turn_start = time.time()

        # 先写轮次标题，再写内容，保证对话稿归属正确
        self.journal.log_turn_start(turn_index)

        # ---- A 提问 ----
        q = self._invoke(Speaker.A, turn_index)
        if self._stopped_before_continue() or q is None:
            turn.failed = True
            turn.error = "提问方调用失败或已停止"
            self._consecutive_failures += 1
            self.stats.record_turn(failed=True)
            # 失败轮同样写入历史：保证轮次计数与实际尝试次数一致，
            # 也保证界面统计每次都刷新。build_messages 会跳过失败轮，
            # 因此不会污染发给模型的提示词。
            self.ctx.append_turn(turn)
            self.journal.log_turn_end(turn)
            self._emit("turn_done", {"turn": turn_index, "failed": True})
            self._emit("stats", self.stats.snapshot())
            return
        if not q.strip():
            q = "（模型返回空内容）"
        turn.question = q
        self._emit("message", {
            "speaker": Speaker.A.value, "role": "question",
            "turn": turn_index, "text": q,
        })

        # ---- B 回答 ----
        # 优雅停止：A 已回答完毕但用户要停，则本轮到此为止，不再占用 B 的配额。
        # 这一轮既不算完成也不算失败，单独记为"中断"，避免统计口径失真。
        if self._stop_event.is_set():
            turn.failed = True
            turn.error = "用户停止：未继续请求回答方"
            self.stats.record_interrupted()
            self.ctx.append_turn(turn)
            self.journal.log_turn_end(turn, interrupted=True)
            self._emit("turn_done", {"turn": turn_index, "failed": True,
                                     "interrupted": True})
            self._emit("stats", self.stats.snapshot())
            return

        a = self._invoke(Speaker.B, turn_index)
        if not self._stopped_before_continue() and a is not None:
            if not a.strip():
                a = "（模型返回空内容）"
            turn.answer = a
            self._emit("message", {
                "speaker": Speaker.B.value, "role": "answer",
                "turn": turn_index, "text": a,
            })

        # ---- 收尾判定 ----
        ok = bool(turn.question) and bool(turn.answer)
        if ok:
            self._consecutive_failures = 0
            self.stats.record_turn(failed=False)
        else:
            turn.failed = True
            turn.error = turn.error or "回答方调用失败"
            self._consecutive_failures += 1
            self.stats.record_turn(failed=True)

        self.ctx.append_turn(turn)
        self.journal.log_turn_end(turn)
        # 摘要生成：每 summary_interval 轮对窗口外历史补摘要（幂等）
        if self.config.summary_interval > 0:
            self.ctx.maybe_summarize(
                interval=self.config.summary_interval,
                summarizer=self._summarizer_callable,
            )
        self._emit("turn_done", {"turn": turn_index, "failed": turn.failed})
        self._emit("stats", self.stats.snapshot())
        self._emit("log", {
            "message": f"第 {turn_index} 轮完成，耗时 {int(time.time() - turn_start)}s"
        })

    def _summarizer_callable(self, raw_text: str) -> str | None:
        """用回答方模型生成窗口外历史摘要。

        失败时返回 None，由上下文层降级为本地抽取式摘要。
        """
        try:
            result = self.client_b.chat(
                [
                    ChatMessage(
                        role="system",
                        content=(
                            "你是对话摘要助手。请把一段辩论对话压缩为 100 字以内的"
                            "共识摘要，保留双方确立的核心立场、关键定义与分歧点。"
                            "只输出摘要正文。"
                        ),
                    ),
                    ChatMessage(role="user", content=raw_text),
                ],
                timeout=60.0,
            )
            if result.ok and result.text.strip():
                return result.text.strip()
        except Exception:
            return None
        return None

    def _stopped_before_continue(self) -> bool:
        """是否需要中止后续动作。

        立即停止：只要置位即中止。
        优雅停止：置位后仍允许当前正在进行的调用完成——
          由于本实现是同步调用，等待返回期间不算"中止点"，
          因此这里对优雅模式不返回 True，由调用点按需判断。
        """
        if self._immediate_event.is_set():
            return True
        return False

    # -- 单次调用 ----------------------------------------------------------

    def _invoke(self, speaker: Speaker, turn_index: int) -> str | None:
        """构造提示词 → 留痕 → 调用 → 留痕。返回正文，失败返回 None。"""
        cfg = self.config.get_speaker(speaker)
        client = self.client_a if speaker is Speaker.A else self.client_b

        # 离题检测：提问方每轮检查，若最近 window 内辩题关键词命中不足则强制回锚
        force_anchor = False
        if speaker is Speaker.A and self.config.anchor_interval > 0:
            try:
                force_anchor = self.ctx.detect_drift()
            except Exception:
                force_anchor = False
            if force_anchor:
                self.journal.log_event(
                    "drift_detected", turn=turn_index,
                    action="force_anchor",
                )
                self._emit("log", {
                    "message": f"检测到话题漂移，第 {turn_index} 轮已强制回锚",
                    "level": "warning",
                })

        messages = self.ctx.build_messages(
            speaker, cfg.system_prompt,
            turn_index=turn_index,
            force_anchor=force_anchor,
        )
        seq = self.journal.next_seq()

        self._emit("calling", {
            "speaker": speaker.value,
            "turn": turn_index,
            "model": cfg.model,
        })

        def _on_retry(attempt: int, wait: float, err: str) -> None:
            self._emit("log", {
                "message": f"{speaker.label} 第 {attempt} 次重试（等待 {wait}s）：{err}",
                "level": "warning",
            })

        result = client.chat_with_retry(
            messages,
            max_retries=max(0, int(self.config.max_retries)),
            cancel_event=self._immediate_event,
            on_retry=_on_retry,
        )

        # ---- 留痕：无论成败都记录完整提示词 ----
        usage = dict(result.usage or {})
        estimated = False
        if result.ok and not usage:
            prompt_text = "\n".join(m.content for m in messages)
            pt = estimate_tokens(prompt_text)
            ct = estimate_tokens(result.text)
            usage = {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "estimated": True,
            }
            estimated = True

        record = LlmCallRecord(
            seq=seq,
            turn=turn_index,
            speaker=speaker.value,
            endpoint=cfg.chat_url,
            model=cfg.model,
            params={
                "temperature": result.request_body.get("temperature", cfg.temperature),
                "max_tokens": result.request_body.get("max_tokens", cfg.max_tokens),
                "timeout": cfg.timeout,
                "stream": False,
                "finish_reason": result.finish_reason,
                "truncated": result.truncated,
                "reasoning_tokens": result.reasoning_tokens,
            },
            prompt_messages=[m.to_dict() for m in messages],
            response_text=result.text,
            response_raw=result.raw if self.config.log_raw_response else None,
            latency_ms=result.latency_ms,
            usage=usage,
            status="ok" if result.ok else "error",
            error=result.error,
        )
        self.journal.log_call(record)

        self.stats.record_call(
            "a" if speaker is Speaker.A else "b",
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            estimated=estimated,
            failed=not result.ok,
        )

        if not result.ok:
            self._emit("log", {
                "message": f"{speaker.label} 调用失败：{result.error}",
                "level": "error",
            })
            return None

        # 有正文但被 token 截断：如实提示，不静默把半句话当完整论点
        if result.truncated:
            self._emit("log", {
                "message": (
                    f"{speaker.label} 的回答被 token 上限截断（可能不完整）。"
                    "可增大 max_tokens 或改用简洁的提示词。"
                ),
                "level": "warning",
            })
        return result.text

    # -- 测试辅助 ----------------------------------------------------------

    def run_synchronously(self, max_turns: int = 1) -> None:
        """同步执行有限轮次，仅供自动化测试使用（生产路径不经此方法）。

        注意：这不是生产行为——生产路径永远是 _run_loop 的无限循环。
        断点续跑对象调用时，从旧轮次之后开始，不重跑历史轮。
        """
        self.stats.start()
        self._set_state(RunState.RUNNING)
        start = max(1, self._resume_last_turn + 1)
        # 与 _run_loop 一致：续跑时先清掉中断残留的孤立轮次标题
        if self._resume_ctx:
            self.journal.trim_orphan_turn_title()
        for i in range(start, start + max_turns):
            if self._stop_event.is_set():
                break
            self._run_one_turn(i)
        self._set_state(RunState.STOPPED)
