"""对话编排：状态机 + 无限循环 + 停止/暂停控制。

设计要点（对应需求）：
- FR-3 永不自行停止：循环体不设轮次上限，仅在停止信号或不可恢复错误时退出；
- FR-4 停止及时：threading.Event 双重检查 + 可中断等待；
- FR-12 失败不中断：单次失败按退避重试，仍失败则记为该轮失败并继续；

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
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from config import LOG_DIR
from context import ConversationContext
from journal import (
    Journal,
    create_session_dir,
    migrate_legacy_logs,
    prune_archived_volumes,
    prune_logs_by_total,
    prune_old_logs,
)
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
            # 超长会话只回放最近 N 轮为上下文历史（防启动内存/IO 爆炸）；
            # 测试中通过 config.resume_replay_turns=0 恢复"全部回放"旧行为。
            replay = int(getattr(config, "resume_replay_turns", 120) or 0)
            self._resume_ctx = self._load_resume_state(
                Path(resume_from), replay_turns=replay
            )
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
            max_volume_mb=float(config.max_event_volume_mb or 0),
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
        #: 会话轮次归档基准：从续跑起点（或 0）开始，新卷内每满 limit 轮归档
        self._roll_base_turn = int(self._resume_last_turn or 0)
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
    def _load_resume_state(
        session_dir: Path, replay_turns: int = 0
    ) -> dict[str, Any]:
        """读取旧会话目录，重建续跑所需的全部状态。

        replay_turns：需要**重建为上下文历史**的最近轮数上限。
        <=0 表示保留全部轮（旧行为，测试用）；>0 时只把最近 N 轮
        重建为 Turn，其余轮仅参与统计与 seq/turn 扫描——
        **避免把超长会话（数万轮、事件含完整提示词）全部灌进内存**，
        这是 v1 启动超长会话时系统卡死的核心性能根因。

        返回字段：
          turns            list[Turn]       上下文历史（replay 窗口内，含失败轮占位）
          last_turn        int              最大轮次（全局）
          max_seq          int              最大 seq（全局）
          turns_completed / turns_failed / turns_interrupted  int
          a_usage / b_usage  dict           两侧用量
          session_dir      str              原会话目录（绝对路径）
          summaries        dict[int, str]   [§区间] 摘要（可由 ctx 重建，仅作冗余）
        """
        session_dir = Path(session_dir)
        events_path = session_dir / "events.jsonl"
        # v1.5.0：事件流可能按天分文件（events-YYYY-MM-DD.jsonl）
        # 以及旧的按体积分卷（events.jsonl / events.NNNNN.jsonl）。统一枚举。 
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

        # ---- checkpoint 快速路径（增量恢复） ----
        # 有 checkpoint 时，last_turn/max_seq/统计直接读它，只回放最近 1-2 卷
        # 作上下文窗口，绝不全量扫描几十 GB（v1 超长会话启动卡死的根本原因）。
        cp = Journal.read_checkpoint(session_dir) if not hasattr(
            Journal, "_ck_disabled"
        ) else None
        cp_seq = 0
        cp_vol: str | None = None

        # 跨卷续跑基数：_chain.json 由后台自动归档（开新卷）时写入。
        # 若有，则以它为**轮次/seq/统计**的起点，再叠加本卷自身的 llm_call，
        # 保证跨卷重启后编号全局唯一不重号。
        chain_file = session_dir / "_chain.json"
        if chain_file.exists():
            try:
                chain = json.loads(chain_file.read_text(encoding="utf-8"))
                if isinstance(chain, dict):
                    out["last_turn"] = int(chain.get("last_turn", 0) or 0)
                    out["max_seq"] = int(chain.get("max_seq", 0) or 0)
                    out["turns_completed"] = int(
                        chain.get("turns_completed", 0) or 0
                    )
                    out["turns_failed"] = int(chain.get("turns_failed", 0) or 0)
                    out["turns_interrupted"] = int(
                        chain.get("turns_interrupted", 0) or 0
                    )
                    out["a_usage"] = dict(chain.get("a_usage") or {})
                    out["b_usage"] = dict(chain.get("b_usage") or {})
            except (OSError, json.JSONDecodeError):
                pass  # 链文件损坏时忽略，按单卷逻辑处理

        # ---- 应用 checkpoint 基数（若存在） ----
        # 优先级：chain（跨卷）< checkpoint（跨卷+轮级，更精细）。
        # checkpoint 是轮级落盘，last_turn/max_seq/统计 比 chain 更接近当前。
        if cp is not None:
            try:
                cp_seq = int(cp.get("seq", 0) or 0)
                cp_vol = str(cp.get("event_vol") or "")
            except (TypeError, ValueError):
                cp_seq = 0
                cp_vol = None
            if cp_seq > 0:
                out["last_turn"] = max(
                    int(out.get("last_turn", 0) or 0),
                    int(cp.get("last_turn", 0) or 0),
                )
                out["max_seq"] = max(
                    int(out.get("max_seq", 0) or 0),
                    int(cp.get("max_seq", 0) or 0),
                )
                for k in ("turns_completed", "turns_failed", "turns_interrupted"):
                    out[k] = max(int(out.get(k, 0) or 0), int(cp.get(k, 0) or 0))
                for side, key in (("a", "a_usage"), ("b", "b_usage")):
                    src = cp.get(key) or {}
                    if isinstance(src, dict):
                        base = dict(out.get(key) or {})
                        for f in ("prompt_tokens", "completion_tokens", "calls", "failures"):
                            base[f] = max(int(base.get(f, 0) or 0),
                                          int(src.get(f, 0) or 0))
                        out[key] = base

        # 需要回放上下文的事件文件：支持
        #   1) 旧版 events.jsonl / events.NNNNN.jsonl 分卷
        #   2) v1.5.0 每日文件 events-YYYY-MM-DD.jsonl
        # checkpoint 记录 event_vol 为「当时写入的文件名」，据此筛尾部兼容。
        def _vol_num(name: str) -> int:
            m = re.match(r"^events(?:\.(\d+))?\.jsonl$", name or "")
            if m and m.group(1):
                return int(m.group(1))
            return 1  # events.jsonl = 卷 1

        cp_num = _vol_num(cp_vol) if cp_vol else 0
        # 从 checkpoint 卷往前 2 卷开始（容忍 checkpoint 与最新卷之间还有写入）
        scan_from = max(1, cp_num - 2) if cp_num else 1
        only_tails = cp is not None and cp_seq > 0

        # 枚举实际存在的事件文件（旧分卷在前 + 每日文件按日期升序）
        day_files: list[tuple[str, Path]] = []
        legacy_vols: list[tuple[int, Path]] = []
        try:
            for p in session_dir.iterdir():
                if not p.is_file():
                    continue
                md = re.match(r"^events-(\d{4}-\d{2}-\d{2})\.jsonl$", p.name)
                if md:
                    day_files.append((md.group(1), p))
                    continue
                ml = re.match(r"^events(?:\.(\d{5}))?\.jsonl$", p.name)
                if ml:
                    legacy_vols.append((int(ml.group(1)) if ml.group(1) else 1, p))
        except OSError:
            pass
        day_files.sort(key=lambda x: x[0])
        legacy_vols.sort(key=lambda x: x[0])
        all_files: list[Path] = [p for _, p in legacy_vols] + [p for _, p in day_files]
        if not all_files:
            all_files = [events_path]

        # checkpoint 快速路径：只保留 checkpoint 记录的文件及其后的文件
        vol_paths: list[Path] = all_files
        if only_tails and cp_vol:
            names = [p.name for p in all_files]
            if cp_vol in names:
                idx = names.index(cp_vol)
                vol_paths = all_files[max(0, idx - 1):]
            else:
                # checkpoint 指向的文件不存在（已被保留清理删掉）：取最后两个
                vol_paths = all_files[-2:]
        elif only_tails:
            # 旧 checkpoint 无 event_vol：保守取最后两个文件
            vol_paths = all_files[-2:]

        # 流式逐行扫描（不拼接大字符串）。每行包含完整提示词/响应，
        # 超大会话下若全部转成 Turn 会内存爆炸，因此只保留窗口轮。
        cap = int(replay_turns or 0)
        #: 窗口轮前移阈值：动态弹出比 (last_turn - cap) 更旧的轮
        keep_from = 0
        #: 保留窗口轮事件 {turn: [ev, ...]}（OrderedDict 便于弹出最旧）
        turn_store: dict[int, list[dict[str, Any]]] = {}
        #: 流内轮级状态聚合（与窗口解耦，确保统计全量准确）：
        #: turn -> {"a_ok": bool, "b_ok": bool, "had_a": bool, "had_b": bool, "fail": bool}
        turn_status: dict[int, dict[str, Any]] = {}
        max_seq = 0
        last_turn = 0
        usage_sum: dict[str, dict[str, int]] = {
            "a": {
                "prompt_tokens": int((out.get("a_usage") or {}).get("prompt_tokens", 0) or 0),
                "completion_tokens": int((out.get("a_usage") or {}).get("completion_tokens", 0) or 0),
                "calls": int((out.get("a_usage") or {}).get("calls", 0) or 0),
                "failures": int((out.get("a_usage") or {}).get("failures", 0) or 0),
            },
            "b": {
                "prompt_tokens": int((out.get("b_usage") or {}).get("prompt_tokens", 0) or 0),
                "completion_tokens": int((out.get("b_usage") or {}).get("completion_tokens", 0) or 0),
                "calls": int((out.get("b_usage") or {}).get("calls", 0) or 0),
                "failures": int((out.get("b_usage") or {}).get("failures", 0) or 0),
            },
        }
        for p in vol_paths:
            if not p.exists() or p.stat().st_size <= 0:
                continue
            try:
                fh = open(p, "r", encoding="utf-8")
            except OSError:
                continue
            try:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("type") != "llm_call":
                        continue
                    try:
                        seq = int(ev.get("seq", 0) or 0)
                        turn = int(ev.get("turn", 0) or 0)
                    except (TypeError, ValueError):
                        continue
                    if seq > max_seq:
                        max_seq = seq
                    if turn > last_turn:
                        last_turn = turn

                    # 统计：checkpoint 模式下只为 checkpoint 之后的新行累加
                    # （基数已在上方应用，避免与 checkpoint 重复计数）
                    is_new = seq > cp_seq
                    if not only_tails or is_new:
                        key = "a" if str(ev.get("speaker", "")) == Speaker.A.value else "b"
                        ok_this = str(ev.get("status", "")) == "ok"
                        usage_sum[key]["calls"] += 1
                        if not ok_this:
                            usage_sum[key]["failures"] += 1
                        else:
                            u = ev.get("usage") or {}
                            if isinstance(u, dict):
                                usage_sum[key]["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
                                usage_sum[key]["completion_tokens"] += int(u.get("completion_tokens", 0) or 0)

                    # 轮级状态聚合（与窗口无关的全量口径；checkpoint 模式下仅新行）
                    if not only_tails or is_new:
                        ts = turn_status.setdefault(turn, {
                            "a_ok": False, "b_ok": False,
                            "had_a": False, "had_b": False, "fail": False,
                        })
                        if key == "a":
                            ts["had_a"] = True
                            if ok_this:
                                ts["a_ok"] = True
                        else:
                            ts["had_b"] = True
                            if ok_this:
                                ts["b_ok"] = True
                        if not ok_this:
                            ts["fail"] = True

                    # 上下文轮：仅保留窗口
                    if cap > 0:
                        # 最近 cap 轮：轮号 > last_turn - cap 的保留
                        keep_from = last_turn - cap + 1
                        turn_store.setdefault(turn, []).append(ev)
                        while turn_store and next(iter(turn_store)) < keep_from:
                            turn_store.pop(next(iter(turn_store)))
                    else:
                        turn_store.setdefault(turn, []).append(ev)
            finally:
                fh.close()

        # 重建 Turn（仅窗口轮）
        for t in sorted(turn_store):
            calls = sorted(turn_store[t], key=lambda e: int(e.get("seq", 0)))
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

        if not turn_store and last_turn == 0:
            # 没有任何 llm_call：可能是空目录/损坏
            out["max_seq"] = max_seq
            return out

        # 流内全量轮级统计（与窗口裁剪解耦）
        completed = failed = interrupted = 0
        for t in turn_status.values():
            if t.get("fail"):
                failed += 1
            elif t.get("a_ok") and t.get("b_ok"):
                completed += 1
            elif t.get("had_a") and not t.get("b_ok"):
                interrupted += 1
        # 跨卷/普通续跑统一口径：
        #   chain 存在时其快照为「归档那一刻」的基数 → 本卷流内另计（全量可加）
        #   无 chain 时本卷流内即全量
        out["turns_completed"] = int(out.get("turns_completed", 0) or 0) + completed
        out["turns_failed"] = int(out.get("turns_failed", 0) or 0) + failed
        out["turns_interrupted"] = (
            int(out.get("turns_interrupted", 0) or 0) + interrupted
        )
        out["last_turn"] = max(int(out.get("last_turn", 0) or 0), last_turn)
        out["max_seq"] = max(int(out.get("max_seq", 0) or 0), max_seq)
        out["a_usage"] = usage_sum["a"]
        out["b_usage"] = usage_sum["b"]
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
        # 启动即按保留上限清理历史归档卷（含 v1.4.0 遗留的无上限归档）
        if bool(getattr(self.config, "prune_archives_on_start", True)):
            try:
                result = prune_archived_volumes(
                    self.log_root,
                    max_volumes=int(getattr(self.config, "max_archived_volumes", 2)),
                    max_total_gb=float(getattr(self.config, "max_archived_total_gb", 80.0)),
                )
                if result["removed"] or result["failed"]:
                    self._emit("log", {
                        "message": (
                            f"归档保留清理：已删除 {len(result['removed'])} 个旧卷，"
                            f"删除失败 {len(result['failed'])} 个，"
                            f"保留 {len(result['kept'])} 个。"
                        ),
                        "level": "warning" if result["failed"] else "info",
                    })
            except Exception as exc:
                self._emit("log", {
                    "message": f"归档保留清理异常：{exc}", "level": "error",
                })
        # v1.5.0：按 log_retention_days（默认 30 天）清理过期会话目录与每日事件文件。
        # 当前正在使用的会话目录永不删除（keep_dirs）。
        try:
            days = int(getattr(self.config, "log_retention_days", 30) or 0)
            if days > 0:
                removed = prune_old_logs(
                    self.log_root,
                    retention_days=days,
                    keep_dirs={self.session_dir.name},
                )
                if removed["removed_dirs"] or removed["removed_files"]:
                    self._emit("log", {
                        "message": (
                            f"日志保留清理（保留最近 {days} 天）："
                            f"删除 {len(removed['removed_dirs'])} 个过期会话目录、"
                            f"{len(removed['removed_files'])} 个过期每日事件文件。"
                        ),
                        "level": "info",
                    })
        except Exception as exc:
            self._emit("log", {"message": f"日志保留清理异常：{exc}", "level": "error"})
        # v1.5.1：日志总量上限（GB）——超过时从最旧的会话开始清理。
        try:
            max_gb = float(getattr(self.config, "max_total_log_gb", 0) or 0)
            if max_gb > 0:
                over = prune_logs_by_total(
                    self.log_root, max_total_gb=max_gb,
                    keep_dirs={self.session_dir.name},
                )
                if over["removed_dirs"]:
                    self._emit("log", {
                        "message": (
                            f"日志总量超限（>{max_gb}GB："
                            f"{over['total_before_gb']:.1f}GB→{over['total_after_gb']:.1f}GB），"
                            f"已清理最旧会话 {len(over['removed_dirs'])} 个。"
                        ),
                        "level": "warning" if over["failed"] else "info",
                    })
        except Exception as exc:
            self._emit("log", {"message": f"日志总量清理异常：{exc}", "level": "error"})
        # v1.5.1：历史会话一次性存量治理（幂等）——旧单文件按天拆分、
        # 删除与事件重复的 prompts/*.txt 小文件、外来文件移入 attachments/。
        try:
            mig = migrate_legacy_logs(
                self.log_root, keep_dirs={self.session_dir.name}
            )
            if mig["split"] or mig["prompts_removed"] or mig["moved"]:
                self._emit("log", {
                    "message": (
                        "历史日志治理：拆分旧事件文件 "
                        f"{len(mig['split'])} 个会话、删除重复 prompts 小文件 "
                        f"{sum(mig['prompts_removed'].values())} 个、"
                        f"移出外来文件 {sum(len(v) for v in mig['moved'].values())} 个。"
                    ),
                    "level": "info",
                })
        except Exception as exc:
            self._emit("log", {"message": f"历史日志治理异常：{exc}", "level": "error"})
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

    # -- 自动归档（会话轮次上限） ------------------------------------------

    def _roll_to_new_volume(self, turn_index: int) -> bool:
        """当前会话达到轮次上限时，自动归档并开新卷。

        为保证跨卷可追溯且不产生复制 I/O：
          1. 把旧目录改名 .ARCHIVED.<时间戳>（原地 rename，秒级完成）；
          2. 在新目录写 _chain.json，记录 (last_turn, max_seq, 统计基数)；
          3. 更新 self.session_dir / self.session_id；
          4. 更新 state.json（下次重启从新卷续跑）。
        返回是否成功（调用方决定是否终止会话）。
        """
        try:
            from journal import archive_session_dir
            from state import keep_running_session

            if self.session_dir is None:
                return False
            base = self.session_dir.name
            # 在归档/替换之前捕获旧 journal 的 seq（之后 self.journal 会被替换成新对象）
            old_max_seq = int(self.journal._seq)  # type: ignore[attr-defined]
            new_dir = archive_session_dir(
                self.session_dir,
                self.log_root,
                max_archived_volumes=int(getattr(
                    self.config, "max_archived_volumes", 2)),
                max_archived_total_gb=float(getattr(
                    self.config, "max_archived_total_gb", 80.0)),
            )
            if new_dir is None:
                self._emit("log", {
                    "message": "会话归档失败（目录改名异常），本场会话将到此为止。"
                               "请手动整理 logs 目录后重新开始。",
                    "level": "error",
                })
                self.journal.log_event("volume_roll_failed", turn=turn_index)
                return False

            # 新的 Journal 直接指向新目录（无历史则初始化表头），
            # seq 接续旧卷最大 seq，保证跨卷不重号。
            new_journal = Journal(
                new_dir,
                self.config,
                append=False,
                seed_seq=old_max_seq,
                max_volume_mb=float(self.config.max_event_volume_mb or 0),
            )
            # 直接替换目录与 journal
            self.session_dir = new_dir
            self.session_id = new_dir.name
            self.journal = new_journal

            # 写 chain：跨卷基数
            chain = {
                "base_session": self.session_id,
                "archived_from": base,
                "last_turn": int(turn_index),
                "max_seq": int(old_max_seq),
                "turns_completed": int(self.stats.turns_completed),
                "turns_failed": int(self.stats.turns_failed),
                "turns_interrupted": int(self.stats.turns_interrupted),
                "a_usage": {
                    "prompt_tokens": int(self.stats.a.prompt_tokens),
                    "completion_tokens": int(self.stats.a.completion_tokens),
                    "calls": int(self.stats.a.calls),
                    "failures": int(self.stats.a.failures),
                },
                "b_usage": {
                    "prompt_tokens": int(self.stats.b.prompt_tokens),
                    "completion_tokens": int(self.stats.b.completion_tokens),
                    "calls": int(self.stats.b.calls),
                    "failures": int(self.stats.b.failures),
                },
                "archived_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            try:
                (self.session_dir / "_chain.json").write_text(
                    json.dumps(chain, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass

            # 更新 state.json 指向新目录
            try:
                keep_running_session(
                    str(self.session_dir), self.config.topic,
                    RunState.RUNNING, self.config,
                )
            except Exception:
                pass

            # 新卷首个 checkpoint：让跨卷续跑走快速路径
            try:
                self.journal.write_checkpoint(self._checkpoint_snapshot(turn_index))
            except Exception:
                pass

            # 告知界面
            self._emit("log", {
                "message": (
                    f"会话轮次达到上限（{self.config.max_turns_per_session} 轮），"
                    f"已自动归档旧日志并开启新卷。\n"
                    f"  归档：{Path(base)}\n"
                    f"  新卷：{self.session_dir}"
                ),
                "level": "warning",
            })
            return True
        except Exception as exc:
            self._emit("log", {
                "message": f"自动归档异常：{exc}",
                "level": "error",
            })
            return False

    def _maybe_roll(self, turn_index: int) -> bool:
        """检查是否到达会话轮次上限；是则自动归档并跨卷续跑。

        生产路径 _run_loop 与测试路径 run_synchronously 均调用，保证行为一致。
        返回 True 表示未触发归档（继续）；False 表示归档失败（应终止会话）。

        归档后重置基准：每个新卷独立计算轮数上限（避免同一轮重复触发归档）。
        """
        limit = int(self.config.max_turns_per_session or 0)
        if limit <= 0:
            return True
        base = getattr(self, "_roll_base_turn", 0)
        if turn_index - base < limit:
            return True
        # v1.4.1：默认不开新卷。到达轮次上限即结束本场会话，
        # 避免 .v2 无限追加把日志目录/磁盘吃满（用户口径："别开新卷"）。
        if not bool(getattr(self.config, "volume_roll_enabled", False)):
            try:
                self.journal.log_event(
                    "volume_roll_disabled", turn=int(turn_index), limit=int(limit)
                )
            except Exception:
                pass
            self._emit("log", {
                "message": (
                    f"会话轮次达到上限（{limit} 轮），按配置停止本场会话，"
                    "不开启新卷。需要跨卷续跑请显式开启 volume_roll_enabled。"
                ),
                "level": "warning",
            })
            return False
        if not self._roll_to_new_volume(turn_index):
            self._emit("log", {
                "message": "会话归档失败，本场已停止。请手动整理 logs 目录后重启。",
                "level": "error",
            })
            return False
        # 归档成功：重置本卷基准，新卷从当前轮重新计上限
        self._roll_base_turn = turn_index
        self._emit("log", {
            "message": (
                f"已开启新卷，新卷内轮次从第 {turn_index} 轮起重新计数。"
            ),
            "level": "info",
        })
        return True

    def _checkpoint_snapshot(self, turn_index: int) -> dict[str, Any]:
        """构造写 checkpoint 用的进度快照（last_turn/max_seq/统计）。"""
        try:
            return {
                "last_turn": int(turn_index),
                "max_seq": int(self.journal._seq),  # type: ignore[attr-defined]
                "turns_completed": int(self.stats.turns_completed),
                "turns_failed": int(self.stats.turns_failed),
                "turns_interrupted": int(self.stats.turns_interrupted),
                "a_usage": {
                    "prompt_tokens": int(self.stats.a.prompt_tokens),
                    "completion_tokens": int(self.stats.a.completion_tokens),
                    "calls": int(self.stats.a.calls),
                    "failures": int(self.stats.a.failures),
                },
                "b_usage": {
                    "prompt_tokens": int(self.stats.b.prompt_tokens),
                    "completion_tokens": int(self.stats.b.completion_tokens),
                    "calls": int(self.stats.b.calls),
                    "failures": int(self.stats.b.failures),
                },
            }
        except Exception:
            return {"last_turn": int(turn_index)}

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
        #: checkpoint 落盘节流：每 N 轮写一次（减少磁盘小写）
        ck_interval = max(1, int(getattr(self.config, "checkpoint_interval", 100) or 100))
        ck_last_seq = 0
        try:
            # >>> 无限循环：不设轮次上限，仅由停止信号或致命错误终止 <<<
            while not self._stop_event.is_set():
                if not self._wait_if_paused():
                    break  # 暂停期间收到停止

                turn_index += 1
                self._run_one_turn(turn_index)

                # ---- 会话轮次上限：自动归档并跨卷续跑 ----
                # 防止单目录无限膨胀（超长会话拖垮 I/O 与磁盘）。
                if not self._maybe_roll(turn_index):
                    self._stop_event.set()
                    break

                # ---- 检查点落盘（增量恢复用） ----
                try:
                    ck_seq = int(self.journal._seq)  # type: ignore[attr-defined]
                    if ck_seq - ck_last_seq >= ck_interval:
                        ck_last_seq = ck_seq
                        self.journal.write_checkpoint(self._checkpoint_snapshot(turn_index))
                except Exception:
                    pass

                # 空转保护已按用户要求移除（v1.3.0）：
                # 连续失败不再自动暂停，仅保留统计计数供界面展示，
                # 由用户手动决定暂停/停止。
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
            backoff_max=float(getattr(self.config, "retry_backoff_max", 30.0) or 30.0),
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
            # v1.5.1：response_raw 仅在失败/异常时保留（成功响应正文已在
            # response_text+usage 中，raw 多占 ~1.7KB/调用；评估报告 P3-7）
            response_raw=(
                result.raw
                if (self.config.log_raw_response and not result.ok)
                else None
            ),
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
            # 网关健康探活：连续失败时向界面发出状态事件（供提示，不自动暂停）
            self._consecutive_failures += 1
            self._emit("gateway_status", {
                "ok": False,
                "consecutive_failures": self._consecutive_failures,
                "error": result.error,
            })
            self._emit("stats", self.stats.snapshot())
            return None

        # 单次成功：重置连续失败计数（网关恢复）
        self._consecutive_failures = 0
        self._emit("gateway_status", {
            "ok": True,
            "consecutive_failures": 0,
        })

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
            if not self._maybe_roll(i):
                self._stop_event.set()
                break
            try:
                ival = max(1, int(getattr(self.config, "checkpoint_interval", 100) or 100))
                if i % ival == 0:
                    self.journal.write_checkpoint(self._checkpoint_snapshot(i))
            except Exception:
                pass
        self._set_state(RunState.STOPPED)
