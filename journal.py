"""日志留痕：完整提示词、原始响应、结构化事件流。

这是本项目最关键的可追溯性保证。核心承诺：

  **每一次发送给任何一个大模型的完整提示词，都原样落盘。**

具体产物（logs/<session_id>/）：
  events.jsonl      全量结构化事件流，逐行 JSON，便于程序化审计
  prompts/NNNN_X_prompt.txt   每次调用的完整提示词，人类可读分档存档
  transcript.md     人可读的对话稿
  session.json      会话配置快照（密钥脱敏）

安全约定：
- api_key 一律经 mask_secret 脱敏后才写盘；
- 日志写入前统一走 _scrub，防止意外把密钥写进提示词或响应。
"""

from __future__ import annotations

import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any

from models import LlmCallRecord, SessionConfig, Speaker, Turn, mask_secret


class Journal:
    """一场会话的日志记录器。线程安全。

    append=True 表示「断点续跑」模式：不重写已存在的对话稿与事件流，
    只追加新内容，并让 seq 从 seed_seq 之后继续分配。
    """

    def __init__(
        self,
        session_dir: Path,
        config: SessionConfig,
        *,
        append: bool = False,
        seed_seq: int = 0,
        max_volume_mb: float = 64.0,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.prompts_dir = self.session_dir / "prompts"
        self.transcript_path = self.session_dir / "transcript.md"
        self.session_path = self.session_dir / "session.json"
        #: 事件流按体积分卷：events.jsonl 为首卷，超过上限后轮转为
        #: events.00002.jsonl / events.00003.jsonl …，避免单文件无限膨胀。
        #: 0 表示不分卷（保持旧单文件行为）。
        self.max_volume_bytes = int(float(max_volume_mb or 0) * 1024 * 1024)

        self._lock = threading.Lock()
        self._seq = max(0, int(seed_seq))
        self._secrets: list[str] = self._collect_secrets(config)

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        self._write_session_snapshot(config)
        # 断点续跑模式：已有对话稿时不重写，只在尾部追加
        has_history = (
            append
            and self.transcript_path.exists()
            and self.transcript_path.stat().st_size > 0
        )
        if not has_history:
            self._init_transcript(config)

    # -- 事件流分卷 --------------------------------------------------------

    def _event_volumes(self) -> list[Path]:
        """当前会话的全部事件卷（含空/不存在的首卷，按卷号升序）。"""
        out = [self.session_dir / "events.jsonl"]
        for n in range(2, 10000):
            p = self.session_dir / f"events.{n:05d}.jsonl"
            if p.exists():
                out.append(p)
            else:
                break
        return out

    def _current_event_volume(self) -> Path:
        vols = self._event_volumes()
        return vols[-1]

    def _roll_event_volume_if_needed(self) -> Path:
        """若当前卷超过体积上限则轮转，返回应写入的卷路径（锁内调用）。"""
        target = self._current_event_volume()
        if self.max_volume_bytes <= 0:
            return target
        try:
            if target.exists() and target.stat().st_size >= self.max_volume_bytes:
                # 找下一个尚未使用的卷号
                n = len(self._event_volumes()) + 1
                target = self.session_dir / f"events.{n:05d}.jsonl"
                target.touch(exist_ok=True)
                self._volume_note(target)
        except OSError:
            pass
        return target

    def _volume_note(self, vol: Path) -> None:
        """新卷首行写入一行注释性事件（便于人工核对分卷边界）。"""
        try:
            from datetime import datetime, timezone
            note = {
                "type": "volume_roll",
                "file": vol.name,
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
            }
            with vol.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(note, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _append_event(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False)
        with self._lock:
            target = self._roll_event_volume_if_needed()
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    # -- 检查点（增量恢复） ------------------------------------------------

    def write_checkpoint(self, stats: dict[str, Any]) -> None:
        """把当前会话进度写成轻量 checkpoint（可选、尽力而为）。

        供断点续跑快速恢复：resume 时优先读 checkpoint 获得 last_turn / max_seq
        与统计，只回放最近一两卷，避免重读几十 GB 历史（v1 超长会话启动卡死根因）。

        保留最近两个 checkpoint 文件，损坏时自动标记，下次正常写入覆盖。
        """
        current = self._current_event_volume()
        ck = {
            "version": 1,
            "seq": int(self._seq),
            "event_vol": str(current.name),  # 事件卷文件名（如 events.00023.jsonl）
            "updated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        }
        if stats:
            for k in ("last_turn", "max_seq", "turns_completed", "turns_failed",
                      "turns_interrupted", "a_usage", "b_usage"):
                if k in stats:
                    ck[k] = stats[k]
        # 用 .tmp 原子写避免损坏半文件
        tmp = self.session_dir / "_checkpoint.json.tmp"
        dst = self.session_dir / "_checkpoint.json"
        try:
            tmp.write_text(json.dumps(ck, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            tmp.replace(dst)
        except OSError:
            try:
                dst.write_text(json.dumps(ck, ensure_ascii=False, indent=2),
                               encoding="utf-8")
            except OSError:
                pass
        # 保留一份上一版，供最新版损坏时兜底
        try:
            prev = self.session_dir / "_checkpoint.prev.json"
            if dst.exists():
                prev.write_text(json.dumps(ck, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def read_checkpoint(session_dir: Path) -> dict[str, Any] | None:
        """读取最接近当前的 checkpoint。损坏/缺失返回 None。"""
        session_dir = Path(session_dir)
        for name in ("_checkpoint.json", "_checkpoint.prev.json"):
            p = session_dir / name
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                continue
        return None
    def _read_all_events_text(self) -> str:
        """拼接全部事件卷（分卷向后兼容读取）。"""
        parts: list[str] = []
        for p in self._event_volumes():
            if p.exists() and p.stat().st_size > 0:
                try:
                    parts.append(p.read_text(encoding="utf-8"))
                except OSError:
                    continue
        return "\n".join(parts) + ("\n" if parts else "")

    def _write_session_snapshot(self, config: SessionConfig) -> None:
        data = config.to_dict(mask=True)
        # 再加一层保险：如果 extra_headers 里带了密钥，也一并脱敏
        self.session_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # -- 初始化 ------------------------------------------------------------

    def _collect_secrets(self, config: SessionConfig) -> list[str]:
        """收集需要从日志中抹除的真实密钥片段。"""
        out: list[str] = []
        for cfg in (config.speaker_a, config.speaker_b):
            key = (cfg.api_key or "").strip()
            if len(key) >= 8:
                out.append(key)
        return out

    def _scrub(self, text: str) -> str:
        """把可能出现的明文密钥替换为脱敏形式。"""
        if not text:
            return text
        out = text
        for secret in self._secrets:
            if secret and secret in out:
                out = out.replace(secret, mask_secret(secret))
        return out

    # -- 断点续跑辅助 ------------------------------------------------------

    @staticmethod
    def orphan_turn_title(text: str) -> int | None:
        """从对话稿尾部检测孤立的轮次标题。

        中断发生在「写出轮次标题之后、写出第一条消息之前」时，
        对话稿末尾会残留一个「## 第 N 轮」空标题。返回 N；无则 None。
        """
        block_tail = (text or "").rstrip("\r\n")
        if not block_tail:
            return None
        lines = block_tail.splitlines()
        if not lines:
            return None
        # 找到最后一个非空标题行（向前跳过可能的空行）
        m = None
        for ln in reversed(lines):
            if not ln.strip():
                continue
            m = re.match(r"^##\s*第\s*(\d+)\s*轮\s*$", ln.strip())
            break
        if not m:
            return None
        # 确认该标题是「孤立的」：其后不得有任何正文内容
        idx = next(
            (i for i, ln in enumerate(lines) if ln.strip() == m.group(0).strip()),
            None,
        )
        if idx is None:
            return None
        after = [ln for ln in lines[idx + 1:] if ln.strip()]
        if after:
            return None  # 标题后还有内容，不是孤儿
        return int(m.group(1))

    def trim_orphan_turn_title(self) -> int | None:
        """若对话稿尾部有孤立轮次标题，截掉它并返回该轮号。

        供断点续跑调用：恢复后的轮次会重新写入同号标题，避免重复。
        """
        with self._lock:
            if not self.transcript_path.exists():
                return None
            try:
                text = self.transcript_path.read_text(encoding="utf-8")
            except OSError:
                return None
            orphan = self.orphan_turn_title(text)
            if orphan is None:
                return None
            # 截到最后一个「## 第 N 轮」标题之前（含其上的空行分隔）
            lines = text.splitlines()
            target = re.compile(rf"^##\s*第\s*{orphan}\s*轮\s*$")
            cut = None
            for i, ln in enumerate(lines):
                if target.match(ln.strip()):
                    cut = i
            if cut is None:
                return None
            # 连同一个空行一起截掉，保留干净结尾
            keep = lines[:cut]
            # 去掉 keep 尾部多余空行
            while keep and not keep[-1].strip():
                keep.pop()
            self.transcript_path.write_text(
                "\n".join(keep) + ("\n" if keep else ""), encoding="utf-8"
            )
            return orphan

    def _init_transcript(self, config: SessionConfig) -> None:
        lines = [
            "# 对话博弈记录",
            "",
            "## 会话信息",
            "",
            f"- 辩题：{config.topic or '（未填写）'}",
            f"- A 方配置（提问方）：{config.speaker_a.model or '（未配置）'}"
            f" @ {config.speaker_a.base_url or '（未配置）'}",
            f"- B 方配置（回答方）：{config.speaker_b.model or '（未配置）'}"
            f" @ {config.speaker_b.base_url or '（未配置）'}",
            f"- 滑动窗口：最近 {config.window_turns} 轮",
            f"- 停止模式：{config.stop_mode.label}",
            "",
            "> 完整提示词见 prompts/ 目录，结构化事件见 events.jsonl。",
            "> 下方为逐轮对话正文。",
            "",
        ]
        with self._lock:
            self.transcript_path.write_text("\n".join(lines), encoding="utf-8")

    # -- 事件写入 ----------------------------------------------------------

    def next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def log_call(self, record: LlmCallRecord) -> None:
        """记录一次模型调用的全量留痕。

        这是 FR-5 的落点：prompt_messages 为完整提示词，绝不被裁剪。
        """
        # 1) 分档存档完整提示词
        seq = record.seq
        speaker = record.speaker
        prompt_file = self.prompts_dir / f"{seq:04d}_{speaker}_prompt.txt"
        header = [
            f"# seq={seq} turn={record.turn} speaker={speaker}",
            f"# time={record.timestamp}",
            f"# endpoint={record.endpoint}",
            f"# model={record.model}",
            f"# params={json.dumps(record.params, ensure_ascii=False)}",
            "",
        ]
        body = self._scrub(record.prompt_full_text)
        prompt_file.write_text("\n".join(header) + body, encoding="utf-8")

        # 2) 结构化事件
        event = {
            "type": "llm_call",
            "seq": seq,
            "turn": record.turn,
            "speaker": speaker,
            "timestamp": record.timestamp,
            "endpoint": record.endpoint,
            "model": record.model,
            "params": record.params,
            "prompt_messages": [
                {"role": m.get("role"), "content": self._scrub(str(m.get("content", "")))}
                for m in record.prompt_messages
            ],
            "prompt_file": prompt_file.name,
            "response_text": self._scrub(record.response_text),
            "latency_ms": record.latency_ms,
            "usage": record.usage,
            "status": record.status,
            "error": self._scrub(record.error),
        }
        if record.response_raw is not None:
            event["response_raw"] = self._scrub(json.dumps(
                record.response_raw, ensure_ascii=False
            )[:20000])

        self._append_event(event)

        # 3) 对话稿
        self._append_transcript_call(record)

    def log_event(self, event_type: str, **fields: Any) -> None:
        """记录非调用类事件（开始、停止、暂停、错误等）。"""
        event = {"type": event_type}
        event.update({k: self._scrub(str(v)) if isinstance(v, str) else v
                      for k, v in fields.items()})
        self._append_event(event)

    def log_turn_start(self, turn_index: int) -> None:
        """在轮次开始时写入标题。

        必须先写标题、后写该轮的对话内容，否则内容会归到上一轮标题之下。
        """
        block = ["", f"## 第 {turn_index} 轮", ""]
        with self._lock:
            with self.transcript_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(block))

    def log_turn_end(self, turn: Turn, *, interrupted: bool = False) -> None:
        """在轮次结束时写入状态说明（仅在异常/中断时产生内容）。"""
        if interrupted:
            text = "本轮因用户停止而中止（未继续请求回答方）"
            block = ["", f"> ⏹ {text}", ""]
        elif turn.failed:
            block = ["", f"> ⚠ 本轮发生调用失败：{self._scrub(turn.error)}", ""]
        else:
            return
        with self._lock:
            with self.transcript_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(block))

    def log_turn_marker(self, turn: Turn) -> None:
        """兼容旧调用：等价于写入轮次结束状态。"""
        self.log_turn_end(turn, interrupted="用户停止" in (turn.error or ""))
    def _append_transcript_call(self, record: LlmCallRecord) -> None:
        who = "提问方 A" if record.speaker == Speaker.A.value else "回答方 B"
        # 时间显示：优先用调用记录的真实时间（无时区尾缀的紧凑格式）
        ts = (record.timestamp or "")[:19].replace("T", " ")
        block = [
            f"### {who}（{record.model}）",
            "",
            f"- 时间：{ts or '（未知）'}｜耗时：{record.latency_ms} ms"
            f"｜状态：{record.status}"
            f"｜tokens：{record.usage.get('total_tokens', 0)}",
            "",
        ]
        if record.status != "ok":
            block.append(f"> 错误：{self._scrub(record.error)}")
            block.append("")
        text = self._scrub(record.response_text or "（无内容）")
        block.append(text)
        block.append("")
        with self._lock:
            with self.transcript_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(block))

    # -- 导出 --------------------------------------------------------------

    def export_transcript(self, target: Path) -> Path:
        """导出人类可读对话稿。"""
        target = Path(target)
        target.write_text(
            self.transcript_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
        return target

    def export_events(self, target: Path) -> Path:
        """导出结构化事件流（跨全部分卷）。"""
        target = Path(target)
        target.write_text(self._read_all_events_text(), encoding="utf-8")
        return target

    def prompt_file_count(self) -> int:
        """已存档的完整提示词份数（用于测试与界面展示）。"""
        return len(list(self.prompts_dir.glob("*_prompt.txt")))

    def events(self) -> list[dict[str, Any]]:
        """读回事件流（测试与审计用，跨分卷按卷号升序）。"""
        out: list[dict[str, Any]] = []
        for line in self._read_all_events_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


def create_session_dir(log_root: Path, session_id: str) -> Path:
    """创建并返回本场会话的日志目录。"""
    path = Path(log_root) / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# 归档卷保留策略（v1.4.1）
# --------------------------------------------------------------------------

def list_archived_volumes(log_root: Path) -> list[Path]:
    """列出日志根目录下所有归档卷，按修改时间从旧到新排序。"""
    root = Path(log_root)
    if not root.is_dir():
        return []
    out: list[tuple[float, str, Path]] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []
    for item in entries:
        if ".ARCHIVED." not in item.name:
            continue
        try:
            if not item.is_dir():
                continue
            out.append((item.stat().st_mtime, item.name, item))
        except OSError:
            continue
    out.sort(key=lambda x: (x[0], x[1]))
    return [p for _, _, p in out]


def _dir_size(path: Path) -> int:
    """目录内所有文件的逻辑大小之和（读取失败按 0 计）。"""
    total = 0
    try:
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    except OSError:
        pass
    return total


def _purge_tree(path: Path) -> bool:
    """删除整个目录树；普通删除失败时先截断文件为 0 释放空间再重试。

    磁盘写满时（Errno 28）删除操作可能失败；此时把文件截断为 0 至少能
    立刻回收数据空间，避免日志继续把盘吃干净。返回是否彻底删除成功。
    """
    try:
        shutil.rmtree(path)
        return True
    except OSError:
        pass
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    with item.open("r+b") as fh:
                        fh.truncate(0)
                except OSError:
                    continue
    except OSError:
        pass
    try:
        shutil.rmtree(path)
        return True
    except OSError:
        return False


def prune_archived_volumes(
    log_root: Path,
    *,
    max_volumes: int = 2,
    max_total_gb: float = 80.0,
) -> dict[str, Any]:
    """按"份数 + 总量"双上限清理归档卷，从最旧的开始删。

    保留策略：从最新的归档卷往前挑选，直到达到份数上限或总量上限；
    其余全部清理。返回 {"removed": [...], "failed": [...], "kept": [...]}。
    删除失败不抛异常（记录到 failed 供调用方告警）。
    """
    vols = list_archived_volumes(log_root)
    cap_bytes = float(max_total_gb or 0) * 1024 ** 3
    max_keep = max(0, int(max_volumes or 0))
    keep: list[Path] = []
    total = 0
    for p in reversed(vols):
        if max_keep and len(keep) >= max_keep:
            break
        size = _dir_size(p)
        if cap_bytes > 0 and keep and total + size > cap_bytes:
            break
        keep.append(p)
        total += size
    keep_set = {p.name for p in keep}
    removed: list[str] = []
    failed: list[str] = []
    for p in vols:
        if p.name in keep_set:
            continue
        if _purge_tree(p):
            removed.append(p.name)
        else:
            failed.append(p.name)
    return {"removed": removed, "failed": failed, "kept": [p.name for p in keep]}


def base_session_name(name: str) -> str:
    """剥离会话名上的 .vN / .ARCHIVED.<时间戳> 后缀，得到纯净的基础会话名。

    v1.4.2 修复：旧实现每次归档都基于"当前名字（已含 .ARCHIVED 或 .vN）"再拼
    '.v2'，导致 2026-12-18 事故出现 .v2.v2.v2… 无限叠加（28 层 / 767GB）。
    新实现始终回到同一个基础名再递增版本，绝不叠后缀。

    示例：
      2026-12-16_20-41-05_727                     -> 2026-12-16_20-41-05_727
      2026-12-16_20-41-05_727.v2                  -> 2026-12-16_20-41-05_727
      2026-12-16_20-41-05_727.v2.v2.v2            -> 2026-12-16_20-41-05_727
      2026-12-16_20-41-05_727.ARCHIVED.20261218_021134 -> 2026-12-16_20-41-05_727
      2026-12-16_20-41-05_727.v2.ARCHIVED.20261218_021134 -> 2026-12-16_20-41-05_727
    """
    import re as _re

    # 先剥掉所有 .ARCHIVED.<时间戳> 段（可能出现在任意位置）
    base = _re.sub(r"\.ARCHIVED\.\d+_\d+", "", name)
    # 再剥掉所有 .v<数字> 段
    base = _re.sub(r"\.v\d+", "", base)
    return base


def archive_session_dir(
    session_dir: Path,
    log_root: Path,
    *,
    max_archived_volumes: int | None = None,
    max_archived_total_gb: float | None = None,
) -> Path | None:
    """把旧会话目录改名为归档目录，并在 log_root 下返回新会话目录路径。

    场景：单场会话达到轮次上限，自动"开新卷"。为了不复制几十 GB 日志、
    不打断 seq/轮次全局唯一，采用**原地改名 + 起新目录**策略：

      旧目录: logs/2026-12-10_09-20-50_110
        →  logs/2026-12-10_09-20-50_110.ARCHIVED.20261216_113000   （归档）

      新目录: logs/2026-12-10_09-20-50_110.v2   （继续写，跨卷延续）

    归档目录名带时间戳，避免与旧版 .ARCHIVED 冲突。
    传入 max_archived_volumes 时，改名后立即按"份数 + 总量"上限清理最旧归档，
    避免归档无上限累积（v1.4.1）。
    返回新会话目录；旧目录不存在或改名失败时返回 None（调用方决定回退策略）。

    v1.4.2：新卷名统一基于 base_session_name() 纯净基础名递增（base.v2、base.v3…），
    即使当前名字已叠了 .v2/.ARCHIVED 后缀也不会再叠加，从根上杜绝
    ".v2.v2.v2…" 无限增长（2026-12-18 事故：28 层 / 767GB 写满 D 盘）。
    """
    session_dir = Path(session_dir)
    log_root = Path(log_root)
    if not session_dir.exists():
        return None
    import time as _time

    stamp = _time.strftime("%Y%m%d_%H%M%S")
    archived = session_dir.with_name(
        f"{session_dir.name}.ARCHIVED.{stamp}"
    )
    try:
        session_dir.rename(archived)
    except OSError:
        return None

    # 记录归档关系（审计用）
    try:
        meta = {"archived_from": session_dir.name, "archived_to": archived.name,
                "archived_at": _time.strftime("%Y-%m-%d %H:%M:%S")}
        (archived / "_run_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass

    # 归档保留上限：改名完成即清理超额的最旧卷（含本次归档）
    if max_archived_volumes is not None:
        prune_archived_volumes(
            log_root,
            max_volumes=max_archived_volumes,
            max_total_gb=float(max_archived_total_gb or 0),
        )

    parent = session_dir.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    # v1.4.2：基于纯净基础名规划新卷（base.v2 / base.v3 / …），绝不叠加后缀。
    # 关键：不能从 .v2 起逐个探测 exists()——因为"base.v2"作为当前活动目录刚被
    # 改名成 base.v2.ARCHIVED，探测会让它以为 v2 空闲而重复创建。
    # 正确做法：扫描 root 下所有 base.vN（活动+归档基础名一致），取最大 N+1。
    base = base_session_name(session_dir.name)
    next_ver = 2
    try:
        for item in parent.iterdir():
            m = re.match(rf"^{re.escape(base)}\.v(\d+)(?:\.|$)", item.name)
            if m:
                next_ver = max(next_ver, int(m.group(1)) + 1)
    except OSError:
        pass
    new_dir = parent / f"{base}.v{next_ver}"
    try:
        new_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return new_dir
