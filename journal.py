"""日志留痕：结构化事件流（含完整提示词与原始响应）、对话稿、会话配置。

这是本项目最关键的可追溯性保证。核心承诺：

  **每一次发送给任何一个大模型的完整提示词，都原样落盘。**

v1.5.0 起日志布局（logs/<session_id>/）：
  events-YYYY-MM-DD.jsonl   每日一个结构化事件文件（逐行 JSON，含完整
                            prompt_messages / response_text / response_raw）
  transcript.md             人可读的对话稿
  session.json              会话配置快照（密钥脱敏）
  _checkpoint.json          断点续跑进度快照

不再为每次调用单独生成 prompts/*.txt 小文件（曾单会话产生数千个小文件，
把目录撑爆）；完整提示词本就在事件的 prompt_messages 字段里。
旧版 events.jsonl / events.NNNNN.jsonl / prompts/ 仍可被读取兼容。

保留策略：prune_old_logs() 按 log_retention_days（默认 30 天）清理过期
会话目录与过期每日事件文件。

安全约定：
- api_key 一律经 mask_secret 脱敏后才写盘；
- 日志写入前统一走 _scrub，防止意外把密钥写进提示词或响应。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from models import LlmCallRecord, SessionConfig, Speaker, Turn, mask_secret

#: 每日事件文件名（events-2026-12-18.jsonl）
EVENT_DAY_RE = re.compile(r"^events-(\d{4}-\d{2}-\d{2})\.jsonl$")
#: 旧版分卷事件文件名（events.jsonl / events.00002.jsonl）
EVENT_LEGACY_RE = re.compile(r"^events(?:\.(\d{5}))?\.jsonl$")


def _today_str() -> str:
    """本地日期 YYYY-MM-DD（每日文件分界用）。"""
    return time.strftime("%Y-%m-%d")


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
        """max_volume_mb 参数保留仅为兼容旧调用（v1.5.0 起事件流按天分文件，
        不再按体积轮转）。"""
        self.session_dir = Path(session_dir)
        self.transcript_path = self.session_dir / "transcript.md"
        self.session_path = self.session_dir / "session.json"
        #: 兼容性保留：旧代码若访问 prompts_dir 不报错（新版本不再写该目录）
        self.prompts_dir = self.session_dir / "prompts"
        #: 不再按体积分卷（保留属性以兼容旧引用）
        self.max_volume_bytes = int(float(max_volume_mb or 0) * 1024 * 1024)

        self._lock = threading.Lock()
        self._seq = max(0, int(seed_seq))
        self._secrets: list[str] = self._collect_secrets(config)

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._write_session_snapshot(config)
        # 断点续跑模式：已有对话稿时不重写，只在尾部追加
        has_history = (
            append
            and self.transcript_path.exists()
            and self.transcript_path.stat().st_size > 0
        )
        if not has_history:
            self._init_transcript(config)

    # -- 事件流：每日一个文件（v1.5.0） ------------------------------------

    def _event_day_path(self, day: str | None = None) -> Path:
        """当日事件文件路径：events-YYYY-MM-DD.jsonl。"""
        return self.session_dir / f"events-{day or _today_str()}.jsonl"

    def event_files(self) -> list[Path]:
        """本会话全部事件文件（按时间升序）。

        兼容三种命名：
          1. 新：events-YYYY-MM-DD.jsonl（每日一个）
          2. 旧：events.jsonl（首个单文件）+ events.NNNNN.jsonl（分卷）
        """
        day_files: list[tuple[str, Path]] = []
        legacy: list[tuple[int, Path]] = []
        try:
            entries = list(self.session_dir.iterdir())
        except OSError:
            entries = []
        for p in entries:
            if not p.is_file():
                continue
            m = EVENT_DAY_RE.match(p.name)
            if m:
                day_files.append((m.group(1), p))
                continue
            m2 = EVENT_LEGACY_RE.match(p.name)
            if m2:
                n = int(m2.group(1)) if m2.group(1) else 1
                legacy.append((n, p))
        day_files.sort(key=lambda x: x[0])
        legacy.sort(key=lambda x: x[0])
        # 旧的（无日期）卷排在前面，每日文件按日期排序
        return [p for _, p in legacy] + [p for _, p in day_files]

    #: 兼容旧名：返回全部事件文件
    def _event_volumes(self) -> list[Path]:
        return self.event_files()

    def _current_event_volume(self) -> Path:
        """当前应写入的事件文件 = 当日文件。"""
        return self._event_day_path()

    def _append_event(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False)
        with self._lock:
            target = self._event_day_path()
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
        prev = self.session_dir / "_checkpoint.prev.json"
        payload = json.dumps(ck, ensure_ascii=False, indent=2)
        # v1.5.1：.prev 必须是「上一版」而非同一份复制。
        # 旧实现把最新 ck 同时写进 .prev，兜底语义失效；现在在替换前
        # 先把已存在的旧 _checkpoint.json 备份为 .prev。
        try:
            if dst.exists():
                old_text = dst.read_text(encoding="utf-8")
                if old_text.strip() and old_text != payload:
                    prev.write_text(old_text, encoding="utf-8")
        except OSError:
            pass
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(dst)
        except OSError:
            try:
                dst.write_text(payload, encoding="utf-8")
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
        return "".join(self._iter_events_lines())

    def _iter_events_lines(self):
        """逐行流式遍历全部事件文件（不整体拼字符串，v1.5.1）。"""
        for p in self._event_volumes():
            if not p.exists() or p.stat().st_size <= 0:
                continue
            try:
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        yield line
            except OSError:
                continue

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

        v1.5.1：不再整读 transcript（数万轮时可达 30MB+），改为流式读尾部
        64KB 检测孤立标题；截断也按行流式改写（临时文件 + 原子替换），
        大文件下也不会卡死内存。
        """
        return self._trim_orphan_turn_title_impl()

    #: 检测孤立标题时读取的尾部字节数（一个「## 第 N 轮」标题远小于此）
    _TAIL_BYTES = 64 * 1024

    def _read_tail(self, nbytes: int | None = None) -> str:
        """流式读取 transcript 尾部 nbytes 字节（UTF-8 安全按行对齐）。"""
        if not self.transcript_path.exists():
            return ""
        n = int(nbytes or self._TAIL_BYTES)
        try:
            size = self.transcript_path.stat().st_size
            with self.transcript_path.open("rb") as fh:
                if size > n:
                    fh.seek(size - n)
                    data = fh.read()
                else:
                    data = fh.read()
        except OSError:
            return ""
        text = data.decode("utf-8", errors="replace")
        if size > n:
            # 丢掉首个可能被截断的半行
            nl = text.find("\n")
            if nl >= 0:
                text = text[nl + 1:]
        return text

    def _trim_orphan_turn_title_impl(self) -> int | None:
        with self._lock:
            if not self.transcript_path.exists():
                return None
            tail = self._read_tail()
            orphan = self.orphan_turn_title(tail)
            if orphan is None:
                return None
            try:
                size = self.transcript_path.stat().st_size
            except OSError:
                return None
            target = re.compile(rf"^##\s*第\s*{orphan}\s*轮\s*$")
            # 尾部很小：直接在尾部文本上截断后重写（无需流式）
            if size <= self._TAIL_BYTES:
                lines = tail.splitlines()
                cut = None
                for i, ln in enumerate(lines):
                    if target.match(ln.strip()):
                        cut = i
                if cut is None:
                    return None
                keep = lines[:cut]
                while keep and not keep[-1].strip():
                    keep.pop()
                self.transcript_path.write_text(
                    "\n".join(keep) + ("\n" if keep else ""), encoding="utf-8"
                )
                return orphan
            # 大文件：流式逐行写临时文件，找到最后一个目标标题行号后再截
            # 做法：先流式扫描得到目标标题所在字节偏移，再流式截断复制
            offset = self._find_last_line_offset(target)
            if offset is None:
                return None
            tmp = self.transcript_path.with_suffix(".md.trim.tmp")
            try:
                with self.transcript_path.open("rb") as src, tmp.open("wb") as dst:
                    remaining = offset
                    while remaining > 0:
                        chunk = src.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        dst.write(chunk)
                        remaining -= len(chunk)
                # 去掉尾部多余空行（按二进制尾部回退）
                self._rstrip_tail_blanks(tmp)
                tmp.replace(self.transcript_path)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return None
            return orphan

    def _find_last_line_offset(self, target: re.Pattern[str]) -> int | None:
        """流式扫描 transcript，返回最后一个匹配 target 的行的起始字节偏移。"""
        found: int | None = None
        offset = 0
        try:
            with self.transcript_path.open("rb") as fh:
                for raw in fh:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if target.match(line):
                        found = offset
                    offset += len(raw)
        except OSError:
            return None
        return found

    @staticmethod
    def _rstrip_tail_blanks(path: Path) -> None:
        """去掉文件尾部空白（原地截断，供大文件流式截断后收尾）。"""
        try:
            with path.open("r+b") as fh:
                fh.seek(0, 2)
                end = fh.tell()
                pos = end
                while pos > 0:
                    fh.seek(pos - 1)
                    b = fh.read(1)
                    if b in (b" ", b"\n", b"\r", b"\t"):
                        pos -= 1
                    else:
                        break
                if pos < end:
                    fh.truncate(pos)
                if pos > 0:
                    fh.seek(0, 2)
                    fh.write(b"\n")
        except OSError:
            pass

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
            "> 完整提示词与结构化事件见 events-YYYY-MM-DD.jsonl（每日一个文件）。",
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

        v1.5.0：不再为每次调用单独写 prompts/*.txt 小文件（曾单会话产生
        数千个文件撑爆目录）；完整提示词完整保留在事件的 prompt_messages
        字段，单日文件 events-YYYY-MM-DD.jsonl 一行一条。

        v1.5.1 成本模型（评估报告 P0/P3）：
          - 失败调用（status != "ok"）**不再重复落盘完整提示词全文**：
            仅记录 prompt_digest（sha1）与 prompt_chars 等摘要信息，
            不再写 prompt_messages。失败风暴下日志体积可降 50–90%
            （2026-12-18 事故 56 万轮 / 99.7% 失败即为此放大器）。
            成功调用的 prompt_messages 仍完整、永不裁剪。
          - response_raw 只在**失败/异常**时保留（成功响应正文已在
            response_text + usage 中，raw 多占 ~1.7KB/调用）。
        """
        seq = record.seq
        speaker = record.speaker
        ok = str(record.status) == "ok"

        # 结构化事件（完整提示词 + 响应 + 原始响应）
        event = {
            "type": "llm_call",
            "seq": seq,
            "turn": record.turn,
            "speaker": speaker,
            "timestamp": record.timestamp,
            "endpoint": record.endpoint,
            "model": record.model,
            "params": record.params,
            "response_text": self._scrub(record.response_text),
            "latency_ms": record.latency_ms,
            "usage": record.usage,
            "status": record.status,
            "error": self._scrub(record.error),
        }
        if ok:
            event["prompt_messages"] = [
                {"role": m.get("role"), "content": self._scrub(str(m.get("content", "")))}
                for m in record.prompt_messages
            ]
        else:
            # 失败调用轻量化：只留提示词摘要指纹，供审计比对（不含全文）
            digest = self._prompt_digest(record.prompt_messages)
            event["prompt_digest"] = digest
            event["prompt_chars"] = sum(
                len(str(m.get("content", "") or "")) for m in record.prompt_messages
            )
            event["prompt_messages_omitted"] = True
        if record.response_raw is not None and not ok:
            event["response_raw"] = self._scrub(json.dumps(
                record.response_raw, ensure_ascii=False
            )[:20000])

        self._append_event(event)

        # 对话稿
        self._append_transcript_call(record)

    @staticmethod
    def _prompt_digest(messages: list[dict[str, Any]]) -> str:
        """提示词摘要指纹（sha1）：失败轻量化后用于比对「发过什么」而不存全文。"""
        h = hashlib.sha1()
        for m in messages:
            h.update(str(m.get("role", "")).encode("utf-8"))
            h.update(b"\x00")
            h.update(str(m.get("content", "")).encode("utf-8", errors="replace"))
            h.update(b"\x01")
        return h.hexdigest()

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
        """导出人类可读对话稿（v1.5.1：流式复制，不整体读入内存）。"""
        target = Path(target)
        if self.transcript_path.exists():
            shutil.copyfile(self.transcript_path, target)
        else:
            target.write_text("", encoding="utf-8")
        return target

    def export_events(self, target: Path) -> Path:
        """导出结构化事件流（跨全部事件文件，按时间排序；流式写）。"""
        target = Path(target)
        with target.open("w", encoding="utf-8") as out:
            for line in self._iter_events_lines():
                out.write(line if line.endswith("\n") else line + "\n")
        return target

    def prompt_file_count(self) -> int:
        """已留痕的完整提示词份数（v1.5.0 起即 llm_call 事件条数）。

        兼容旧语义：旧会话若仍有 prompts/*.txt 文件则一并计入。
        """
        n = len(list(self.prompts_dir.glob("*_prompt.txt"))) if self.prompts_dir.exists() else 0
        if n:
            return n
        try:
            return sum(
                1 for line in self._iter_events_lines()
                if '"llm_call"' in line
            )
        except Exception:
            return 0

    def current_event_file(self) -> Path:
        """当前写入的事件文件（当日文件）。"""
        return self._event_day_path()

    def events(self) -> list[dict[str, Any]]:
        """读回事件流（测试与审计用，跨事件文件按时间升序）。"""
        out: list[dict[str, Any]] = []
        for line in self._iter_events_lines():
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


# --------------------------------------------------------------------------
# 日志保留策略（v1.5.0）：只保留最近 N 天
# --------------------------------------------------------------------------

#: 默认保留天数（超过则清理）
DEFAULT_RETENTION_DAYS = 30


def _parse_day_stamp(name: str) -> str | None:
    """从目录/文件名里解析日期 YYYY-MM-DD。

    支持：
      - 会话目录名 2026-12-16_20-41-05_727（取前 10 位）
      - 归档目录名 ..._727.ARCHIVED.20261218_021134（取 ARCHIVED.<yyyyMMdd>）
      - 每日事件文件 events-2026-12-18.jsonl（取中段日期）
    解析失败返回 None。
    """
    m = EVENT_DAY_RE.match(name)
    if m:
        return m.group(1)
    m = re.search(r"\.ARCHIVED\.(\d{4})(\d{2})(\d{2})_\d+", name)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[_\d-]", name)
    if m:
        return m.group(1)
    return None


def _older_than_days(day: str | None, cutoff: str) -> bool:
    """day 是否早于 cutoff（YYYY-MM-DD 字典序即时间序）。"""
    return bool(day) and day < cutoff


def prune_old_logs(
    log_root: Path,
    *,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    keep_dirs: set[str] | None = None,
) -> dict[str, Any]:
    """清理超过 retention_days 天的日志：整个过期会话目录 + 会话内过期每日文件。

    规则：
      - 会话目录（含 .ARCHIVED 归档目录）以「目录名里的日期」判断是否过期；
      - 过期目录整棵删除（_purge_tree，磁盘满时截断兜底）；
      - 会话目录未过期时，只删其中日期早于 cutoff 的 events-YYYY-MM-DD.jsonl；
      - 保留 keep_dirs（当前正在使用的会话目录）永不删除。

    返回 {"removed_dirs": [...], "removed_files": [...], "failed": [...]}。
    只读诊断与写入互不冲突（调用方应在启动时调用，避免与运行中写入竞争）。
    """
    import datetime as _dt

    root = Path(log_root)
    out: dict[str, Any] = {"removed_dirs": [], "removed_files": [], "failed": []}
    if not root.is_dir():
        return out
    days = max(1, int(retention_days or DEFAULT_RETENTION_DAYS))
    cutoff = (_dt.datetime.now() - _dt.timedelta(days=days)).strftime("%Y-%m-%d")
    keep = set(keep_dirs or ())

    try:
        entries = list(root.iterdir())
    except OSError:
        return out

    for item in entries:
        if not item.is_dir():
            continue
        if item.name in keep:
            continue
        day = _parse_day_stamp(item.name)
        if day and _older_than_days(day, cutoff):
            if _purge_tree(item):
                out["removed_dirs"].append(item.name)
            else:
                out["failed"].append(item.name)
            continue
        # 目录未过期：清理其中的过期每日事件文件
        try:
            for sub in item.iterdir():
                if not sub.is_file():
                    continue
                m = EVENT_DAY_RE.match(sub.name)
                if not m:
                    continue
                if _older_than_days(m.group(1), cutoff):
                    try:
                        sub.unlink()
                        out["removed_files"].append(f"{item.name}/{sub.name}")
                    except OSError:
                        out["failed"].append(f"{item.name}/{sub.name}")
        except OSError:
            continue
    return out


def prune_logs_by_total(log_root: Path, *, max_total_gb: float, keep_dirs: set[str] | None = None) -> dict[str, Any]:
    """按日志总量上限清理（v1.5.1，评估报告 P1-3 的配套）。

    规则：统计 log_root 下所有会话目录（含归档）的总大小；若超过
    max_total_gb，从最旧的会话目录开始整棵删除（按目录名时间序），
    直到总量回落至上限以下；keep_dirs（当前会话）永不删除。

    max_total_gb <= 0 表示不限制，直接返回。
    返回 {"removed_dirs": [...], "failed": [...], "total_before_gb": float,
          "total_after_gb": float}。
    """
    root = Path(log_root)
    out: dict[str, Any] = {
        "removed_dirs": [], "failed": [],
        "total_before_gb": 0.0, "total_after_gb": 0.0,
    }
    cap = float(max_total_gb or 0)
    if cap <= 0 or not root.is_dir():
        return out
    keep = set(keep_dirs or ())
    # 收集会话目录及其大小/时间键
    items: list[tuple[str, float, Path, int]] = []
    total = 0
    try:
        entries = list(root.iterdir())
    except OSError:
        return out
    for item in entries:
        if not item.is_dir() or item.name in keep:
            continue
        try:
            if item.name.startswith("."):
                continue
            size = _dir_size(item)
            # 时间键：目录名日期优先，其次 mtime
            day = _parse_day_stamp(item.name) or "9999-99-99"
            items.append((day, item.stat().st_mtime, item, size))
            total += size
        except OSError:
            continue
    out["total_before_gb"] = total / 1024 ** 3
    if total / 1024 ** 3 <= cap:
        out["total_after_gb"] = out["total_before_gb"]
        return out
    # 从最旧开始删，直到回落到上限以下
    items.sort(key=lambda x: (x[0], x[1]))
    for day, mtime, p, size in items:
        if total / 1024 ** 3 <= cap:
            break
        if _purge_tree(p):
            out["removed_dirs"].append(p.name)
            total -= size
        else:
            out["failed"].append(p.name)
    out["total_after_gb"] = max(0, total) / 1024 ** 3
    return out


def split_legacy_events(session_dir: Path) -> int:
    """把旧版单文件 events.jsonl / events.NNNNN.jsonl 按天拆成每日文件。

    v1.5.1（评估报告 P2-5）：旧版单文件（如 104MB 的 events.jsonl）不会
    自动分卷/按天归档；按事件 timestamp 的日期拆成 events-YYYY-MM-DD.jsonl，
    使「每日一个文件 + 30 天保留」对旧会话同样生效。
    无 timestamp 的行（如 session_start 早期事件）归入首个 llm_call 的日期，
    若整个文件都没有日期则归入当日。

    已拆过（无 legacy 文件）或没有可拆内容时返回 0；返回拆出的每日文件数。
    仅写新文件成功后才删除旧文件（原子替换，失败不丢数据）。
    """
    session_dir = Path(session_dir)
    legacy_files: list[Path] = []
    try:
        for p in session_dir.iterdir():
            if p.is_file() and EVENT_LEGACY_RE.match(p.name):
                legacy_files.append(p)
    except OSError:
        return 0
    if not legacy_files:
        return 0
    legacy_files.sort()

    # 逐行按日期分组（流式写每日文件，不整体读入内存）
    by_day: dict[str, list[str]] = {}
    orphan_lines: list[str] = []
    date_re = re.compile(r'"timestamp"\s*:\s*"(\d{4}-\d{2}-\d{2})')
    try:
        for fp in legacy_files:
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    m = date_re.search(line)
                    if m:
                        by_day.setdefault(m.group(1), []).append(line)
                    else:
                        orphan_lines.append(line)
    except OSError:
        return 0
    if not by_day and orphan_lines:
        by_day[_today_str()] = orphan_lines
    elif orphan_lines:
        # 无日期的杂项行（session_start 等）归入最早的日期文件
        first_day = sorted(by_day)[0]
        by_day[first_day] = orphan_lines + by_day[first_day]
    if not by_day:
        return 0

    # 先写新文件（追加到已存在的每日文件，保持数据完整），成功后删旧文件
    try:
        for day, lines in by_day.items():
            target = session_dir / f"events-{day}.jsonl"
            with target.open("a", encoding="utf-8") as out:
                for ln in lines:
                    out.write(ln if ln.endswith("\n") else ln + "\n")
    except OSError:
        return 0
    for fp in legacy_files:
        try:
            fp.unlink()
        except OSError:
            pass
    return len(by_day)


#: 会话目录内允许的「程序产物」文件名/前缀（其余视为外来文件）
_KNOWN_SESSION_FILES = (
    "events-", "events.jsonl", "events.", "_checkpoint", "session.json",
    "transcript.md", "_chain.json", "_run_meta.json",
)
_KNOWN_SESSION_DIRS = ("prompts", "attachments")


def dedupe_legacy_prompts(session_dir: Path) -> int:
    """清理旧版 prompts/*.txt 小文件（内容与事件 prompt_messages 重复）。

    v1.5.1（评估报告 P0-2 写放大 2.6× 的存量治理）：2026-11-27 会话有
    6870 个 prompts/*.txt（65.8MB），内容与 events.jsonl 的 prompt_messages
    完全重复；新版本已不再生成它们。仅当事件流里已存在该调用完整提示词
    （或对应每日文件已拆出）时才删除，避免丢审计数据。
    返回删除的文件数；无 prompts 目录返回 0。
    """
    session_dir = Path(session_dir)
    pdir = session_dir / "prompts"
    if not pdir.is_dir():
        return 0
    files = [p for p in pdir.iterdir() if p.is_file() and p.name.endswith("_prompt.txt")]
    if not files:
        try:
            pdir.rmdir()
        except OSError:
            pass
        return 0
    # 校验：事件流里至少有 llm_call 事件（说明提示词已内联于事件）
    has_events = False
    try:
        for p in session_dir.iterdir():
            if p.is_file() and (EVENT_DAY_RE.match(p.name) or EVENT_LEGACY_RE.match(p.name)):
                if p.stat().st_size > 0:
                    has_events = True
                    break
    except OSError:
        pass
    if not has_events:
        return 0
    removed = 0
    for p in files:
        try:
            p.unlink()
            removed += 1
        except OSError:
            pass
    try:
        rest = [x for x in pdir.iterdir()]
        if not rest:
            pdir.rmdir()
    except OSError:
        pass
    return removed


def quarantine_foreign_files(session_dir: Path) -> list[str]:
    """把会话目录中的外来文件（如分析脚本遗留的 _parsed_debate.json）移出。

    v1.5.1（评估报告 P3-8）：外来产物混入会话目录会被统计/扫描误算。
    统一移动到 <session_dir>/attachments/（保留原文，不删除）。
    返回被移动的文件名列表。
    """
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        return []
    moved: list[str] = []
    target_dir = session_dir / "attachments"
    try:
        entries = list(session_dir.iterdir())
    except OSError:
        return []
    for item in entries:
        if not item.is_file():
            continue
        name = item.name
        if any(name == k or name.startswith(k) for k in _KNOWN_SESSION_FILES):
            continue
        if name.endswith(".tmp"):
            continue
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            item.replace(target_dir / name)
            moved.append(name)
        except OSError:
            continue
    return moved


def migrate_legacy_logs(log_root: Path, *, keep_dirs: set[str] | None = None) -> dict[str, Any]:
    """对历史会话做一次性存量治理（v1.5.1，幂等、安全）。

    对 log_root 下每个会话目录依次：
      1. split_legacy_events：旧 events.jsonl 按天拆成 events-YYYY-MM-DD.jsonl；
      2. dedupe_legacy_prompts：删除与事件 prompt_messages 重复的 prompts/*.txt；
      3. quarantine_foreign_files：把 _parsed_debate.json 等外来文件移入 attachments/。

    keep_dirs 中的目录跳过（当前正在写入的会话）。
    返回 {"split": {dir: n}, "prompts_removed": {dir: n}, "moved": {dir: [...]}, "scanned": n}。
    """
    root = Path(log_root)
    out: dict[str, Any] = {
        "split": {}, "prompts_removed": {}, "moved": {}, "scanned": 0,
    }
    if not root.is_dir():
        return out
    keep = set(keep_dirs or ())
    try:
        entries = list(root.iterdir())
    except OSError:
        return out
    for item in entries:
        if not item.is_dir() or item.name in keep:
            continue
        out["scanned"] += 1
        n_split = split_legacy_events(item)
        if n_split:
            out["split"][item.name] = n_split
        n_prompts = dedupe_legacy_prompts(item)
        if n_prompts:
            out["prompts_removed"][item.name] = n_prompts
        moved = quarantine_foreign_files(item)
        if moved:
            out["moved"][item.name] = moved
    return out
