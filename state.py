"""状态保持：退出时保存运行状态，重启后自动恢复到之前状态。

原理：
- 每次会话开始/轮次推进/暂停/停止时，把「当前会话目录 + 运行状态」写入 state.json；
- 关闭窗口时保存：最后会话目录、双方配置摘要、窗口几何；
- 下次启动：若存在未结束的会话（status=运行中/已暂停），GUI 自动断点续跑，
  并恢复窗口位置与大小。

state.json 位于项目根目录（含密钥脱敏，不含真实密钥）。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from models import RunState, SessionConfig

#: 状态文件（项目根目录）
STATE_FILE = Path(__file__).resolve().parent / "state.json"

#: 可重入锁：keep_running_session 等持锁期间会调用 load_state()（内部也加锁），
#: 若用普通 Lock 会自死锁，必须用 RLock。
_lock = threading.RLock()
_cache: dict[str, Any] = {}


def _default() -> dict[str, Any]:
    return {
        "version": 1,
        #: 最近一次会话目录（断点续跑目标）
        "last_session_dir": "",
        #: 退出时会话状态：RUNNING / PAUSED / STOPPED / IDLE
        "last_status": "IDLE",
        #: 辩题
        "last_topic": "",
        #: 窗口最大化
        "window_maximized": False,
        #: 窗口几何 (x, y, w, h)
        "window_geometry": None,
        #: 双方模型摘要（重启后展示用，非真实密钥）
        "speaker_summary": {},
        #: 时间戳
        "updated_at": "",
    }


def load_state() -> dict[str, Any]:
    """读取状态；文件缺失/损坏时返回默认。"""
    global _cache
    with _lock:
        if _cache:
            return dict(_cache)
        if not STATE_FILE.exists():
            _cache = _default()
            return dict(_cache)
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("state.json 非对象")
            # 合并默认（补缺失键）
            merged = _default()
            merged.update({k: v for k, v in data.items() if k in merged})
            _cache = merged
            return dict(merged)
        except Exception:
            _cache = _default()
            return dict(_cache)


def _save() -> None:
    """写盘（加锁）。"""
    global _cache
    try:
        import time
        _cache["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        STATE_FILE.write_text(
            json.dumps(_cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass  # 写失败不阻塞主流程


def clear_last_session() -> None:
    """标记当前会话已结束（停止后调用），避免下次启动误恢复。"""
    global _cache
    with _lock:
        _cache = load_state()
        _cache["last_status"] = "STOPPED"
        _cache["last_session_dir"] = ""
        _save()


def keep_running_session(session_dir: str, topic: str, status: RunState,
                         config: SessionConfig | None = None) -> None:
    """保存运行中的会话状态（轮次推进/暂停/开始 时调用）。"""
    global _cache
    with _lock:
        _cache = load_state()
        _cache["last_session_dir"] = str(session_dir)
        _cache["last_topic"] = topic
        _cache["last_status"] = status.value
        if config is not None:
            _cache["speaker_summary"] = {
                "a": {
                    "label": config.speaker_a.label,
                    "base_url": config.speaker_a.base_url,
                    "model": config.speaker_a.model,
                },
                "b": {
                    "label": config.speaker_b.label,
                    "base_url": config.speaker_b.base_url,
                    "model": config.speaker_b.model,
                },
            }
        _save()


def save_window_geometry(x: int, y: int, w: int, h: int,
                         maximized: bool) -> None:
    """保存窗口几何（关窗时由 GUI 调用）。"""
    global _cache
    with _lock:
        _cache = load_state()
        _cache["window_geometry"] = [int(x), int(y), int(w), int(h)]
        _cache["window_maximized"] = bool(maximized)
        _save()


def should_restore() -> tuple[bool, str]:
    """是否应自动恢复上次会话。返回 (是否恢复, 会话目录)。"""
    state = load_state()
    status = state.get("last_status", "IDLE")
    sdir = state.get("last_session_dir", "")
    if status in ("RUNNING", "PAUSED") and sdir:
        return True, sdir
    return False, ""
