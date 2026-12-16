"""Windows 优雅关机钩子。

背景：v1.3.0 启动博弈系统 exe 后，系统关机/重启时该进程延迟退出
（winsrvext Id 100 记录 5766ms），与 MobileWork 等 8 个进程互相拖累，
最终用户被迫强制断电。本模块目标：收到系统关机/注销通知时，**限时**落盘
并停止编排线程，尽量在 2 秒内完成，把对关机流程的拖累降到最低。

实现：
- PySide6 事件过滤器：拦截 QEvent 路由的 WM_QUERYENDSESSION / WM_ENDSESSION
  （Qt 会把 Windows 系统消息转成 QEvent.ApplicationActivate 之外的事件？
  不——更可靠的是直接注册 WinAPI 窗口子类/事件过滤器）。
  实际采用 **ctypes SetConsoleCtrlHandler 不可行（windowed exe 无控制台）**，
  因此用 Qt 原生事件过滤（nativeEventFilter）捕获 WM_QUERYENDSESSION 最可靠：
  Qt 在 Windows 下会把 WM_QUERYENDSESSION 交给 nativeEventFilter 处理。
- 收到通知后：orchestrator.stop(immediate=True) + join(timeout=2.0)，
  并把 state.json 标记为运行中（下次启动自动恢复）。
- 返回 True 放行关机（WM_QUERYENDSESSION 期望返回 TRUE 表示同意退出）。
"""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QAbstractNativeEventFilter

#: WM_QUERYENDSESSION / WM_ENDSESSION
WM_QUERYENDSESSION = 0x0011
WM_ENDSESSION = 0x0016

_handlers: list = []


class ShutdownEventFilter(QAbstractNativeEventFilter):
    """Qt 原生事件过滤器：捕获 Windows 关机前通知。"""

    def __init__(self, on_shutdown=None) -> None:  # type: ignore[no-untyped-def]
        super().__init__()
        self.on_shutdown = on_shutdown
        self._last_query_at = 0.0

    def nativeEventFilter(self, eventType, message):  # noqa: N802
        # Windows 平台：message 是 MSG* 指针；eventType 是 b"windows_generic_MSG"
        try:
            if b"windows" not in eventType:
                return False, 0
            import ctypes
            from ctypes import wintypes

            msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents
            if msg.message == WM_QUERYENDSESSION:
                # 防止同一关机会话内重复触发
                now = time.time()
                if now - self._last_query_at < 1.0:
                    return True, 1
                self._last_query_at = now
                if self.on_shutdown is not None:
                    try:
                        self.on_shutdown("query")
                    except Exception:
                        pass
                # 返回 True = 同意退出，放行关机
                return True, 1
            if msg.message == WM_ENDSESSION:
                if self.on_shutdown is not None:
                    try:
                        self.on_shutdown("end")
                    except Exception:
                        pass
                return True, 1
        except Exception:
            return False, 0
        return False, 0


def install_shutdown_hook(main_window, orchestrator_factory):  # type: ignore[no-untyped-def]
    """在主窗口上安装关机钩子。

    main_window：QMainWindow 实例。
    orchestrator_factory：可调用返回当前 Orchestrator（或 None）。
    返回已安装的 filter（调用方需保持引用）。
    """
    def _on_shutdown(kind: str) -> None:
        orch = orchestrator_factory()
        if orch is not None:
            try:
                orch.stop(immediate=True)
                orch.join(timeout=2.0)
            except Exception:
                pass
        # 保存窗口几何与运行状态（保证下次启动可恢复）
        try:
            from models import RunState
            from state import (
                keep_running_session,
                save_window_geometry,
            )

            # 若编排器存在且仍在运行（或处于运行相关状态），保留会话目录续跑
            orch_now = orchestrator_factory()
            if orch_now is not None:
                sdir = getattr(orch_now, "session_dir", None)
                if sdir:
                    status = RunState.RUNNING
                    try:
                        cur = orch_now.state
                        status = cur if cur in (
                            RunState.RUNNING, RunState.PAUSED
                        ) else RunState.RUNNING
                    except Exception:
                        pass
                    keep_running_session(
                        str(sdir),
                        getattr(main_window, "config", None).topic
                        if getattr(main_window, "config", None) else "",
                        status,
                        getattr(main_window, "config", None),
                    )
            if main_window.isMaximized():
                save_window_geometry(0, 0, 0, 0, True)
            else:
                geo = main_window.geometry()
                save_window_geometry(geo.x(), geo.y(), geo.width(), geo.height(), False)
        except Exception:
            pass

    filter_ = ShutdownEventFilter(on_shutdown=_on_shutdown)
    try:
        # 优先安装在 QWindow 上（WM_QUERYENDSESSION 会投递到顶层窗口）
        wh = main_window.windowHandle()
        if wh is not None:
            wh.installNativeEventFilter(filter_)
            return filter_
    except Exception:
        pass

    # 窗口尚未创建 handle（未 show）时，顺延到显示后再装
    from PySide6.QtCore import QTimer

    def _retry() -> None:
        try:
            wh = main_window.windowHandle()
            if wh is not None:
                wh.installNativeEventFilter(filter_)
        except Exception:
            pass

    QTimer.singleShot(500, _retry)
    return filter_
