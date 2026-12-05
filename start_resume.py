"""v1 断点续跑守护启动器。

用法：
    .venv\\Scripts\\python.exe start_resume.py [--watchdog] [--gui]

  --watchdog：同时启动一个守护进程，每 60 秒探测编排进程，
              若意外死亡（非主动退出）则自动重新拉起续跑。
  --gui：     打开 GUI 窗口（带历史预览 + 自动续跑）；
              默认无头模式（仅控制台日志，不占窗口）。

说明：
  - 续跑指向 logs/2026-11-27_14-03-12_980（中断会话）
  - 中断点：第 3222 轮结束（seq 6438）之后，继续第 3223 轮 A
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
RESUME_DIR = ROOT / "logs" / "2026-11-27_14-03-12_980"
STDOUT_LOG = ROOT / "_v1_resume_stdout.log"
STDERR_LOG = ROOT / "_v1_resume_stderr.log"

#: 事件流停滞检测（对齐 v2 watchdog）：events.jsonl 超过该秒数未更新，
#: 视为编排线程卡死（慢速响应挂起等），强杀 worker 后重新拉起。
#: v1 2026-12-01 曾因 urlopen resp.read() 无限挂起卡死 15 分钟不自愈。
#: 设为 4 分钟：大于正常单轮耗时（<3min），小于硬超时，保证卡死快速自愈。
STALE_SECONDS = 4 * 60
CHECK_INTERVAL = 30


def events_mtime() -> float:
    """事件流最后修改时间（epoch 秒）；不存在返回 0。

    兼容事件流分卷：取 events.jsonl 及所有 events.NNNNN.jsonl 中最新者。
    """
    try:
        latest = 0.0
        for p in RESUME_DIR.glob("events*.jsonl"):
            try:
                latest = max(latest, p.stat().st_mtime)
            except OSError:
                continue
        return latest
    except OSError:
        return 0.0


def is_v1_running() -> bool:
    """探测是否有 v1 编排进程在跑（命令行含 debate-arena 且含 resume）。"""
    try:
        out = subprocess.run(
            ["tasklist", "/v", "/fo", "csv", "/fi", "IMAGENAME eq pythonw.exe"],
            capture_output=True, text=True, timeout=10,
        ).stdout + subprocess.run(
            ["tasklist", "/v", "/fo", "csv", "/fi", "IMAGENAME eq python.exe"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except Exception:
        return False
    return "debate-arena" in out and "start_resume" in out


def spawn_worker(gui: bool) -> subprocess.Popen:
    args = [str(VENV_PY), str(ROOT / "main.py"), "--resume", str(RESUME_DIR)]
    if not gui:
        args += ["--headless"]
    stdout = open(STDOUT_LOG, "a", encoding="utf-8")
    stderr = open(STDERR_LOG, "a", encoding="utf-8")
    # CREATE_NO_WINDOW：worker 用 python.exe 但隐藏控制台黑框（GUI 窗口不受影响），
    # 避免每次拉起 worker 时控制台窗口弹出并抢占前台焦点。
    flags = subprocess.CREATE_NEW_PROCESS_GROUP
    flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(
        args,
        cwd=str(ROOT),
        stdout=stdout,
        stderr=stderr,
        creationflags=flags,
    )


def main() -> int:
    global _worker
    ap = argparse.ArgumentParser(description="v1 断点续跑守护")
    ap.add_argument("--watchdog", action="store_true", help="启用守护自动拉起")
    ap.add_argument("--gui", action="store_true", help="GUI 模式（默认无头）")
    args = ap.parse_args()

    if not RESUME_DIR.exists():
        print(f"[错误] 会话目录不存在：{RESUME_DIR}")
        return 2

    print(f"[启动] 断点续跑 v1 会话：{RESUME_DIR}")
    _worker = None
    if not args.watchdog:
        # 不守护：直接在前台跑 worker（无头时阻塞）
        _worker = spawn_worker(args.gui)
        _worker.wait()
        return _worker.returncode

    # 守护模式：循环探测，死亡自动拉起 + 事件停滞检测（卡死自愈）

    def _spawn():
        global _worker
        print(f"[watchdog] {time.strftime('%H:%M:%S')} 拉起 worker…")
        _worker = spawn_worker(args.gui)
        _stall_since_mtime[0] = events_mtime()
        _stall_since[0] = time.time()

    def _ensure():
        if _worker is not None and _worker.poll() is None:
            return
        _spawn()

    def _term(signum, frame):
        print("[watchdog] 收到退出信号，正在停 worker…")
        if _worker is not None and _worker.poll() is None:
            _worker.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, _term)
    signal.signal(signal.SIGTERM, _term)

    _stall_since = [time.time()]
    _stall_since_mtime = [events_mtime()]
    _spawn()
    print(f"[watchdog] 守护运行中（Ctrl+C 退出；停滞阈值 {STALE_SECONDS//60} 分钟）。")
    try:
        while True:
            time.sleep(CHECK_INTERVAL)
            if _worker is not None and _worker.poll() is not None:
                # 进程已死：正常拉起
                print(f"[watchdog] {time.strftime('%H:%M:%S')} worker 已退出（rc={_worker.returncode}）")
                _spawn()
                continue
            # 进程存活但事件流停滞 → 卡死，强杀重启
            mtime = events_mtime()
            if mtime > _stall_since_mtime[0]:
                _stall_since_mtime[0] = mtime
                _stall_since[0] = time.time()
            idle = time.time() - _stall_since[0]
            if idle > STALE_SECONDS:
                print(f"[watchdog] {time.strftime('%H:%M:%S')} ⚠ 事件流停滞 {int(idle)}s"
                      f"（>{STALE_SECONDS}s），判定卡死 → 强杀重启 worker")
                try:
                    _worker.terminate()
                    time.sleep(2)
                    if _worker.poll() is None:
                        _worker.kill()
                except Exception as exc:
                    print(f"[watchdog] 强杀异常（忽略）: {exc}")
                _spawn()
    except KeyboardInterrupt:
        _term(None, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
