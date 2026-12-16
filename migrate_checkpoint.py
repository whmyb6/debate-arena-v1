# -*- coding: utf-8 -*-
"""一次性迁移工具：为旧版（v1.3.0 及更早、无 checkpoint）的超长会话目录
补写 checkpoint，使 v1.4.0 恢复该会话时走增量快速路径（毫秒级）。

背景：v1.3.0 及更早的会话没有 _checkpoint.json，v1.4.0 首次恢复时会全量
扫描全部事件卷（实测 10.7GB / 169 卷需要约 144 秒）。运行本脚本对该目录
做一次全量扫描并写入 checkpoint，之后 v1.4.0 重启恢复即秒开。

用法（项目虚拟环境）：
    .venv\\Scripts\\python.exe migrate_checkpoint.py <会话目录>
    # 例：
    .venv\\Scripts\\python.exe migrate_checkpoint.py "D:\\workbuddy开发项目\\大模型博弈系统\\dist_v130\\大模型博弈系统\\logs\\2026-12-10_09-20-50_110"

安全：只【新增】_checkpoint.json / _checkpoint.prev.json 两个小文件，
【不修改、不移动、不删除】任何日志。可重复运行（幂等）。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orchestrator import Orchestrator  # noqa: E402


def migrate(session_dir: str | Path) -> int:
    target = Path(session_dir).resolve()
    if not target.exists():
        print(f"[错误] 目录不存在：{target}")
        return 2
    exists = (target / "_checkpoint.json").exists()
    print(f"目标会话目录：{target}")
    print(f"状态：{'已有 checkpoint（跳过扫描，仍是安全操作）' if exists else '无 checkpoint，开始全量扫描…'}")

    t0 = time.time()
    # 用全量回放模式调用一次加载逻辑（replay_turns=0 → 扫全部卷、统计全量），
    # 该函数内部已读取 checkpoint（若有），结果精确。
    state = Orchestrator._load_resume_state(target, replay_turns=0)
    dt = time.time() - t0

    # 通过 Journal 写入 checkpoint（复用生产逻辑，含原子写 + 备份）
    # 直接调用 Journal 的静态读取看不到写入；这里用实例方式：
    from journal import Journal
    from models import SessionConfig, SpeakerConfig

    cfg = SessionConfig()
    # 触发 Journal 构造（写入 session.json 之外不影响目标目录结构）
    journal = Journal(target, cfg, append=True, seed_seq=int(state.get("max_seq", 0) or 0))
    journal.write_checkpoint({
        "last_turn": int(state.get("last_turn", 0) or 0),
        "max_seq": int(state.get("max_seq", 0) or 0),
        "turns_completed": int(state.get("turns_completed", 0) or 0),
        "turns_failed": int(state.get("turns_failed", 0) or 0),
        "turns_interrupted": int(state.get("turns_interrupted", 0) or 0),
        "a_usage": state.get("a_usage") or {},
        "b_usage": state.get("b_usage") or {},
    })

    ck = target / "_checkpoint.json"
    print(f"\n完成：耗时 {dt:.1f}s（一次性代价）。")
    print(f"  last_turn = {state.get('last_turn')}")
    print(f"  max_seq   = {state.get('max_seq')}")
    print(f"  完成轮    = {state.get('turns_completed')}（失败 {state.get('turns_failed')} / 中断 {state.get('turns_interrupted')}）")
    print(f"  写入文件  = {ck}（已存在）" if ck.exists() else f"  [警告] checkpoint 写入失败！")
    print("\n之后用 v1.4.0 恢复该会话将走增量快速路径（毫秒级）。")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(migrate(sys.argv[1]))
