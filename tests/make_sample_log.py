"""生成一份真实日志样例（3 轮），用于交付验收留证。

用本机 MobileWork 通道真实调用，日志落在项目 logs/ 目录。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import SessionConfig, SpeakerConfig  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402

PORT = 7820
CHAT_URL = f"http://127.0.0.1:{PORT}/p/mw-auto/chat/completions"


def main() -> int:
    cfg = SessionConfig(topic="人工智能是否应当拥有法律人格")
    cfg.window_turns = 5
    cfg.speaker_a = SpeakerConfig(
        name="A", label="提问方", base_url=CHAT_URL, model="auto",
        temperature=0.85, max_tokens=300, timeout=180,
        system_prompt=(
            "你是一位犀利的辩论提问方。每轮只提出一个尖锐、有追问价值的问题，"
            "必须直接针对对方上一轮的具体论点。不超过80字，不要复述指令。"
        ),
    )
    cfg.speaker_b = SpeakerConfig(
        name="B", label="回答方", base_url=CHAT_URL, model="auto",
        temperature=0.7, max_tokens=300, timeout=180,
        system_prompt=(
            "你是一位严谨的辩论回答方。直接回应对方观点并给出论据，"
            "立场清晰。不超过120字，不要复述指令。"
        ),
    )

    orch = Orchestrator(cfg, log_root=ROOT / "logs")
    print(f"会话目录：{orch.session_dir}")
    print("开始 3 轮真实博弈…\n")

    orch.run_synchronously(max_turns=3)

    for t in orch.ctx.all_turns:
        print(f"--- 第 {t.index} 轮 ---")
        print(f"A 提问：{t.question}")
        print(f"B 回答：{t.answer}\n")

    snap = orch.stats.snapshot()
    print("统计：")
    print(f"  完成轮次 {snap['turns_completed']}，失败 {snap['turns_failed']}")
    print(f"  A tokens {snap['a_tokens']}，B tokens {snap['b_tokens']}，"
          f"合计 {snap['total_tokens']}")

    day_files = sorted(
        p for p in orch.session_dir.iterdir()
        if p.is_file() and p.name.startswith("events-")
    )
    print(f"\n每日事件文件：{[p.name for p in day_files]}")

    calls = [e for e in orch.journal.events() if e.get("type") == "llm_call"]
    print(f"调用事件：{len(calls)} 条，全部含完整提示词："
          f"{all(e.get('prompt_messages') for e in calls)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
