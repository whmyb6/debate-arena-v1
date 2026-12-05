"""把本项目配置指向本机 MobileWork Web API 服务（8788）。

用法：
    .venv\\Scripts\\python.exe setup_webapi_config.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import save_config  # noqa: E402
from models import SessionConfig, SpeakerConfig, StopMode  # noqa: E402

#: 本机 MobileWork Web API 服务地址（OpenAI 兼容）
BASE_URL = "http://127.0.0.1:8788/v1"
#: 服务端默认走 mw-auto 自动路由；也可写 "mw-auto/auto" 显式指定
MODEL = "auto"


def main() -> int:
    cfg = SessionConfig()
    cfg.topic = "人工智能是否应当拥有法律人格"

    cfg.speaker_a = SpeakerConfig(
        name="A",
        label="提问方",
        base_url=BASE_URL,
        api_key="",           # 服务端未开启鉴权，无需密钥
        model=MODEL,
        system_prompt=(
            "你是一位犀利、严谨的辩论提问方。"
            "每一轮只提出一个尖锐且有追问价值的问题，"
            "必须直接针对对方上一轮的具体论点展开，"
            "禁止重复你已经提过的内容。不超过 100 字，直接输出内容。"
        ),
        temperature=0.85,
        max_tokens=4096,      # 推理模型需要充裕预算，避免 content 被 reasoning 吃空
        timeout=300.0,
    )

    cfg.speaker_b = SpeakerConfig(
        name="B",
        label="回答方",
        base_url=BASE_URL,
        api_key="",
        model=MODEL,
        system_prompt=(
            "你是一位论证充分的辩论回答方。"
            "直接回应对方观点并给出论据与例证，立场清晰、逻辑严密。"
            "不超过 150 字，直接输出内容。"
        ),
        temperature=0.7,
        max_tokens=4096,
        timeout=300.0,
    )

    cfg.window_turns = 10
    cfg.stop_mode = StopMode.GRACEFUL
    cfg.max_retries = 3
    cfg.stall_pause_threshold = 5
    cfg.log_raw_response = True

    ok = save_config(cfg)
    print(f"配置写入{'成功' if ok else '失败'}：{ROOT / 'config.json'}")
    print()
    print("配置摘要：")
    print(f"  辩题        : {cfg.topic}")
    print(f"  A 接口地址  : {cfg.speaker_a.base_url}")
    print(f"  A 模型      : {cfg.speaker_a.model}")
    print(f"  A max_tokens: {cfg.speaker_a.max_tokens}")
    print(f"  B 接口地址  : {cfg.speaker_b.base_url}")
    print(f"  B 模型      : {cfg.speaker_b.model}")
    print(f"  滑动窗口    : {cfg.window_turns} 轮")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
