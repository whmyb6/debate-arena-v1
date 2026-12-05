"""真实模型通道验证：用 MobileWork 本机通道做一次真对话。

如本机通道不可用，会明确报告原因，不做任何伪装成功。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import LlmClient  # noqa: E402
from models import ChatMessage, SessionConfig, SpeakerConfig  # noqa: E402


def discover_upstream_port() -> int | None:
    """从 MobileWork 约定位置发现上游代理端口。"""
    port_file = Path(os.environ.get("USERPROFILE", "")) / ".mobilework" / "model-proxy-port"
    if port_file.exists():
        try:
            return int(port_file.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            return None
    return None


def list_models(port: int) -> list[str]:
    """探测上游可用的 provider/model 组合。

    MobileWork 本机上游实现的是 OpenAI 兼容路由
        POST /p/<providerId>/chat/completions
    但没有 /v1/models 清单端点（根路径返回 404）。
    因此这里改为逐个尝试候选 provider，用一次最小真实调用判活。
    """
    candidates = ["mw-auto"]
    probe_body = json.dumps({
        "model": "auto",
        "messages": [{"role": "user", "content": "1"}],
        "max_tokens": 8,
    }).encode("utf-8")

    alive: list[str] = []
    for prov in candidates:
        url = f"http://127.0.0.1:{port}/p/{prov}/chat/completions"
        req = urllib.request.Request(
            url, data=probe_body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
            alive.append(prov)
        except Exception as exc:
            print(f"  provider {prov} 不可用：{exc}")
    return alive


def to_chat_url(port: int, provider: str) -> str:
    """本项目客户端接受 base_url，会自动补 /v1/chat/completions。

    但本机上游的路径是 /p/<provider>/chat/completions（没有 /v1），
    因此这里直接给出完整的 chat/completions 地址，
    SpeakerConfig.chat_url 会原样使用它。
    """
    return f"http://127.0.0.1:{port}/p/{provider}/chat/completions"


def main() -> int:
    print("=" * 68)
    print("  真实模型通道验证（MobileWork 本机通道）")
    print("=" * 68)

    port = discover_upstream_port()
    if port is None:
        print("\n未发现 MobileWork 端口文件，跳过真实通道验证。")
        return 0

    print(f"\n发现上游端口：{port}")
    providers = list_models(port)
    print(f"可用 provider：{len(providers)} 个：{providers}")
    if not providers:
        print("\n未发现可用 provider，无法继续真实调用验证。")
        return 0

    provider = providers[0]
    chat_url = to_chat_url(port, provider)
    print(f"使用通道：{chat_url}")

    model = "auto"

    print(f"\n[1] 单模型真实调用（provider={provider}）")
    cfg = SpeakerConfig(
        base_url=chat_url,
        model=model,
        temperature=0.7,
        max_tokens=200,
        timeout=120,
    )
    res = LlmClient(cfg).chat([
        ChatMessage(role="system", content="你是简洁的助手，回答不超过20字。"),
        ChatMessage(role="user", content="请用一句话说明什么是辩论。"),
    ])
    if res.ok:
        print(f"  成功（{res.latency_ms} ms）")
        print(f"  回复：{res.text[:120]}")
        print(f"  用量：{res.usage}")
    else:
        print(f"  失败：{res.error}")
        return 1

    print("\n[2] 双模型真实博弈（各 1 轮）")
    from orchestrator import Orchestrator

    s_cfg = SessionConfig(topic="人工智能是否应当拥有法律人格")
    s_cfg.speaker_a = SpeakerConfig(
        name="A", label="提问方", base_url=chat_url,
        model=model, temperature=0.8, max_tokens=200, timeout=120,
        system_prompt="你是犀利的提问方，每轮只提出一个尖锐问题，不超过60字。",
    )
    s_cfg.speaker_b = SpeakerConfig(
        name="B", label="回答方", base_url=chat_url,
        model=model, temperature=0.7, max_tokens=200, timeout=120,
        system_prompt="你是严谨的回答方，直接回应对方观点，不超过80字。",
    )

    with tempfile.TemporaryDirectory() as tmp:
        orch = Orchestrator(s_cfg, log_root=Path(tmp))
        orch.run_synchronously(max_turns=1)
        print(f"  完成轮次：{orch.stats.turns_completed}，失败：{orch.stats.turns_failed}")
        for t in orch.ctx.all_turns:
            print(f"  A 提问：{(t.question or '')[:80]}")
            print(f"  B 回答：{(t.answer or '')[:80]}")

        calls = [e for e in orch.journal.events() if e.get("type") == "llm_call"]
        print(f"  调用事件：{len(calls)} 条")
        all_prompted = all(e.get("prompt_messages") for e in calls)
        print(f"  全部含完整提示词：{all_prompted}")
        snap = orch.stats.snapshot()
        print(f"  累计 tokens：{snap['total_tokens']}")

        if calls:
            first = calls[0]
            print("\n  [留痕抽查] 第 1 次调用的完整提示词：")
            for m in first["prompt_messages"]:
                content = str(m["content"]).replace("\n", " ")
                print(f"    [{m['role']}] {content[:100]}")

    print("\n真实通道验证完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
