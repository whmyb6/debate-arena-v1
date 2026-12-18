"""基于本机 MobileWork Web API 服务（8788）的真实端到端测试。

验证项：
1. 服务端健康与模型清单
2. 单模型真实调用
3. 双模型真实博弈（多轮，无限循环 + 用户停止）
4. 完整提示词留痕核查
5. 停止及时性与统计准确性
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import LlmClient  # noqa: E402
from models import ChatMessage, SessionConfig, SpeakerConfig, StopMode  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402

BASE_URL = "http://127.0.0.1:8788/v1"
PASS = 0
FAIL = 0
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name} :: {detail}")
        print(f"  [FAIL] {name}  {detail}")


def http_get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    print("=" * 70)
    print("  对话博弈系统 × MobileWork Web API 真实端到端测试")
    print("=" * 70)

    # ---- 1. 服务端健康 ----
    print("\n[1] Web API 服务端健康检查")
    try:
        health = http_get("http://127.0.0.1:8788/health")
    except Exception as exc:
        print(f"  服务端不可用：{exc}")
        print("  请先启动：python server.py（在 mobilework-openai-api 目录）")
        return 1

    check("服务端状态 ok", health.get("status") == "ok", str(health.get("status")))
    up = health.get("upstream", {})
    check("上游连通", bool(up.get("ok")), str(up.get("ok")))
    ep = up.get("endpoint", {})
    print(f"  上游端口：{ep.get('port')}（{ep.get('source')}）")
    print(f"  路由模型：{up.get('probeRoutedModel')}")

    try:
        models = http_get("http://127.0.0.1:8788/v1/models")
        ids = [m["id"] for m in models.get("data", [])]
        check("模型清单非空", len(ids) > 0, str(ids))
        print(f"  可用模型：{ids}")
    except Exception as exc:
        check("模型清单可获取", False, str(exc))

    # ---- 2. 单模型真实调用 ----
    print("\n[2] 单模型真实调用（经 Web API）")
    cfg = SpeakerConfig(
        base_url=BASE_URL, model="auto", temperature=0.7,
        max_tokens=1024, timeout=300,
    )
    res = LlmClient(cfg).chat([
        ChatMessage(role="system", content="你是简洁的助手，回答不超过30字。"),
        ChatMessage(role="user", content="请用一句话解释什么是法律人格。"),
    ])
    check("真实调用成功", res.ok, res.error)
    if res.ok:
        print(f"  回复：{res.text[:100]}")
        print(f"  耗时：{res.latency_ms} ms")
        print(f"  用量：{res.usage}")
        check("返回正文非空", bool(res.text.strip()))
        check("用量含 total_tokens", res.usage.get("total_tokens", 0) > 0)
        check("未被截断", not res.truncated)

    print("\n[3] 连接测试按钮所用逻辑（test_connection）")
    t = LlmClient(cfg).test_connection(timeout=120)
    check("连接测试通过", t.ok, t.error)

    # ---- 3. 双模型真实博弈 ----
    print("\n[4] 双模型真实博弈（经 Web API，跑 3 轮）")
    s_cfg = SessionConfig(topic="人工智能是否应当拥有法律人格")
    s_cfg.window_turns = 10
    s_cfg.stop_mode = StopMode.GRACEFUL
    s_cfg.max_retries = 3
    s_cfg.speaker_a = SpeakerConfig(
        name="A", label="提问方", base_url=BASE_URL, model="auto",
        temperature=0.85, max_tokens=4096, timeout=300,
        system_prompt=(
            "你是一位犀利、严谨的辩论提问方。每轮只提出一个尖锐且有追问价值的问题，"
            "必须直接针对对方上一轮的具体论点展开。不超过100字，直接输出内容。"
        ),
    )
    s_cfg.speaker_b = SpeakerConfig(
        name="B", label="回答方", base_url=BASE_URL, model="auto",
        temperature=0.7, max_tokens=4096, timeout=300,
        system_prompt=(
            "你是一位论证充分的辩论回答方。直接回应对方观点并给出论据，"
            "立场清晰。不超过150字，直接输出内容。"
        ),
    )

    log_root = ROOT / "logs"
    orch = Orchestrator(s_cfg, log_root=log_root)
    print(f"  日志目录：{orch.session_dir}")
    print("  开始 3 轮真实辩论…（每轮约 10-30 秒）\n")

    t0 = time.time()
    orch.run_synchronously(max_turns=3)
    elapsed = time.time() - t0

    for turn in orch.ctx.all_turns:
        print(f"  ── 第 {turn.index} 轮 ──")
        print(f"  A 提问：{turn.question}")
        print(f"  B 回答：{turn.answer}")
        print()

    snap = orch.stats.snapshot()
    print(f"  总耗时：{elapsed:.1f}s")
    print(f"  完成轮次：{snap['turns_completed']}，失败：{snap['turns_failed']}")
    print(f"  A tokens：{snap['a_tokens']}，B tokens：{snap['b_tokens']}，"
          f"合计：{snap['total_tokens']}")

    check("完成 3 轮", snap["turns_completed"] == 3, str(snap["turns_completed"]))
    check("无失败轮次", snap["turns_failed"] == 0, str(snap["turns_failed"]))
    check("产生了真实 token 消耗", snap["total_tokens"] > 0,
          str(snap["total_tokens"]))

    # ---- 4. 留痕核查 ----
    print("\n[5] 完整提示词留痕核查")
    events = orch.journal.events()
    calls = [e for e in events if e.get("type") == "llm_call"]
    day_files = [p for p in orch.session_dir.iterdir()
                 if p.is_file() and p.name.startswith("events-")]

    check("当日事件文件存在（每日一个）", len(day_files) == 1,
          str([p.name for p in day_files]))
    check("每次调用都含完整提示词",
          all(e.get("prompt_messages") for e in calls))
    check("事件记录了真实端点",
          all("8788" in e.get("endpoint", "") for e in calls),
          str([e.get("endpoint") for e in calls[:2]]))

    if calls:
        last = calls[-1]
        print(f"\n  [留痕抽查] 最后一次调用（seq={last['seq']}, "
              f"speaker={last['speaker']}, turn={last['turn']}）")
        print(f"  端点：{last['endpoint']}")
        print(f"  参数：{json.dumps(last['params'], ensure_ascii=False)}")
        print("  完整提示词：")
        for m in last["prompt_messages"]:
            content = str(m["content"]).replace("\n", " ")
            print(f"    [{m['role']}] {content[:110]}")

        check("提示词含 system 角色",
              any(m["role"] == "system" for m in last["prompt_messages"]))
        check("提示词末条为 user",
              last["prompt_messages"][-1]["role"] == "user")

    # 密钥不应出现在日志（此处无密钥，但流程仍应成立）
    raw = day_files[0].read_text(encoding="utf-8") if day_files else ""
    check("日志可正常读取", len(raw) > 0)

    # ---- 5. 无限循环 + 用户停止 ----
    print("\n[6] 无限循环与用户停止（真实调用）")
    cfg2 = SessionConfig(topic="测试停止：人工智能是否应受严格监管")
    cfg2.speaker_a = s_cfg.speaker_a
    cfg2.speaker_b = s_cfg.speaker_b

    events_log: list[str] = []

    def on_ev(etype: str, payload: dict) -> None:
        if etype == "log":
            events_log.append(payload.get("message", ""))

    orch2 = Orchestrator(cfg2, on_event=on_ev, log_root=log_root)
    orch2.start()
    check("启动后进入运行态", orch2.state.value == "RUNNING", orch2.state.value)

    # 让它自然跑，直到产生至少 1 轮或超时
    deadline = time.time() + 120
    while time.time() < deadline and orch2.ctx.total_turns < 1:
        time.sleep(0.5)
    check("自动产生了对话轮次", orch2.ctx.total_turns >= 1,
          str(orch2.ctx.total_turns))

    t1 = time.time()
    orch2.stop(immediate=False)
    converged = orch2.join(timeout=15)
    stop_cost = time.time() - t1
    print(f"  停止耗时：{stop_cost:.1f}s")
    check("停止后线程收敛", converged)
    check("停止响应及时（<=15s）", stop_cost <= 15, f"{stop_cost:.1f}s")
    check("停止后状态为 STOPPED", orch2.state.value == "STOPPED",
          orch2.state.value)

    n = orch2.ctx.total_turns
    time.sleep(3)
    check("停止后不再产生新轮次", orch2.ctx.total_turns == n,
          f"{n} -> {orch2.ctx.total_turns}")
    check("停止事件已写入日志",
          any("停止" in s for s in events_log), str(events_log[-3:]))

    if orch2.ctx.all_turns:
        print(f"\n  停止前最后一轮：")
        lt = orch2.ctx.all_turns[-1]
        print(f"    A：{(lt.question or '')[:90]}")
        print(f"    B：{(lt.answer or '')[:90]}")

    # ---- 汇总 ----
    print("\n" + "=" * 70)
    print(f"  通过 {PASS} 项，失败 {FAIL} 项")
    if FAILURES:
        print("\n  失败明细：")
        for f in FAILURES:
            print(f"    - {f}")
    print(f"\n  日志目录：{log_root}")
    print("=" * 70)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
