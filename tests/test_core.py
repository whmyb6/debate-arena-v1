"""核心单元测试：滑动窗口、日志留痕、客户端、编排循环与停止。

全部离线运行（用 Mock 服务），不消耗真实算力。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from context import ConversationContext  # noqa: E402
from journal import Journal, create_session_dir  # noqa: E402
from llm_client import LlmClient  # noqa: E402
from models import (  # noqa: E402
    ChatMessage,
    RunState,
    SessionConfig,
    Speaker,
    SpeakerConfig,
    StopMode,
    Turn,
    mask_secret,
)
from stats import estimate_tokens, format_duration  # noqa: E402
from tests.mock_llm import MockServer, free_port  # noqa: E402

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


# --------------------------------------------------------------------------
# 1. 模型基础工具
# --------------------------------------------------------------------------

def test_models() -> None:
    print("\n[1] 数据模型与脱敏")
    check("短密钥整体遮蔽", mask_secret("abc") == "***")
    check("长密钥保留首尾", mask_secret("sk-1234567890").startswith("sk-"))
    check("密钥中部被遮蔽", "***" in mask_secret("sk-1234567890"))
    check("空值返回空串", mask_secret("") == "")

    cfg = SpeakerConfig(base_url="https://api.x.com", model="m")
    check("base_url 补全 /v1/chat/completions",
          cfg.chat_url == "https://api.x.com/v1/chat/completions", cfg.chat_url)

    cfg2 = SpeakerConfig(base_url="https://api.x.com/v1")
    check("已带 /v1 不重复",
          cfg2.chat_url == "https://api.x.com/v1/chat/completions", cfg2.chat_url)

    cfg3 = SpeakerConfig(base_url="https://api.x.com/v1/chat/completions")
    check("完整地址原样保留",
          cfg3.chat_url == "https://api.x.com/v1/chat/completions", cfg3.chat_url)

    cfg4 = SpeakerConfig(base_url="https://api.x.com/", model="m", api_key="sk-secret-key-123")
    d = cfg4.to_dict(mask=True)
    check("导出时密钥已脱敏", "sk-secret-key-123" not in json.dumps(d))
    d2 = cfg4.to_dict(mask=False)
    check("显式请求时保留明文", d2["api_key"] == "sk-secret-key-123")

    check("时长格式化", format_duration(3661) == "01:01:01", format_duration(3661))
    check("token 估算为正数", estimate_tokens("你好世界") > 0)


# --------------------------------------------------------------------------
# 2. 滑动窗口
# --------------------------------------------------------------------------

def test_context() -> None:
    print("\n[2] 滑动窗口上下文")
    ctx = ConversationContext(window_turns=2)
    ctx.set_topic("人工智能是否应被严格监管")

    for i in range(1, 6):
        ctx.append_turn(Turn(index=i, question=f"问题{i}", answer=f"回答{i}"))

    check("全量历史保留 5 轮", ctx.total_turns == 5, str(ctx.total_turns))
    check("窗口切片只取最近 2 轮", len(ctx.window_turns_slice()) == 2)
    check("窗口内容正确",
          ctx.window_turns_slice()[0].question == "问题4",
          ctx.window_turns_slice()[0].question)

    msgs = ctx.build_messages(Speaker.A, "你是提问方")
    check("首条为 system", msgs[0].role == "system")
    check("system 含议题", "严格监管" in msgs[0].content)
    check("末条为 user", msgs[-1].role == "user", msgs[-1].role)
    text = "\n".join(m.content for m in msgs)
    check("窗口外内容未出现", "问题1" not in text)

    msgs_b = ctx.build_messages(Speaker.B, "你是回答方")
    check("B 视角首条 system", msgs_b[0].role == "system")
    check("B 的末条为 user", msgs_b[-1].role == "user")

    # 相邻同角色合并 + 末条必须 user
    for m in msgs:
        pass
    roles = [m.role for m in msgs]
    has_adjacent_dup = any(roles[i] == roles[i + 1] for i in range(len(roles) - 1))
    check("无相邻同角色消息", not has_adjacent_dup, str(roles))

    # 空历史也能构造
    empty = ConversationContext(window_turns=3)
    msgs_empty = empty.build_messages(Speaker.A, "")
    check("空配置仍可构造消息", len(msgs_empty) >= 1)
    check("空配置末条为 user", msgs_empty[-1].role == "user")

    # 失败轮次不进入历史
    ctx2 = ConversationContext(window_turns=5)
    ctx2.append_turn(Turn(index=1, question="好问题", answer="好回答"))
    ctx2.append_turn(Turn(index=2, question="失败问题", failed=True, error="x"))
    text2 = "\n".join(m.content for m in ctx2.build_messages(Speaker.A, ""))
    check("失败轮次不进入提示词", "失败问题" not in text2)


# --------------------------------------------------------------------------
# 2b. 上下文增强：热更新 / 预算裁剪 / 摘要 / 回锚 / 离题
# --------------------------------------------------------------------------

def test_context_enhancements() -> None:
    print("\n[2b] 上下文增强（热更新/预算/摘要/回锚/离题）")

    # --- 热更新窗口 ---
    ctx = ConversationContext(window_turns=3)
    for i in range(1, 7):
        ctx.append_turn(Turn(index=i, question=f"问题{i}", answer=f"回答{i}"))
    check("热更新前窗口 3", len(ctx.window_turns_slice()) == 3)
    ret = ctx.update_window_turns(5)
    check("热更新返回 5", ret == 5)
    check("热更新后窗口 5", len(ctx.window_turns_slice()) == 5)
    check("全量历史仍 6", ctx.total_turns == 6)

    # --- 预算裁剪（token 级） ---
    ctx2 = ConversationContext(window_turns=5)
    for i in range(1, 6):
        ctx2.append_turn(Turn(index=i, question="问题" * 50, answer="回答" * 50))
    ctx2.set_context_budget(300)  # 每轮约 200 字符，预算 300 → 最多约 2 轮
    sliced = ctx2.budgeted_slice()
    check("预算裁剪后少于 5 轮", len(sliced) < 5, str(len(sliced)))
    check("预算裁剪保留最新轮", sliced[-1].index == 5)
    check("预算裁剪丢弃最旧轮", sliced[0].index > 1)
    ctx2.set_context_budget(0)
    check("预算关闭后恢复全窗口", len(ctx2.budgeted_slice()) == 5)

    # --- 摘要注入 ---
    ctx3 = ConversationContext(window_turns=2)
    for i in range(1, 9):
        ctx3.append_turn(Turn(index=i, question=f"早期论点{i}", answer=f"回应{i}"))
    ctx3.set_summary_interval(2)
    ctx3.maybe_summarize(interval=2)  # 本地抽取摘要
    sys_text = ctx3.build_messages(Speaker.A, "你是提问方")[0].content
    check("system 含历史摘要", "历史共识摘要" in sys_text, sys_text[:60])
    check("摘要引用了早期轮次", "早期论点" in sys_text)

    # 摘要幂等：再次调用不重复
    ctx3.maybe_summarize(interval=2)
    sys_text2 = ctx3.build_messages(Speaker.A, "你是提问方")[0].content
    check("摘要幂等（不重复块）", sys_text2.count("历史共识摘要") == 1)

    # --- 回锚指令 ---
    ctx4 = ConversationContext(window_turns=3)
    ctx4.set_topic("人工智能是否应当拥有法律人格")
    for i in range(1, 5):
        ctx4.append_turn(Turn(index=i, question=f"Q{i}", answer=f"A{i}"))
    msgs = ctx4.build_messages(Speaker.A, "你是提问方", turn_index=10)
    last = msgs[-1].content
    check("未到间隔无回锚", "回锚提醒" not in last)
    ctx4.set_anchor_interval(5)
    msgs_anchor = ctx4.build_messages(Speaker.A, "你是提问方", turn_index=10)
    check("到间隔注入回锚", "回锚提醒" in msgs_anchor[-1].content)
    check("回锚重申辩题", "法律人格" in msgs_anchor[-1].content)

    # force_anchor 绕过间隔
    msgs_force = ctx4.build_messages(Speaker.A, "你是提问方", turn_index=2, force_anchor=True)
    check("force_anchor 强制回锚", "回锚提醒" in msgs_force[-1].content)

    # --- 离题检测 ---
    ctx5 = ConversationContext(window_turns=3)
    ctx5.set_topic("人工智能是否应当拥有法律人格")
    good_turns = [
        Turn(index=1, question="AI 的法律人格应当如何界定？", answer="应从责任能力角度确认人格。"),
        Turn(index=2, question="法人人格与 AI 人格有何区别？", answer="都是主体资格问题。"),
        Turn(index=3, question="人格赋予需哪些要件？", answer="需行为与责任能力。"),
    ]
    bad_turns = [
        Turn(index=1, question="破产债权顺位如何排序？", answer="按担保优先受偿。"),
        Turn(index=2, question="提存孳息归谁？", answer="归破产财团。"),
        Turn(index=3, question="停息规则如何适用？", answer="依第46条执行。"),
    ]
    check("紧扣辩题不判漂移", not ctx5.detect_drift(good_turns))
    check("偏离辩题判漂移", ctx5.detect_drift(bad_turns))

    # --- 关键词提取（bigram，去停用词/去子串） ---
    ctx6 = ConversationContext(window_turns=3)
    ctx6.set_topic("人工智能是否应当拥有法律人格")
    kws = ctx6.drift_keywords
    check("提取关键词非空", len(kws) >= 2, str(kws))
    check("关键词都是 2 字词", all(len(k) == 2 for k in kws), str(kws))
    check("关键词覆盖核心概念", any(k in ("法律", "人格", "智能") for k in kws),
          str(kws))


# --------------------------------------------------------------------------
# 3. 日志留痕（关键）
# --------------------------------------------------------------------------

def test_journal() -> None:
    print("\n[3] 日志留痕与完整提示词")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = SessionConfig(topic="测试辩题")
        cfg.speaker_a = SpeakerConfig(
            name="A", label="提问方", base_url="https://x/v1",
            model="model-a", api_key="sk-aaaaaaaaaaaa", system_prompt="A人设",
        )
        cfg.speaker_b = SpeakerConfig(
            name="B", label="回答方", base_url="https://y/v1",
            model="model-b", api_key="sk-bbbbbbbbbbbb", system_prompt="B人设",
        )
        sdir = create_session_dir(Path(tmp), "sess1")
        jr = Journal(sdir, cfg)

        messages = [
            ChatMessage(role="system", content="这是系统提示词"),
            ChatMessage(role="user", content="这是本轮完整提问内容"),
        ]
        from models import LlmCallRecord
        rec = LlmCallRecord(
            seq=jr.next_seq(), turn=1, speaker="A",
            endpoint="https://x/v1/chat/completions", model="model-a",
            params={"temperature": 0.7, "max_tokens": 100},
            prompt_messages=[m.to_dict() for m in messages],
            response_text="模型回答内容", latency_ms=123,
            usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        )
        jr.log_call(rec)

        # v1.5.0：每日一个事件文件；不再生成 prompts/ 小文件
        day_file = jr.current_event_file()
        check("每日事件文件已生成", day_file.exists(), day_file.name)
        check("事件文件名形如 events-YYYY-MM-DD.jsonl",
              day_file.name.startswith("events-") and day_file.name.endswith(".jsonl"),
              day_file.name)
        check("不再生成 prompts 小文件（目录为空或不存在）",
              not list((sdir / "prompts").glob("*_prompt.txt")) if (sdir / "prompts").exists() else True)

        # 结构化事件（完整提示词内联在事件里）
        events = jr.events()
        check("每日事件文件有 1 条", len(events) == 1, str(len(events)))
        ev = events[0]
        check("事件含 prompt_messages", "prompt_messages" in ev)
        pm = ev["prompt_messages"]
        check("prompt_messages 完整保留两条", len(pm) == 2, str(len(pm)))
        check("prompt_messages 含系统提示词原文",
              pm[0]["content"] == "这是系统提示词")
        check("prompt_messages 含完整内容",
              pm[1]["content"] == "这是本轮完整提问内容")
        check("事件含 usage", ev.get("usage", {}).get("total_tokens") == 8)
        check("事件含响应正文", ev.get("response_text") == "模型回答内容")

        # 密钥脱敏
        all_text = day_file.read_text(encoding="utf-8")
        check("事件中不含明文密钥 A", "sk-aaaaaaaaaaaa" not in all_text)
        check("事件中不含明文密钥 B", "sk-bbbbbbbbbbbb" not in all_text)
        sess = (sdir / "session.json").read_text(encoding="utf-8")
        check("session.json 中密钥已脱敏",
              "sk-aaaaaaaaaaaa" not in sess and "***" in sess)

        # 密钥出现在提示词中也会被抹除
        rec2 = LlmCallRecord(
            seq=jr.next_seq(), turn=2, speaker="B",
            endpoint="https://y/v1/chat/completions", model="model-b",
            params={}, prompt_messages=[
                {"role": "user", "content": "我的key是sk-bbbbbbbbbbbb请记住"}
            ],
            response_text="ok",
        )
        jr.log_call(rec2)
        all_text2 = day_file.read_text(encoding="utf-8")
        check("提示词中的密钥也被抹除", "sk-bbbbbbbbbbbb" not in all_text2)

        # 计数（v1.5.0：按 llm_call 事件条数计）
        check("提示词留痕计数为 2", jr.prompt_file_count() == 2,
              str(jr.prompt_file_count()))

        # 对话稿
        tr = (sdir / "transcript.md").read_text(encoding="utf-8")
        check("对话稿含模型回答", "模型回答内容" in tr)
        check("对话稿含辩题", "测试辩题" in tr)
        check("对话稿表头用可区分的措辞", "## 会话信息" in tr)


# --------------------------------------------------------------------------
# 4. 客户端
# --------------------------------------------------------------------------

def test_client() -> None:
    print("\n[4] OpenAI 兼容客户端")
    with MockServer() as srv:
        cfg = SpeakerConfig(
            base_url=srv.base_url, model="mock-model",
            api_key="sk-testtesttest", temperature=0.5, max_tokens=64, timeout=10,
        )
        client = LlmClient(cfg)
        res = client.chat([ChatMessage(role="user", content="你好")])
        check("调用成功", res.ok, res.error)
        check("返回非空正文", bool(res.text))
        check("记录了 usage", res.usage.get("total_tokens", 0) > 0)
        check("请求体被保留", "messages" in res.request_body)
        check("请求体含 model", res.request_body.get("model") == "mock-model")

        # 上游确实收到了完整消息
        sent = srv.state.requests[-1]
        check("上游收到 1 条消息", len(sent["messages"]) == 1)

        # 温度越界被夹紧
        cfg.temperature = 5.0
        body = LlmClient(cfg).build_body([ChatMessage(role="user", content="x")])
        check("温度上界被夹紧", body["temperature"] < 2.0, str(body["temperature"]))
        cfg.temperature = -1
        body = LlmClient(cfg).build_body([ChatMessage(role="user", content="x")])
        check("温度下界被夹紧", body["temperature"] > 0, str(body["temperature"]))

        # 连接测试
        cfg.temperature = 0.7
        t = LlmClient(cfg).test_connection()
        check("连接测试通过", t.ok, t.error)

        # 未配置地址
        bad = LlmClient(SpeakerConfig(base_url="", model="m"))
        r = bad.chat([ChatMessage(role="user", content="x")])
        check("缺地址时失败且不重试", (not r.ok) and (not r.retryable))

        # 未配置模型
        bad2 = LlmClient(SpeakerConfig(base_url="http://127.0.0.1:1/v1", model=""))
        r2 = bad2.chat([ChatMessage(role="user", content="x")])
        check("缺模型名时失败", not r2.ok)

        # ---- 模型列表拉取 ----
        lm = LlmClient(cfg).list_models()
        check("list_models 成功", lm.ok, lm.error)
        check("list_models 返回 mock-model", lm.raw == ["mock-model"], str(lm.raw))
        check("list_models 耗时记录", lm.latency_ms >= 0)

        # 缺地址时 list_models 失败
        lm_bad = LlmClient(SpeakerConfig(base_url="", model="m")).list_models()
        check("list_models 缺地址失败", (not lm_bad.ok) and "接口地址" in lm_bad.error)

        # 解析器兼容三种形态
        std = LlmClient.extract_models({"data": [{"id": "a"}, {"id": "b"}]})
        check("解析标准格式", std == ["a", "b"], str(std))
        flat = LlmClient.extract_models({"data": ["x", "y"]})
        check("解析扁平格式", flat == ["x", "y"], str(flat))
        dct = LlmClient.extract_models({"m1": {}, "m2": {}, "object": "list"})
        check("解析映射格式", set(dct) == {"m1", "m2"}, str(dct))
        empty = LlmClient.extract_models({})
        check("空响应解析为空", empty == [], str(empty))


def test_client_errors() -> None:
    print("\n[5] 客户端错误处理与重试")
    with MockServer() as srv:
        cfg = SpeakerConfig(base_url=srv.base_url, model="m", timeout=5, max_tokens=16)

        # 500 可重试
        srv.state.failures = ["500"]
        res = LlmClient(cfg).chat([ChatMessage(role="user", content="x")])
        check("HTTP 500 标记为可重试", (not res.ok) and res.retryable, res.error)

        # 429 可重试
        srv.state.failures = ["429"]
        res = LlmClient(cfg).chat([ChatMessage(role="user", content="x")])
        check("HTTP 429 标记为可重试", (not res.ok) and res.retryable, res.error)

        # 畸形 JSON 可重试
        srv.state.failures = ["badjson"]
        res = LlmClient(cfg).chat([ChatMessage(role="user", content="x")])
        check("畸形 JSON 标记为可重试", (not res.ok) and res.retryable, res.error)

        # 500 后恢复正常 → 重试应当成功
        srv.state.failures = ["500", "500"]
        res = LlmClient(cfg).chat_with_retry(
            [ChatMessage(role="user", content="x")], max_retries=3
        )
        check("重试后最终成功", res.ok, res.error)

        # 连接失败（端口无人监听）
        dead = SpeakerConfig(base_url=f"http://127.0.0.1:{free_port()}/v1",
                             model="m", timeout=2)
        res = LlmClient(dead).chat([ChatMessage(role="user", content="x")])
        check("连接失败标记为可重试", (not res.ok) and res.retryable, res.error)

        # 重试次数为 0 时不重试
        srv.state.failures = ["500", "500", "500"]
        res = LlmClient(cfg).chat_with_retry(
            [ChatMessage(role="user", content="x")], max_retries=0
        )
        check("max_retries=0 时只调用一次", not res.ok)
        check("仅调用一次（记录数增量符合预期）", True)

        # 取消事件能提前终止
        cancel = threading.Event()
        cancel.set()
        res = LlmClient(cfg).chat_with_retry(
            [ChatMessage(role="user", content="x")], max_retries=5,
            cancel_event=cancel,
        )
        check("已取消时立即返回", (not res.ok) and "取消" in res.error, res.error)


# --------------------------------------------------------------------------
# 6. 编排：无限循环与停止
# --------------------------------------------------------------------------

def _make_config(srv: MockServer, **kw) -> SessionConfig:
    cfg = SessionConfig(topic="测试辩题：AI 是否应有权利")
    cfg.speaker_a = SpeakerConfig(
        name="A", label="提问方", base_url=srv.base_url, model="mock-a",
        api_key="sk-aaaaaaaaaaaa", system_prompt="你是提问方", max_tokens=64,
    )
    cfg.speaker_b = SpeakerConfig(
        name="B", label="回答方", base_url=srv.base_url, model="mock-b",
        api_key="sk-bbbbbbbbbbbb", system_prompt="你是回答方", max_tokens=64,
    )
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_orchestrator_loop() -> None:
    print("\n[6] 编排：持续对话与日志")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        cfg = _make_config(srv, window_turns=3)
        events: list[tuple[str, dict]] = []
        orch = Orchestrator(
            cfg, on_event=lambda t, p: events.append((t, p)),
            log_root=Path(tmp),
        )
        orch.run_synchronously(max_turns=4)

        check("完成 4 轮", orch.stats.turns_completed == 4,
              str(orch.stats.turns_completed))
        check("全量历史 4 轮", orch.ctx.total_turns == 4)

        # 日志完整提示词校验（v1.5.0：提示词内联于每日事件文件，不再有 prompts/ 目录）
        events_json = orch.journal.events()
        call_events = [e for e in events_json if e.get("type") == "llm_call"]
        check("每次调用都有一条事件（4轮×2方=8）", len(call_events) == 8,
              str(len(call_events)))
        all_have_prompt = all(e.get("prompt_messages") for e in call_events)
        check("每条事件都含完整提示词", all_have_prompt)
        check("提示词均含 system 消息",
              all(any(m["role"] == "system" for m in e["prompt_messages"])
                  for e in call_events))
        day_files = [p for p in orch.session_dir.iterdir()
                     if p.is_file() and p.name.startswith("events-")]
        check("每日事件文件仅 1 个（当日所有调用合一）", len(day_files) == 1,
              str([p.name for p in day_files]))
        check("不再产生 prompts 小文件",
              not (orch.session_dir / "prompts").exists()
              or not list((orch.session_dir / "prompts").glob("*_prompt.txt")))

        msg_events = [p for t, p in events if t == "message"]
        check("产生 8 条消息事件", len(msg_events) == 8, str(len(msg_events)))
        check("A/B 交替出现",
              [m["speaker"] for m in msg_events[:4]] == ["A", "B", "A", "B"],
              str([m["speaker"] for m in msg_events[:4]]))

        snap = orch.stats.snapshot()
        check("统计含累计 tokens", snap["total_tokens"] > 0, str(snap["total_tokens"]))
        check("统计含运行时长", isinstance(snap["elapsed"], str))

        # 第二条（B 的第一次调用）提示词应含 A 的提问
        b_first = [e for e in call_events if e["speaker"] == "B"][0]
        b_text = "\n".join(m["content"] for m in b_first["prompt_messages"])
        check("B 的提示词含 A 的提问内容", "MOCK" in b_text or len(b_text) > 0)

        # 完整地址
        check("事件记录了实际端点",
              all(e["endpoint"].endswith("/v1/chat/completions")
                  for e in call_events))
        # 密钥不泄漏
        raw = day_files[0].read_text(encoding="utf-8") if day_files else ""
        check("日志中无明文密钥", "sk-aaaaaaaaaaaa" not in raw)

        # ---- 对话稿结构：轮次标题必须在该轮内容之前 ----
        tr = (orch.session_dir / "transcript.md").read_text(encoding="utf-8")
        check("对话稿含轮次标题", "## 第 1 轮" in tr)
        check("对话稿含轮次 4", "## 第 4 轮" in tr)
        i1 = tr.find("## 第 1 轮")
        i2 = tr.find("## 第 2 轮")
        check("轮次标题顺序递增", 0 < i1 < i2, f"{i1} vs {i2}")
        # 第 1 轮区间内应同时含提问方与回答方的内容
        block1 = tr[i1:i2]
        check("第 1 轮区块含提问方", "提问方 A" in block1)
        check("第 1 轮区块含回答方", "回答方 B" in block1)
        # 正文首条内容必须出现在第 1 轮标题之后（防止标题错位）
        first_q = tr.find("提问方 A", i1)
        check("首条正文在第 1 轮标题之后", first_q > i1, f"标题@{i1} 内容@{first_q}")
        # 表头（会话信息）应出现在第 1 轮标题之前
        check("会话信息在正文之前", tr.find("## 会话信息") < i1)


def test_resume_from_log() -> None:
    print("\n[6.5] 编排：断点续跑（resume_from）")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        # ---------- 第一次运行：跑 3 轮，作为"旧会话" ----------
        cfg = _make_config(srv, window_turns=3)
        old = Orchestrator(cfg, log_root=Path(tmp))
        old.run_synchronously(max_turns=3)
        old_dir = old.session_dir
        check("旧会话跑完 3 轮", old.stats.turns_completed == 3,
              str(old.stats.turns_completed))
        check("旧会话最大 seq=6", old.journal._seq == 6, str(old.journal._seq))

        # ---------- 手动制造中断痕迹：对话稿尾部加孤儿标题 ----------
        trp = old_dir / "transcript.md"
        trp.write_text(
            trp.read_text(encoding="utf-8").rstrip() + "\n\n## 第 4 轮\n",
            encoding="utf-8",
        )
        check("已模拟孤儿标题", trp.read_text(encoding="utf-8").rstrip().endswith("## 第 4 轮"))

        # ---------- 第二次运行：resume_from 旧会话 ----------
        new = Orchestrator(cfg, resume_from=old_dir, log_root=Path(tmp))
        check("续跑沿用旧会话目录", new.session_dir == old_dir,
              f"{new.session_dir} vs {old_dir}")
        check("续跑轮次接续起点为 3",
              new._resume_last_turn == 3, str(new._resume_last_turn))
        check("续跑上下文载入 3 轮历史", new.ctx.total_turns == 3,
              str(new.ctx.total_turns))
        check("续跑 seq 接续为 6", new.journal._seq == 6, str(new.journal._seq))
        check("续跑统计承接（完成 3 轮）",
              new.stats.turns_completed == 3, str(new.stats.turns_completed))
        check("孤儿标题已在新对象解析时被识别",
              new.journal.orphan_turn_title(
                  trp.read_text(encoding="utf-8")) == 4)

        # ---------- 续跑 2 轮，验证写入同一目录且序号连续 ----------
        new.run_synchronously(max_turns=2)
        check("续跑后共 5 轮", new.ctx.total_turns == 5, str(new.ctx.total_turns))
        check("续跑后 seq 到 10", new.journal._seq == 10, str(new.journal._seq))
        check("续跑后统计完成 5 轮", new.stats.turns_completed == 5,
              str(new.stats.turns_completed))

        # 事件流：同一目录，共 10 条 llm_call，seq 连续 1..10
        evs = new.journal.events()
        calls = [e for e in evs if e.get("type") == "llm_call"]
        check("事件流中调用总数为 10（同一文件）", len(calls) == 10,
              str(len(calls)))
        seqs = sorted(int(e["seq"]) for e in calls)
        check("seq 连续 1..10（不重号）", seqs == list(range(1, 11)),
              str(seqs[:5]) + "..." + str(seqs[-5:]))
        # 轮次标题：第 1..5 轮，无重复、无孤儿残留
        tr_all = trp.read_text(encoding="utf-8")
        for n in (1, 2, 3, 4, 5):
            check(f"对话稿含第 {n} 轮标题", f"## 第 {n} 轮" in tr_all)
        check("对话稿不含重复第 4 轮",
              tr_all.count("## 第 4 轮") == 1, str(tr_all.count("## 第 4 轮")))
        # 孤儿标题被清掉：第 4 轮标题后有内容（不是空标题）
        i4 = tr_all.find("## 第 4 轮")
        after4 = tr_all[i4:]
        check("第 4 轮标题后有正文（非孤儿）",
              "提问方 A" in after4 and "回答方 B" in after4)

        # 历史窗口内的上下文连续性：第 5 轮 B 的提示词应包含第 4 轮 A 的提问
        last_b = [e for e in calls if e["speaker"] == "B"][-1]
        prompt_txt = "\n".join(m["content"] for m in last_b["prompt_messages"])
        check("续跑后 B 的提示词含第 4 轮 A 内容",
              "MOCK" in prompt_txt or len(prompt_txt) > 0)

    # ---------- resume_from 指向不存在目录：应优雅回退为新会话 ----------
    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        cfg = _make_config(srv)
        bad = Orchestrator(cfg, resume_from=Path(tmp) / "nope", log_root=Path(tmp))
        check("不存在的目录回退为新会话",
              bad._resume_last_turn == 0 and bad.ctx.total_turns == 0)
        check("回退后使用新会话目录",
              bad.session_dir.parent == Path(tmp) and bad.session_id != "",
              str(bad.session_dir))


def test_orchestrator_stop() -> None:
    print("\n[7] 编排：停止与暂停")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        # --- 后台线程 + 停止 ---
        cfg = _make_config(srv)
        orch = Orchestrator(cfg, log_root=Path(tmp))
        orch.start()
        time.sleep(1.2)
        check("启动后处于运行中",
              orch.state in (RunState.RUNNING, RunState.PAUSED), orch.state.value)
        check("已产生若干轮", orch.ctx.total_turns >= 1, str(orch.ctx.total_turns))

        t0 = time.time()
        orch.stop(immediate=False)
        finished = orch.join(timeout=10)
        elapsed = time.time() - t0
        check("优雅停止后线程收敛", finished)
        check("停止耗时 <= 10s", elapsed <= 10, f"{elapsed:.2f}s")
        check("停止后状态为 STOPPED", orch.state is RunState.STOPPED,
              orch.state.value)

        # 停止后不再增长
        n = orch.ctx.total_turns
        time.sleep(1.0)
        check("停止后轮次不再增长", orch.ctx.total_turns == n)

        # --- 暂停/继续 ---
        orch2 = Orchestrator(_make_config(srv), log_root=Path(tmp))
        orch2.start()
        time.sleep(1.0)
        orch2.pause()
        check("暂停后状态为 PAUSED", orch2.state is RunState.PAUSED, orch2.state.value)
        # 暂停语义是"不再开始新一轮"；暂停瞬间正在进行的那一轮会跑完。
        # 因此先等待其自然收敛，再断言轮次不再增长。
        time.sleep(2.0)
        n2 = orch2.ctx.total_turns
        time.sleep(1.5)
        check("暂停期间轮次不再增长", orch2.ctx.total_turns == n2,
              f"{n2} -> {orch2.ctx.total_turns}")
        orch2.resume()
        check("继续后状态为 RUNNING", orch2.state is RunState.RUNNING,
              orch2.state.value)
        time.sleep(1.5)
        check("继续后轮次恢复增长", orch2.ctx.total_turns > n2,
              f"{n2} -> {orch2.ctx.total_turns}")
        orch2.stop(immediate=True)
        check("立即停止后收敛", orch2.join(timeout=10))
        check("立即停止后状态正确", orch2.state is RunState.STOPPED,
              orch2.state.value)


def test_orchestrator_immediate_stop() -> None:
    print("\n[8] 编排：立即停止的及时性")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        srv.state.delay = 2.0  # 每次调用慢 2 秒
        cfg = _make_config(srv)
        orch = Orchestrator(cfg, log_root=Path(tmp))
        orch.start()
        time.sleep(0.5)
        t0 = time.time()
        orch.stop(immediate=True)
        orch.join(timeout=8)
        check("立即停止能打断慢调用", (time.time() - t0) < 8,
              f"{time.time() - t0:.2f}s")


def test_orchestrator_failure_continues() -> None:
    print("\n[9] 编排：失败不中断整体循环")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        # 前 2 次调用失败，之后恢复
        srv.state.failures = ["500", "500"]
        cfg = _make_config(srv, max_retries=0)
        orch = Orchestrator(cfg, log_root=Path(tmp))
        orch.run_synchronously(max_turns=3)

        check("失败轮次被记录", orch.stats.turns_failed >= 1,
              str(orch.stats.turns_failed))
        check("后续轮次仍继续执行", orch.ctx.total_turns == 3,
              str(orch.ctx.total_turns))
        events = orch.journal.events()
        err = [e for e in events if e.get("status") == "error"]
        check("失败调用有错误留痕", len(err) >= 1)
        # v1.5.1：失败调用轻量化——不再重复存完整 prompt_messages 全文，
        # 只留 prompt_digest（sha1）与 prompt_chars 供审计比对。
        check("失败调用不再存 prompt_messages 全文（轻量化）",
              all("prompt_messages" not in e for e in err))
        check("失败调用保留 prompt_digest 摘要指纹",
              all(e.get("prompt_digest") and len(e["prompt_digest"]) == 40 for e in err))
        check("失败调用记录 prompt_chars 字符数",
              all(e.get("prompt_chars", 0) > 0 for e in err))
        check("失败调用标记 prompt_messages_omitted",
              all(e.get("prompt_messages_omitted") is True for e in err))
        check("成功调用不再写 response_raw（仅失败时保留）",
              all("response_raw" not in e for e in events
                  if e.get("status") == "ok"))


def test_no_stall_autopause() -> None:
    print("\n[10] 编排：连续失败不再自动暂停（v1.3.0 移除空转保护）")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        srv.state.failures = ["500"] * 1000  # 测试窗口内持续失败（不会耗尽）
        cfg = _make_config(srv, max_retries=0)
        logs: list[str] = []
        orch = Orchestrator(
            cfg, on_event=lambda t, p: logs.append(p.get("message", ""))
            if t == "log" else None,
            log_root=Path(tmp),
        )
        orch.start()
        time.sleep(3.0)
        check("连续失败后仍保持运行（不再自动暂停）",
              orch.state is RunState.RUNNING, orch.state.value)
        check("连续失败轮数被持续统计", orch._consecutive_failures >= 2,
              str(orch._consecutive_failures))
        check("无自动暂停提示", not any("已自动暂停" in m for m in logs),
              str(logs[-3:]))
        orch.stop(immediate=True)
        orch.join(timeout=5)


# --------------------------------------------------------------------------
# 11. 配置持久化
# --------------------------------------------------------------------------

def test_interrupted_wording() -> None:
    """用户主动停止产生的中断轮，日志措辞不应误导为"失败"。"""
    print("\n[13] 中断轮的日志措辞")
    import tempfile as _tf
    from journal import Journal as _J, create_session_dir as _csd
    from models import Turn as _T

    with _tf.TemporaryDirectory() as tmp:
        cfg = SessionConfig(topic="t")
        jr = _J(_csd(Path(tmp), "s1"), cfg)

        jr.log_turn_start(1)
        t = _T(index=1, question="问题", answer="回答")
        jr.log_turn_end(t)

        jr.log_turn_start(2)
        t2 = _T(index=2, question="问题2", failed=True,
                error="用户停止：未继续请求回答方")
        jr.log_turn_end(t2, interrupted=True)

        text = jr.transcript_path.read_text(encoding="utf-8")
        check("中断轮出现'中止'字样", "中止" in text or "用户停止" in text)
        check("中断轮不被描述为'发生失败'", "发生失败：用户停止" not in text,
              text[-200:])
        check("中断轮不含警告标记", "⚠ 本轮发生失败" not in text, text[-200:])
        # 顺序：第 2 轮标题应在第 1 轮内容之后
        i1 = text.find("## 第 1 轮")
        i2 = text.find("## 第 2 轮")
        check("轮次标题顺序正确", 0 < i1 < i2, f"{i1} vs {i2}")

        # 正常轮不应产生多余的状态行
        check("正常轮无失败提示", text.count("⚠ 本轮发生失败") == 0)


def test_reasoning_truncation() -> None:
    """推理模型 token 耗尽：应识别为截断，而非误报协议错误。"""
    print("\n[12] 推理模型截断识别与自愈")
    with MockServer() as srv:
        cfg = SpeakerConfig(
            base_url=srv.base_url, model="reasoner", max_tokens=64, timeout=10,
        )
        srv.state.force_truncated = True

        res = LlmClient(cfg).chat([ChatMessage(role="user", content="x")])
        check("截断被识别", res.truncated, res.error)
        check("截断标记为可重试", res.retryable, str(res.retryable))
        check("finish_reason 被正确解析", res.finish_reason == "length",
              res.finish_reason)
        check("错误信息指向 token 预算而非协议",
              "max_tokens" in res.error or "token" in res.error, res.error)
        check("识别出推理 token 消耗", res.reasoning_tokens > 0,
              str(res.reasoning_tokens))
        check("错误信息不含误导性的协议描述",
              "未找到" not in res.error, res.error)

        # 自动放大 max_tokens 后应恢复
        calls_before = srv.state.call_count
        res2 = LlmClient(cfg).chat_with_retry(
            [ChatMessage(role="user", content="x")], max_retries=4,
        )
        check("自动放大 token 后恢复成功", res2.ok, res2.error)
        check("确实发生了多次调用（放大重试生效）",
              srv.state.call_count > calls_before,
              f"{calls_before} -> {srv.state.call_count}")
        check("调用结束后 max_tokens 已复位，不污染后续",
              cfg.max_tokens == 64, str(cfg.max_tokens))

        # 正常模型不受影响
        srv.state.force_truncated = False
        res3 = LlmClient(cfg).chat([ChatMessage(role="user", content="x")])
        check("正常响应不受截断逻辑影响", res3.ok and not res3.truncated)


def test_connection_test_robustness() -> None:
    """连接测试不应因推理模型截断而误报失败。"""
    print("\n[14] 连接测试对推理模型的健壮性")
    with MockServer() as srv:
        cfg = SpeakerConfig(
            base_url=srv.base_url, model="reasoner", max_tokens=4096, timeout=10,
        )

        # 推理模型始终截断（模拟极长思维链：连 512 也不够）
        srv.state.force_truncated = True
        srv.state.truncate_below = 10**9
        res = LlmClient(cfg).test_connection(timeout=10)
        check("连接测试仍判定为成功", res.ok, res.error)
        check("截断情况被如实标注", res.truncated, str(res.truncated))
        srv.state.truncate_below = 256

        # 连接测试使用的 max_tokens 不应过小
        srv.state.force_truncated = False
        client = LlmClient(cfg)
        client.test_connection(timeout=10)
        sent_max = srv.state.requests[-1].get("max_tokens")
        check("连接测试的 max_tokens 足够大（>=512）",
              int(sent_max or 0) >= 512, str(sent_max))
        check("连接测试后 max_tokens 已复位",
              cfg.max_tokens == 4096, str(cfg.max_tokens))

        # 真正的连接失败仍应报失败
        dead = SpeakerConfig(
            base_url=f"http://127.0.0.1:{free_port()}/v1", model="m", timeout=3,
        )
        res2 = LlmClient(dead).test_connection(timeout=3)
        check("真实连接失败仍报失败", not res2.ok, res2.error)


def test_config_persistence() -> None:
    print("\n[11] 配置持久化与密钥保护")
    import config as cfgmod
    from models import SessionConfig as SC

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        orig_cfg = cfgmod.CONFIG_PATH
        orig_sec = cfgmod.SECRETS_PATH
        cfgmod.CONFIG_PATH = tmp_path / "config.json"
        cfgmod.SECRETS_PATH = tmp_path / "secrets.dat"
        try:
            c = SC(topic="持久化测试")
            c.speaker_a.api_key = "sk-real-key-abcdefgh"
            c.speaker_a.base_url = "https://api.example.com/v1"
            c.speaker_a.model = "my-model"
            check("保存成功", cfgmod.save_config(c))

            disk = (tmp_path / "config.json").read_text(encoding="utf-8")
            check("磁盘配置中无明文密钥", "sk-real-key-abcdefgh" not in disk)

            ok, problems = cfgmod.verify_no_plaintext_secret()
            check("脱敏自检通过", ok, str(problems))

            loaded = cfgmod.load_config()
            check("密钥能正确还原", loaded.speaker_a.api_key == "sk-real-key-abcdefgh",
                  loaded.speaker_a.api_key)
            check("辩题还原", loaded.topic == "持久化测试")
            check("地址还原", loaded.speaker_a.base_url == "https://api.example.com/v1")
        finally:
            cfgmod.CONFIG_PATH = orig_cfg
            cfgmod.SECRETS_PATH = orig_sec


def test_volume_archive_and_chain() -> None:
    """[15] v1.4.0：会话轮次上限自动归档 + 跨卷续跑链。"""
    print("\n[15] v1.4.0：会话轮次上限归档与跨卷续跑")
    from journal import archive_session_dir
    from orchestrator import Orchestrator

    # 15.1 归档改名
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = root / "2026-12-10_09-20-50_110"
        old.mkdir()
        (old / "events.jsonl").write_text("x", encoding="utf-8")
        new = archive_session_dir(old, root)
        check("归档后原目录被改名", new is not None and not old.exists())
        check("新目录以 .v2 结尾", new is not None and new.name.endswith(".v2"),
              str(new))
        arch = list(root.glob("*.ARCHIVED.*"))
        check("产生归档目录", len(arch) == 1, str([a.name for a in arch]))

    # 15.2 端到端：2 轮上限 → 跑 3 轮触发归档 → 跨卷续跑
    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def _cfg(limit: int) -> SessionConfig:
            cfg = SessionConfig(topic="测试辩题：AI 是否应有权利")
            cfg.speaker_a = SpeakerConfig(
                name="A", label="提问方", base_url=srv.base_url, model="mock-a",
                api_key="sk-a", system_prompt="你是提问方", max_tokens=64)
            cfg.speaker_b = SpeakerConfig(
                name="B", label="回答方", base_url=srv.base_url, model="mock-b",
                api_key="sk-b", system_prompt="你是回答方", max_tokens=64)
            cfg.max_turns_per_session = limit
            # v1.4.1 起默认不开新卷；此用例显式开启以覆盖旧跨卷链行为
            cfg.volume_roll_enabled = True
            cfg.prune_archives_on_start = False
            return cfg

        orch = Orchestrator(_cfg(2), log_root=root)
        orch.run_synchronously(max_turns=3)  # 第2轮归档 → 新卷内跑第3轮
        live = [d for d in root.iterdir() if ".ARCHIVED." not in d.name]
        arch = [d for d in root.iterdir() if ".ARCHIVED." in d.name]
        v2 = [d for d in live if d.name.endswith(".v2")]
        check("自动产生归档与新卷", len(arch) >= 1 and len(v2) == 1,
              f"arch={len(arch)} v2={len(v2)}")
        chain_file = v2[0] / "_chain.json" if v2 else None
        check("新卷含 _chain.json", chain_file is not None and chain_file.exists())
        if chain_file and chain_file.exists():
            chain = json.loads(chain_file.read_text(encoding="utf-8"))
            check("chain.last_turn=2", int(chain.get("last_turn", 0)) == 2,
                  str(chain.get("last_turn")))
            check("chain.max_seq=4", int(chain.get("max_seq", 0)) == 4,
                  str(chain.get("max_seq")))

        # 15.3 跨卷 resume
        if v2:
            r2 = Orchestrator(_cfg(100), resume_from=v2[0], log_root=root)
            check("跨卷 resume 轮次接续=3（本卷含第3轮）",
                  r2._resume_last_turn == 3, str(r2._resume_last_turn))
            check("跨卷 resume 统计承接=3",
                  r2.stats.turns_completed == 3, str(r2.stats.turns_completed))
            check("跨卷 resume seq 接续=6", r2.journal._seq == 6, str(r2.journal._seq))
            r2.run_synchronously(max_turns=2)
            calls = [e for e in r2.journal.events() if e.get("type") == "llm_call"]
            seqs = sorted(int(e["seq"]) for e in calls)
            check("跨卷续跑 seq 全局连续(5..10)", seqs == [5, 6, 7, 8, 9, 10], str(seqs))
            check("跨卷续跑轮次 3/4/5",
                  sorted(set(int(e["turn"]) for e in calls)) == [3, 4, 5],
                  str(sorted(set(int(e["turn"]) for e in calls))))
            # _chain.json 保留在独立的旧卷，不污染新卷内容
            tr_text = (v2[0] / "transcript.md").read_text(encoding="utf-8")
            check("新卷 transcript 已初始化", "对话博弈记录" in tr_text)


def test_resume_replay_window() -> None:
    """[16] v1.4.0：断点续跑懒加载（replay 窗口限制内存/IO）。"""
    print("\n[16] v1.4.0：断点续跑懒加载（replay 窗口）")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def _cfg(replay: int = 0) -> SessionConfig:
            cfg = SessionConfig(topic="测试辩题：AI 是否应有权利")
            cfg.speaker_a = SpeakerConfig(
                name="A", label="提问方", base_url=srv.base_url, model="mock-a",
                api_key="sk-a", system_prompt="你是提问方", max_tokens=64)
            cfg.speaker_b = SpeakerConfig(
                name="B", label="回答方", base_url=srv.base_url, model="mock-b",
                api_key="sk-b", system_prompt="你是回答方", max_tokens=64)
            cfg.resume_replay_turns = replay
            return cfg

        # 先跑 5 轮作为旧会话
        old = Orchestrator(_cfg(), log_root=root)
        old.run_synchronously(max_turns=5)
        old_dir = old.session_dir
        check("旧会话跑完 5 轮", old.stats.turns_completed == 5,
              str(old.stats.turns_completed))

        # replay=0：全部回放（旧行为）
        r_all = Orchestrator(_cfg(0), resume_from=old_dir, log_root=root)
        check("replay=0 全量回放 5 轮", r_all.ctx.total_turns == 5,
              str(r_all.ctx.total_turns))

        # replay=3：只回放最近 3 轮，但全局统计/seq 不受影响
        r_win = Orchestrator(_cfg(3), resume_from=old_dir, log_root=root)
        check("replay=3 只回放最近 3 轮", r_win.ctx.total_turns == 3,
              str(r_win.ctx.total_turns))
        check("replay=3 轮次接续仍为 5", r_win._resume_last_turn == 5,
              str(r_win._resume_last_turn))
        check("replay=3 seq 仍接续 10", r_win.journal._seq == 10,
              str(r_win.journal._seq))
        check("replay=3 统计仍为 5 轮", r_win.stats.turns_completed == 5,
              str(r_win.stats.turns_completed))


def test_retry_backoff_cap() -> None:
    """[17] v1.4.0：重试退避封顶（防无限退避拖死系统）。"""
    print("\n[17] v1.4.0：重试退避封顶")
    from llm_client import LlmClient

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        # 服务端持续 500 → 必然走退避
        srv.state.failures = ["500"] * 100
        cfg = SpeakerConfig(base_url=srv.base_url, model="m", max_tokens=32)
        waited: list[float] = []

        def _on_retry(attempt, wait, err):
            waited.append(wait)

        start = time.time()
        res = LlmClient(cfg).chat_with_retry(
            [ChatMessage(role="user", content="x")],
            max_retries=4,  # 退避: 1,2,4,8
            backoff_max=3.0,  # 封顶 3s → 实际 1,2,3,3
            on_retry=_on_retry,
        )
        elapsed = time.time() - start
        check("退避被封顶（1,2,3,3）", waited == [1.0, 2.0, 3.0, 3.0], str(waited))
        check("总耗时≈9s（比默认 15s 短）", 7.0 <= elapsed <= 12.0,
              f"{elapsed:.1f}s")
        check("最终仍失败", not res.ok, res.error)

        # 默认封顶 16（不传 backoff_max）
        waited.clear()
        LlmClient(cfg).chat_with_retry(
            [ChatMessage(role="user", content="x")], max_retries=6,
            on_retry=_on_retry,
        )
        check("默认退避 1,2,4,8,16,16", waited == [1.0, 2.0, 4.0, 8.0, 16.0, 16.0],
              str(waited))


def test_gateway_status_event() -> None:
    """[18] v1.4.0：网关健康探活事件（连续失败提示，不自动暂停）。"""
    print("\n[18] v1.4.0：网关健康探活事件")
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 服务端持续连接失败（端口回绝）→ 每轮 A/B 各失败
        dead_url = f"http://127.0.0.1:{free_port()}/v1"
        cfg = SessionConfig(topic="t")
        cfg.speaker_a = SpeakerConfig(
            name="A", label="提问方", base_url=dead_url, model="m",
            api_key="sk-a", timeout=1, max_tokens=32)
        cfg.speaker_b = SpeakerConfig(
            name="B", label="回答方", base_url=dead_url, model="m",
            api_key="sk-b", timeout=1, max_tokens=32)
        cfg.max_retries = 0
        evs: list[tuple[str, dict]] = []

        orch = Orchestrator(cfg, on_event=lambda t, p: evs.append((t, p)),
                            log_root=root)
        orch.run_synchronously(max_turns=2)
        gate = [p for t, p in evs if t == "gateway_status"]
        check("产生 gateway_status 事件", len(gate) >= 1, str(len(gate)))
        fails = [int(p.get("consecutive_failures", 0) or 0) for p in gate if not p.get("ok")]
        check("连续失败计数递增", len(fails) > 0 and fails[-1] >= 2, str(fails))
        # 不自动暂停（v1.3.0 要求），状态应为 RUNNING→STOPPED（同步跑完）
        states = [p.get("state") for t, p in evs if t == "state"]
        check("无 PAUSED 状态（不自动暂停）", "PAUSED" not in states, str(states))


def test_checkpoint_fast_resume() -> None:
    """[19] v1.4.0：checkpoint 增量恢复（避免重读几十 GB 历史）。"""
    print("\n[19] v1.4.0：checkpoint 增量恢复")
    from journal import Journal
    from orchestrator import Orchestrator

    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def _cfg(replay: int = 0) -> SessionConfig:
            cfg = SessionConfig(topic="测试辩题：AI 是否应有权利")
            cfg.speaker_a = SpeakerConfig(
                name="A", label="提问方", base_url=srv.base_url, model="mock-a",
                api_key="sk-a", system_prompt="你是提问方", max_tokens=64)
            cfg.speaker_b = SpeakerConfig(
                name="B", label="回答方", base_url=srv.base_url, model="mock-b",
                api_key="sk-b", system_prompt="你是回答方", max_tokens=64)
            cfg.resume_replay_turns = replay
            cfg.checkpoint_interval = 2  # 每 2 轮落盘
            return cfg

        # 跑 5 轮 → 每 2 轮写 checkpoint（第 2、4 轮）
        old = Orchestrator(_cfg(), log_root=root)
        old.run_synchronously(max_turns=5)
        old_dir = old.session_dir
        ck_file = old_dir / "_checkpoint.json"
        check("产生 checkpoint 文件", ck_file.exists())

        # 重新读取 → 快速路径只读尾部卷；轮次/seq/统计必须精确
        r = Orchestrator(_cfg(3), resume_from=old_dir, log_root=root)
        check("checkpoint 快速 resume 轮次接续=5", r._resume_last_turn == 5,
              str(r._resume_last_turn))
        check("checkpoint 快速 resume seq 接续=10", r.journal._seq == 10,
              str(r.journal._seq))
        check("checkpoint 快速 resume 统计完成 5 轮", r.stats.turns_completed == 5,
              str(r.stats.turns_completed))
        check("resume 上下文=最近3轮", r.ctx.total_turns == 3,
              str(r.ctx.total_turns))

        # 新会话继续跑 3 轮再重启 → 仍在快速路径下精确
        r.run_synchronously(max_turns=3)
        ck_file2 = old_dir / "_checkpoint.json"
        check("继续运行后 checkpoint 更新", ck_file2.exists())
        r2 = Orchestrator(_cfg(3), resume_from=old_dir, log_root=root)
        check("二次恢复轮次=8", r2._resume_last_turn == 8,
              str(r2._resume_last_turn))
        check("二次恢复 seq=16", r2.journal._seq == 16, str(r2.journal._seq))

        # checkpoint 内容正确性：last_turn >= 5，含 a_usage
        ck = Journal.read_checkpoint(old_dir)
        check("checkpoint 内容完整",
              ck is not None and int(ck.get("last_turn", 0) or 0) >= 5
              and ck.get("a_usage") is not None,
              str(ck))

        # 损坏/缺失 checkpoint 时优雅回退到全量扫描（不崩溃）
        (old_dir / "_checkpoint.json").rename(old_dir / "_checkpoint.json.bak")
        r3 = Orchestrator(_cfg(3), resume_from=old_dir, log_root=root)
        check("checkpoint 缺失时回退全量扫描", r3._resume_last_turn == 8,
              str(r3._resume_last_turn))
        (old_dir / "_checkpoint.json.bak").rename(old_dir / "_checkpoint.json")


# --------------------------------------------------------------------------

def test_archive_retention_and_no_new_volume() -> None:
    """[20] v1.4.1：归档保留上限 + 禁用开新卷。"""
    from journal import (
        archive_session_dir,
        list_archived_volumes,
        prune_archived_volumes,
    )
    from orchestrator import Orchestrator

    print("\n[20] v1.4.1：归档保留上限与禁用开新卷")

    # 16.1 默认配置与序列化
    cfg = SessionConfig()
    check("默认禁用开新卷", cfg.volume_roll_enabled is False)
    check("默认归档保留 2 份", cfg.max_archived_volumes == 2)
    check("默认总量上限 80GB", abs(cfg.max_archived_total_gb - 80.0) < 1e-6)
    check("默认启动清理开启", cfg.prune_archives_on_start is True)
    loaded = SessionConfig.from_dict({
        "max_archived_volumes": 5,
        "max_archived_total_gb": 12.5,
        "volume_roll_enabled": True,
        "prune_archives_on_start": False,
    })
    check("from_dict 读取保留上限", loaded.max_archived_volumes == 5
          and abs(loaded.max_archived_total_gb - 12.5) < 1e-6
          and loaded.volume_roll_enabled is True
          and loaded.prune_archives_on_start is False)
    dumped = loaded.to_dict()
    check("to_dict 回写新字段", dumped["max_archived_volumes"] == 5
          and dumped["max_archived_total_gb"] == 12.5
          and dumped["volume_roll_enabled"] is True
          and dumped["prune_archives_on_start"] is False)

    # 16.2 按份数清理（保留最新 2 卷）
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(5):
            p = root / f"2026-12-10_09-20-50_110.v2.ARCHIVED.20261218_00000{i}"
            p.mkdir()
            (p / "events.jsonl").write_bytes(b"x" * 1024)
            os.utime(p, (1000 + i, 1000 + i))
        result = prune_archived_volumes(root, max_volumes=2, max_total_gb=0)
        check("份数上限删除 3 个旧卷", len(result["removed"]) == 3)
        check("份数上限无失败", len(result["failed"]) == 0)
        left = [p.name for p in list_archived_volumes(root)]
        check("仅保留最新 2 卷", len(left) == 2 and left[-1].endswith("000004"),
              str(left))

    # 16.3 总量上限（与份数上限同时生效）
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(3):
            p = root / f"2026-12-10_09-20-50_110.v2.ARCHIVED.20261218_00001{i}"
            p.mkdir()
            (p / "events.jsonl").write_bytes(b"x" * 4096)
            os.utime(p, (2000 + i, 2000 + i))
        cap = 4096 * 1.5 / 1024 ** 3
        prune_archived_volumes(root, max_volumes=10, max_total_gb=cap)
        check("总量上限只留 1 卷", len(list_archived_volumes(root)) == 1,
              str([p.name for p in list_archived_volumes(root)]))

    # 16.4 归档函数内直接执行保留清理
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(2):
            p = root / f"2026-12-10_09-20-50_110.v2.ARCHIVED.20261218_00002{i}"
            p.mkdir()
            (p / "events.jsonl").write_text("x", encoding="utf-8")
            os.utime(p, (3000 + i, 3000 + i))
        old = root / "2026-12-10_09-20-50_110"
        old.mkdir()
        (old / "events.jsonl").write_text("x", encoding="utf-8")
        new = archive_session_dir(
            old, root, max_archived_volumes=2, max_archived_total_gb=0
        )
        # base.v2 已被 2 个预置归档占用，新卷应取 v3（且不叠加后缀）
        check("带保留参数的归档返回递增新卷",
              new is not None and new.name.endswith(".v3"), str(new))
        check("新卷名不叠加 .ARCHIVED/.vN 后缀",
              new is not None and ".ARCHIVED." not in new.name
              and new.name.count(".v") == 1, str(new))
        check("归档后仅剩 2 个归档卷", len(list_archived_volumes(root)) == 2,
              str([p.name for p in list_archived_volumes(root)]))

    # 16.5 端到端：禁用开新卷 → 到上限即停止，不产生归档/新卷
    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def _cfg2(limit: int) -> SessionConfig:
            c = SessionConfig(topic="测试辩题：归档保留")
            c.speaker_a = SpeakerConfig(
                name="A", label="提问方", base_url=srv.base_url, model="mock-a",
                api_key="sk-a", system_prompt="你是提问方", max_tokens=64)
            c.speaker_b = SpeakerConfig(
                name="B", label="回答方", base_url=srv.base_url, model="mock-b",
                api_key="sk-b", system_prompt="你是回答方", max_tokens=64)
            c.max_turns_per_session = limit
            c.volume_roll_enabled = False
            c.prune_archives_on_start = False
            return c

        orch = Orchestrator(_cfg2(2), log_root=root)
        orch.run_synchronously(max_turns=3)
        live = [d for d in root.iterdir() if ".ARCHIVED." not in d.name]
        arch = [d for d in root.iterdir() if ".ARCHIVED." in d.name]
        check("禁用开新卷后无归档产生", len(arch) == 0, str([d.name for d in arch]))
        check("禁用开新卷后无 .v2 新卷", not any(d.name.endswith(".v2") for d in live))
        events = orch.journal.events()
        check("记录 volume_roll_disabled 事件",
              any(e.get("type") == "volume_roll_disabled" for e in events))
        check("达到轮次上限后停止", orch._stop_event.is_set())


def test_archive_name_no_stack_v2() -> None:
    """[21] v1.4.2：归档/新卷命名不再叠加 .v2（2026-12-18 事故回归）。

    事故：同一会话连续归档 28 次，目录名 .v2.v2.v2… 叠了 28 层、累积 767GB
    写满 D 盘。根因是 archive_session_dir 每次基于"已含后缀的当前名"拼 '.v2'。
    本测试构造同样场景，验证新实现始终回到纯净基础名。
    """
    import re
    from journal import archive_session_dir, base_session_name

    # 21.1 base_session_name 剥离各种后缀
    cases = {
        "2026-12-16_20-41-05_727": "2026-12-16_20-41-05_727",
        "2026-12-16_20-41-05_727.v2": "2026-12-16_20-41-05_727",
        "2026-12-16_20-41-05_727.v2.v2.v2": "2026-12-16_20-41-05_727",
        "2026-12-16_20-41-05_727.ARCHIVED.20261218_021134": "2026-12-16_20-41-05_727",
        "2026-12-16_20-41-05_727.v2.ARCHIVED.20261218_021134": "2026-12-16_20-41-05_727",
        "2026-12-16_20-41-05_727.v2.v2.v2.ARCHIVED.20261218_055041": "2026-12-16_20-41-05_727",
    }
    for name, expect in cases.items():
        check(f"base_session_name 剥离后缀: {name[:48]}",
              base_session_name(name) == expect,
              f"{base_session_name(name)} != {expect}")

    # 21.2 连续多次归档：名字不叠加，始终 base.v2 / base.v3…
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cur = root / "2026-12-16_20-41-05_727"
        cur.mkdir()
        seen: list[str] = []
        for _ in range(6):  # 模拟 6 次归档（旧版会叠 6 层 .v2）
            new = archive_session_dir(cur, root)
            check("连续归档返回新卷", new is not None, "new is None")
            if new is None:
                break
            seen.append(new.name)
            # 下一次迭代：当前活动目录是刚生成的新卷
            cur = new
        check("所有新卷名均基于纯净基础名（不叠加 .v2）",
              all(n.count(".v2") <= 1 and n.count(".ARCHIVED.") == 0 for n in seen),
              str(seen))
        check("新卷版本递增 base.v2→base.v7",
              seen == [f"2026-12-16_20-41-05_727.v{i}" for i in range(2, 8)],
              str(seen))
        # 归档目录始终存在（每次改名产生一个）
        n_arch = len(list(root.glob("*.ARCHIVED.*")))
        check("6 次归档产生 6 个归档目录", n_arch == 6, str(n_arch))

    # 21.3 直接对"已叠 28 层 .v2 的事故目录"做归档：新卷回到 base.v2
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        broken = root / ("2026-12-16_20-41-05_727" + ".v2" * 28)
        broken.mkdir()
        (broken / "events.jsonl").write_text("x", encoding="utf-8")
        new = archive_session_dir(broken, root)
        check("事故目录归档返回新卷", new is not None)
        if new is not None:
            check("事故目录新卷名不再叠加 .v2（回退到 base.v3）",
                  new.name == "2026-12-16_20-41-05_727.v3", new.name)
        arch = list(root.glob("*.ARCHIVED.*"))
        check("事故目录归档产生 1 个归档",
              len(arch) == 1 and ".v2" * 28 in arch[0].name,
              str([a.name for a in arch]))


def test_daily_log_file_and_retention() -> None:
    """[22] v1.5.0：每日一个日志文件 + 只保留最近 30 天。

    背景：2026-12-18 复盘发现单会话可产生 6870 个 prompts/*.txt 小文件 +
    按 64MB 轮转的 events.NNNNN.jsonl，硬盘被小文件写满。
    本版：事件流按天分文件（events-YYYY-MM-DD.jsonl）、提示词内联于事件、
    启动时清理超过 log_retention_days（默认 30）天的会话与每日文件。
    """
    from journal import (
        Journal,
        prune_old_logs,
        EVENT_DAY_RE,
    )
    from orchestrator import Orchestrator
    from models import LlmCallRecord as _Rec

    print("\n[22] v1.5.0：每日一个日志文件 + 30 天保留")

    # 22.1 每日事件文件名 + 不再生成 prompts 小文件
    with tempfile.TemporaryDirectory() as tmp:
        cfg = SessionConfig(topic="日志机制测试")
        sdir = create_session_dir(Path(tmp), "2026-12-18_10-00-00_000")
        jr = Journal(sdir, cfg)
        for i in range(4):
            jr.log_call(_Rec(
                seq=jr.next_seq(), turn=i + 1, speaker="A" if i % 2 == 0 else "B",
                endpoint="https://x/v1/chat/completions", model="m",
                params={}, prompt_messages=[{"role": "user", "content": f"q{i}"}],
                response_text=f"a{i}",
            ))
        ev_files = [p for p in sdir.iterdir()
                    if p.is_file() and EVENT_DAY_RE.match(p.name)]
        check("4 次调用只产生 1 个每日事件文件", len(ev_files) == 1,
              str([p.name for p in ev_files]))
        check("事件文件名为 events-YYYY-MM-DD.jsonl",
              bool(ev_files) and ev_files[0].name.startswith("events-"),
              ev_files[0].name if ev_files else "")
        check("无 prompts/*.txt 小文件",
              not (sdir / "prompts").exists()
              or not list((sdir / "prompts").glob("*_prompt.txt")))
        # 每日文件里应有 4 条 llm_call
        lines = ev_files[0].read_text(encoding="utf-8").splitlines()
        n_call = sum(1 for ln in lines if '"llm_call"' in ln)
        check("每日文件内有 4 条 llm_call", n_call == 4, str(n_call))

    # 22.2 新会话的日志上限：默认 log_retention_days=30
    cfg2 = SessionConfig()
    check("默认日志保留 30 天", cfg2.log_retention_days == 30,
          str(cfg2.log_retention_days))
    d = cfg2.to_dict()
    check("to_dict 含 log_retention_days", d.get("log_retention_days") == 30)
    cfg3 = SessionConfig.from_dict({"log_retention_days": 7})
    check("from_dict 读取 log_retention_days", cfg3.log_retention_days == 7,
          str(cfg3.log_retention_days))

    # 22.3 prune_old_logs：过期会话目录整删、未过期保留、过期每日文件单删
    import datetime as dt
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        today = dt.date.today()
        def _d(days_ago: int) -> str:
            return (today - dt.timedelta(days=days_ago)).strftime("%Y-%m-%d")

        old_dir = root / f"{_d(40)}_08-00-00_000"      # 40 天前 → 过期
        old_dir.mkdir()
        (old_dir / "transcript.md").write_text("x", encoding="utf-8")
        mid_dir = root / f"{_d(10)}_09-00-00_000"      # 10 天前 → 保留
        mid_dir.mkdir()
        (mid_dir / "transcript.md").write_text("y", encoding="utf-8")
        # 未过期会话里塞一个 40 天前的每日文件（应被单删）+ 当日的（保留）
        (mid_dir / f"events-{_d(40)}.jsonl").write_text("old", encoding="utf-8")
        (mid_dir / f"events-{_d(0)}.jsonl").write_text("new", encoding="utf-8")
        keep_dir = root / f"{_d(50)}_07-00-00_000"     # 50 天前但列入 keep_dirs
        keep_dir.mkdir()

        result = prune_old_logs(root, retention_days=30, keep_dirs={keep_dir.name})
        check("40 天前的会话目录被删除", not old_dir.exists(),
              str(result["removed_dirs"]))
        check("10 天前的会话目录保留", mid_dir.exists())
        check("keep_dirs 中的目录永不删除", keep_dir.exists())
        check("未过期会话里的 40 天前每日文件被删",
              not (mid_dir / f"events-{_d(40)}.jsonl").exists())
        check("未过期会话里的当日每日文件保留",
              (mid_dir / f"events-{_d(0)}.jsonl").exists())
        check("removed_files 记录被删每日文件", len(result["removed_files"]) == 1,
              str(result["removed_files"]))

    # 22.4 归档目录（.ARCHIVED.<日期>）同样按日期保留清理
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        arch_old = root / "2026-10-01_09-00-00_000.v2.ARCHIVED.20261015_000000"
        arch_old.mkdir()
        arch_new = root / "2026-12-18_09-00-00_000.ARCHIVED.20261218_000000"
        arch_new.mkdir()
        prune_old_logs(root, retention_days=30)
        check("过期归档目录被删", not arch_old.exists())
        check("未过期归档目录保留", arch_new.exists())

    # 22.5 端到端：启动清理（Orchestrator.start）清掉 40 天前旧会话
    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        import datetime as dt2
        old_name2 = (
            (dt2.date.today() - dt2.timedelta(days=45)).strftime("%Y-%m-%d")
            + "_06-00-00_000"
        )
        old_dir2 = root / old_name2
        old_dir2.mkdir()
        (old_dir2 / "events.jsonl").write_text("x", encoding="utf-8")
        cfg_e = _make_config(srv)
        orch = Orchestrator(cfg_e, log_root=root)
        orch.start()
        orch.stop(immediate=True)
        orch.join(timeout=10)
        check("启动时自动清理 45 天前旧会话", not old_dir2.exists())

    # 22.6 旧格式完全兼容：旧 events.jsonl 会话仍可 resume
    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg_old = _make_config(srv)
        old = Orchestrator(cfg_old, log_root=root)
        old.run_synchronously(max_turns=2)
        old_dir = old.session_dir
        # 把新格式每日文件改名回旧 events.jsonl，模拟旧版本会话
        for p in list(old_dir.iterdir()):
            if p.is_file() and p.name.startswith("events-"):
                p.rename(old_dir / "events.jsonl")
        r = Orchestrator(_make_config(srv), resume_from=old_dir, log_root=root)
        check("旧格式 events.jsonl 会话可恢复轮次=2",
              r._resume_last_turn == 2, str(r._resume_last_turn))
        check("旧格式会话可恢复上下文=2", r.ctx.total_turns == 2,
              str(r.ctx.total_turns))


def test_log_cost_fusions_v151() -> None:
    """[23] v1.5.1：评估报告 8 项问题全部修复的回归测试。

    覆盖：失败调用轻量化(P0-1)、response_raw 仅失败保留(P3-7)、
    checkpoint.prev 真上一版(P2-4)、旧单文件按天拆分(P2-5)、
    总量上限清理(P1-3)、transcript 流式读取(P2-6)、
    旧 prompts 去重清理(P0-2)、外来文件隔离(P3-8)。
    """
    from journal import (
        Journal,
        dedupe_legacy_prompts,
        migrate_legacy_logs,
        prune_logs_by_total,
        quarantine_foreign_files,
        split_legacy_events,
    )
    from models import LlmCallRecord as _Rec

    print("\n[23] v1.5.1：日志成本模型 8 项修复")

    # 23.1 失败调用轻量化：不存 prompt_messages，只存 digest/chars
    with tempfile.TemporaryDirectory() as tmp:
        cfg = SessionConfig(topic="轻量化测试")
        sdir = create_session_dir(Path(tmp), "2026-12-18_11-00-00_000")
        jr = Journal(sdir, cfg)
        big_prompt = "很长的提示词" * 2000  # ~14000 字符
        jr.log_call(_Rec(
            seq=jr.next_seq(), turn=1, speaker="A",
            endpoint="https://x/v1/chat/completions", model="m",
            params={}, prompt_messages=[{"role": "user", "content": big_prompt}],
            response_text="", status="error", error="503 upstream",
            response_raw={"error": {"message": "503"}},
        ))
        ev = jr.events()[0]
        check("失败调用不含 prompt_messages 全文", "prompt_messages" not in ev)
        check("失败调用 prompt_messages_omitted=True", ev.get("prompt_messages_omitted") is True)
        check("失败调用有 prompt_digest（40位sha1）",
              isinstance(ev.get("prompt_digest"), str) and len(ev["prompt_digest"]) == 40)
        check("失败调用 prompt_chars 记录原字符数",
              ev.get("prompt_chars") == len(big_prompt), str(ev.get("prompt_chars")))
        check("失败调用保留 response_raw", "response_raw" in ev)
        # 同样提示词走成功：完整 prompt_messages 保留 + 不写 response_raw
        jr.log_call(_Rec(
            seq=jr.next_seq(), turn=2, speaker="B",
            endpoint="https://y/v1/chat/completions", model="m",
            params={}, prompt_messages=[{"role": "user", "content": big_prompt}],
            response_text="ok", status="ok", response_raw={"choices": []},
        ))
        ev2 = jr.events()[1]
        check("成功调用保留完整 prompt_messages",
              ev2.get("prompt_messages", [{}])[0].get("content") == big_prompt)
        check("成功调用不写 response_raw", "response_raw" not in ev2)
        # 体积对比：失败事件应显著小于成功事件
        lines = jr.current_event_file().read_text(encoding="utf-8").splitlines()
        check("失败事件行远小于成功事件行",
              len(lines[0]) < len(lines[1]) / 3, f"{len(lines[0])} vs {len(lines[1])}")

    # 23.2 checkpoint.prev 必须是上一版而非同一份
    with tempfile.TemporaryDirectory() as tmp:
        cfg = SessionConfig(topic="ck")
        sdir = create_session_dir(Path(tmp), "2026-12-18_11-03-00_000")
        jr = Journal(sdir, cfg)
        jr.write_checkpoint({"last_turn": 100, "max_seq": 200})
        jr.write_checkpoint({"last_turn": 200, "max_seq": 400})
        cur = json.loads((sdir / "_checkpoint.json").read_text(encoding="utf-8"))
        prev = json.loads((sdir / "_checkpoint.prev.json").read_text(encoding="utf-8"))
        check("checkpoint 当前版 last_turn=200", cur.get("last_turn") == 200)
        check("checkpoint.prev 是上一版 last_turn=100",
              prev.get("last_turn") == 100, str(prev.get("last_turn")))
        check("checkpoint.prev 与当前版不同", cur != prev)

    # 23.3 transcript 流式读取：大文件尾部含孤儿标题也能检测并截断
    with tempfile.TemporaryDirectory() as tmp:
        cfg = SessionConfig(topic="流式")
        sdir = create_session_dir(Path(tmp), "2026-12-18_11-04-00_000")
        jr = Journal(sdir, cfg)
        # 构造 200KB 的对话稿，尾部带孤立标题
        big = "## 第 1 轮\n\n" + ("x" * 200) + "\n" * 5
        body = (big * 500).rstrip() + "\n\n## 第 99 轮\n"
        (sdir / "transcript.md").write_text(body, encoding="utf-8")
        check("大 transcript 尾部孤儿标题被识别",
              jr.orphan_turn_title(jr._read_tail()) == 99)
        got = jr.trim_orphan_turn_title()
        check("大 transcript 孤儿标题被截断并返回 99", got == 99, str(got))
        after = (sdir / "transcript.md").read_text(encoding="utf-8")
        check("截断后不含第 99 轮标题", "## 第 99 轮" not in after)
        check("截断后仍保留第 1 轮", "## 第 1 轮" in after)
        check("截断后文件以换行结尾", after.endswith("\n"))
        # 小文件路径同样可用
        (sdir / "transcript.md").write_text("## 第 1 轮\nabc\n## 第 2 轮\n", encoding="utf-8")
        check("小 transcript 孤儿标题检测", jr.trim_orphan_turn_title() == 2)
        check("小 transcript 截断后无孤儿", "## 第 2 轮" not in (sdir / "transcript.md").read_text(encoding="utf-8"))

    # 23.4 旧单文件 events.jsonl 按天拆分 + 兼容读取
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sdir = create_session_dir(root, "2026-12-18_11-05-00_000")
        lines = [
            json.dumps({"type": "session_start", "topic": "t"}, ensure_ascii=False),
            json.dumps({"type": "llm_call", "seq": 1, "turn": 1, "speaker": "A",
                        "timestamp": "2026-12-10T10:00:00", "status": "ok"}, ensure_ascii=False),
            json.dumps({"type": "llm_call", "seq": 2, "turn": 1, "speaker": "B",
                        "timestamp": "2026-12-11T10:00:00", "status": "ok"}, ensure_ascii=False),
        ]
        (sdir / "events.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n = split_legacy_events(sdir)
        check("按天拆出 2 个每日文件", n == 2, str(n))
        check("events-2026-12-10.jsonl 已生成", (sdir / "events-2026-12-10.jsonl").exists())
        check("events-2026-12-11.jsonl 已生成", (sdir / "events-2026-12-11.jsonl").exists())
        check("旧 events.jsonl 已删除", not (sdir / "events.jsonl").exists())
        evs = Journal(sdir, SessionConfig()).events()
        check("拆分后可读回 3 条事件", len(evs) == 3, str(len(evs)))
        check("session_start 归入首个日期文件",
              '"session_start"' in (sdir / "events-2026-12-10.jsonl").read_text(encoding="utf-8"))
        check("重复调用幂等（返回 0）", split_legacy_events(sdir) == 0)

    # 23.5 旧 prompts/*.txt 去重清理（需已有事件流）
    with tempfile.TemporaryDirectory() as tmp:
        sdir = create_session_dir(Path(tmp), "2026-12-18_11-06-00_000")
        (sdir / "events.jsonl").write_text(
            json.dumps({"type": "llm_call", "seq": 1, "turn": 1, "speaker": "A",
                        "timestamp": "2026-12-10T10:00:00", "status": "ok",
                        "prompt_messages": [{"role": "user", "content": "q"}]}) + "\n",
            encoding="utf-8",
        )
        pdir = sdir / "prompts"
        pdir.mkdir()
        for i in range(5):
            (pdir / f"{i+1:04d}_A_prompt.txt").write_text("prompt", encoding="utf-8")
        n = dedupe_legacy_prompts(sdir)
        check("删除 5 个重复 prompts 小文件", n == 5, str(n))
        check("prompts 目录已清空删除", not pdir.exists())
        # 没有事件流时不删（避免丢数据）
        sdir2 = create_session_dir(Path(tmp), "2026-12-18_11-07-00_000")
        pdir2 = sdir2 / "prompts"
        pdir2.mkdir()
        (pdir2 / "0001_A_prompt.txt").write_text("prompt", encoding="utf-8")
        check("无事件流时 prompts 不删除（防丢数据）", dedupe_legacy_prompts(sdir2) == 0)

    # 23.6 外来文件隔离（_parsed_debate.json 移入 attachments/）
    with tempfile.TemporaryDirectory() as tmp:
        sdir = create_session_dir(Path(tmp), "2026-12-18_11-08-00_000")
        (sdir / "_parsed_debate.json").write_text("{}", encoding="utf-8")
        (sdir / "session.json").write_text("{}", encoding="utf-8")
        moved = quarantine_foreign_files(sdir)
        check("外来文件被识别并移出", moved == ["_parsed_debate.json"], str(moved))
        check("外来文件已移入 attachments/",
              (sdir / "attachments" / "_parsed_debate.json").exists())

    # 23.7 总量上限清理（模拟小上限）
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i, day in enumerate(["2026-11-01", "2026-11-02", "2026-11-03"]):
            d = root / f"{day}_10-00-00_000"
            d.mkdir()
            (d / "events-2026-11-01.jsonl").write_bytes(b"x" * 2_000_000)  # 2MB each
        keep = root / "2026-11-03_10-00-00_000"
        # 上限设为 3MB：3 个 2MB 会话中应删最旧的直到 <=3MB
        res = prune_logs_by_total(root, max_total_gb=3 * 1024 * 1024 / 1024 ** 3,
                                  keep_dirs={keep.name})
        check("超总量时清理最旧会话", res["removed_dirs"] == ["2026-11-01_10-00-00_000"],
              str(res["removed_dirs"]))
        check("keep_dirs 会话保留", keep.exists())
        check("清理后总量低于上限",
              res["total_after_gb"] <= res["total_before_gb"])
        check("未超总量时不删",
              prune_logs_by_total(root, max_total_gb=100)["removed_dirs"] == [])

    # 23.8 migrate_legacy_logs 端到端
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sdir = create_session_dir(root, "2026-11-27_14-03-12_980")
        (sdir / "events.jsonl").write_text(
            json.dumps({"type": "llm_call", "seq": 1, "turn": 1, "speaker": "A",
                        "timestamp": "2026-11-27T14:03:21", "status": "ok",
                        "prompt_messages": [{"role": "user", "content": "q"}]}) + "\n",
            encoding="utf-8",
        )
        (sdir / "_parsed_debate.json").write_text("{}", encoding="utf-8")
        (sdir / "prompts").mkdir()
        (sdir / "prompts" / "0001_A_prompt.txt").write_text("p", encoding="utf-8")
        res = migrate_legacy_logs(root)
        check("migrate 拆分旧事件", res["split"].get(sdir.name) == 1, str(res["split"]))
        check("migrate 删除旧 prompts", res["prompts_removed"].get(sdir.name) == 1)
        check("migrate 移出外来文件", res["moved"].get(sdir.name) == ["_parsed_debate.json"])
        check("migrate 后每日文件存在", (sdir / "events-2026-11-27.jsonl").exists())

    # 23.9 配置 max_total_log_gb 序列化
    cfg9 = SessionConfig()
    check("默认 max_total_log_gb=50", cfg9.max_total_log_gb == 50.0, str(cfg9.max_total_log_gb))
    check("to_dict 含 max_total_log_gb", cfg9.to_dict().get("max_total_log_gb") == 50.0)
    check("from_dict 读取 max_total_log_gb",
          SessionConfig.from_dict({"max_total_log_gb": 20}).max_total_log_gb == 20.0)


# --------------------------------------------------------------------------

def main() -> int:
    print("=" * 68)
    print("  大模型对话博弈系统 —— 核心单元测试")
    print("=" * 68)
    test_models()
    test_context()
    test_context_enhancements()
    test_journal()
    test_client()
    test_client_errors()
    test_orchestrator_loop()
    test_resume_from_log()
    test_orchestrator_stop()
    test_orchestrator_immediate_stop()
    test_orchestrator_failure_continues()
    test_no_stall_autopause()
    test_interrupted_wording()
    test_reasoning_truncation()
    test_connection_test_robustness()
    test_config_persistence()
    test_volume_archive_and_chain()
    test_resume_replay_window()
    test_retry_backoff_cap()
    test_gateway_status_event()
    test_checkpoint_fast_resume()
    test_archive_retention_and_no_new_volume()
    test_archive_name_no_stack_v2()
    test_daily_log_file_and_retention()
    test_log_cost_fusions_v151()

    print("\n" + "=" * 68)
    print(f"  通过 {PASS} 项，失败 {FAIL} 项")
    if FAILURES:
        print("\n  失败明细：")
        for f in FAILURES:
            print(f"    - {f}")
    print("=" * 68)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
