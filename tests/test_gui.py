"""GUI 冒烟测试：不依赖人眼，程序化验证界面逻辑与端到端链路。

做法：
1. 用 QT_QPA_PLATFORM=offscreen 实例化真实 MainWindow；
2. 断言关键控件齐备、配置能正确收集、校验逻辑生效；
3. 把真实 Orchestrator 接到界面事件回调上，验证事件流能正确渲染到对话区；
4. 用 Mock 服务驱动，全程离线。

这比截图更可靠：截图只能看静态外观，本测试能验证数据是否真的到达界面。
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

# 必须先设置离屏平台，再导入 PySide6 控件
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

from models import RunState, Speaker, StopMode  # noqa: E402
from tests.mock_llm import MockServer  # noqa: E402

PASS = 0
FAIL = 0
FAILURES: list[str] = []
#: 测试前的 config.json 内容快照，用于防污染校验
_CONFIG_SNAPSHOT: str | None = None


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name} :: {detail}")
        print(f"  [FAIL] {name}  {detail}")


def main() -> int:
    print("=" * 68)
    print("  GUI 冒烟测试（离屏渲染 + 端到端事件流）")
    print("=" * 68)

    app = QApplication.instance() or QApplication(sys.argv)

    # 记录测试前的 config.json，用于末尾的防污染校验
    import config as cfgmod
    global _CONFIG_SNAPSHOT
    _CONFIG_SNAPSHOT = (
        cfgmod.CONFIG_PATH.read_text(encoding="utf-8")
        if cfgmod.CONFIG_PATH.exists() else None
    )

    from gui import STYLE, STATS_STYLE, MainWindow
    app.setStyleSheet(STYLE + STATS_STYLE)

    print("\n[1] 窗口与控件构建")
    win = MainWindow()
    # 关键：关闭自动保存，避免测试污染用户真实的 config.json
    win.autosave_on_start = False
    check("主窗口创建成功", win is not None)
    check("标题正确", "对话博弈" in win.windowTitle(), win.windowTitle())
    check("统计卡片齐备：状态", win.card_status.value.text() != "")
    check("统计卡片齐备：时长", win.card_elapsed.value.text() != "")
    check("统计卡片齐备：轮次", win.card_turns.value.text() != "")
    check("统计卡片齐备：A tokens", win.card_a_tokens.value.text() != "")
    check("统计卡片齐备：B tokens", win.card_b_tokens.value.text() != "")
    check("统计卡片齐备：合计 tokens", win.card_total_tokens.value.text() != "")
    check("对话展示区存在", win.transcript is not None)
    check("配置标签页有 2 页", win.tabs.count() == 2, str(win.tabs.count()))
    check("初始状态为空闲", win.card_status.value.text() == RunState.IDLE.label,
          win.card_status.value.text())
    check("初始时停止按钮禁用", not win.btn_stop.isEnabled())
    check("初始时暂停按钮禁用", not win.btn_pause.isEnabled())
    check("初始时开始按钮可用", win.btn_start.isEnabled())
    check("A 面板有「刷新模型」按钮", hasattr(win.panel_a, "btn_refresh_models"),
          "btn_refresh_models")
    check("B 面板有「刷新模型」按钮", hasattr(win.panel_b, "btn_refresh_models"))
    check("A 面板模型框可编辑（支持手输）", win.panel_a.model.isEditable())
    check("B 面板模型框可编辑", win.panel_b.model.isEditable())
    check("A 面板模型下拉可回读当前配置值",
          win.panel_a.model.currentText() != "",
          win.panel_a.model.currentText())

    print("\n[2] 配置收集与校验")
    win.panel_a.base_url.setText("")
    win.panel_a.model.setCurrentText("")
    err = win._validate(win.collect_config())
    check("缺接口地址时校验拦截", "接口地址" in err, err)

    win.topic.setPlainText("")
    win.panel_a.base_url.setText("http://127.0.0.1:9/v1")
    win.panel_a.model.setCurrentText("m")
    win.panel_b.base_url.setText("http://127.0.0.1:9/v1")
    win.panel_b.model.setCurrentText("m")
    err = win._validate(win.collect_config())
    check("缺辩题时校验拦截", "辩题" in err, err)

    win.topic.setPlainText("AI 是否应具备法律人格")
    err = win._validate(win.collect_config())
    check("填写完整时校验通过", err == "", err)

    cfg = win.collect_config()
    check("辩题被正确收集", cfg.topic == "AI 是否应具备法律人格", cfg.topic)
    check("窗口轮数被收集", cfg.window_turns == win.window_turns.value())
    check("停止模式被收集", cfg.stop_mode in (StopMode.GRACEFUL, StopMode.IMMEDIATE))
    check("A 配置被收集", cfg.speaker_a.base_url == "http://127.0.0.1:9/v1",
          cfg.speaker_a.base_url)
    check("A 系统提示词字段独立", isinstance(cfg.speaker_a.system_prompt, str))

    print("\n[3] 复制配置功能")
    win.panel_a.api_key.setText("sk-aaaaaaaaaaaa")
    win.panel_a.system_prompt.setPlainText("我是提问方")
    win.panel_b.system_prompt.setPlainText("我是回答方")
    win._on_copy_a_to_b()
    cfg2 = win.collect_config()
    check("A 的地址复制到 B", cfg2.speaker_b.base_url == cfg2.speaker_a.base_url)
    check("A 的密钥复制到 B", cfg2.speaker_b.api_key == "sk-aaaaaaaaaaaa")
    check("B 的系统提示词保持不变", cfg2.speaker_b.system_prompt == "我是回答方",
          cfg2.speaker_b.system_prompt)

    print("\n[4] 端到端：真实按钮链路（开始 → 自动对话 → 停止）")
    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        srv.state.tag = "A侧"
        # 让日志落到临时目录，避免污染项目 logs/
        import orchestrator as orch_mod
        original_log_dir = orch_mod.LOG_DIR
        orch_mod.LOG_DIR = Path(tmp)

        win.panel_a.base_url.setText(srv.base_url)
        win.panel_a.model.setCurrentText("mock-a")
        win.panel_a.api_key.setText("sk-aaaaaaaaaaaa")
        win.panel_b.base_url.setText(srv.base_url)
        win.panel_b.model.setCurrentText("mock-b")
        win.topic.setPlainText("测试辩题：自动化验证")
        win.window_turns.setValue(3)

        # 刷新模型：mock 端点返回 mock-model，应填充下拉列表且保留手工值
        win.panel_a.model.setCurrentText("manual-custom")
        win._on_refresh_models(Speaker.A)
        # 刷新是 QTimer 异步执行，等待完成
        deadline = time.time() + 3
        while time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
            if win.panel_a.btn_refresh_models.isEnabled() \
                    and "正在" not in win.panel_a.model_list_result.text():
                break
        items = [win.panel_a.model.itemText(i)
                 for i in range(win.panel_a.model.count())]
        check("刷新后下拉含 mock-model", "mock-model" in items, str(items))
        check("刷新后保留手工输入的模型名",
              win.panel_a.model.currentText() == "manual-custom",
              win.panel_a.model.currentText())
        check("刷新后结果提示为成功", "共 " in win.panel_a.model_list_result.text(),
              win.panel_a.model_list_result.text())
        check("刷新完成后按钮恢复可用", win.panel_a.btn_refresh_models.isEnabled())

        # 未填地址时刷新被拦截
        win.panel_b.base_url.setText("")
        win._on_refresh_models(Speaker.B)
        app.processEvents()
        check("未填地址刷新被拦截", "请先填写接口地址"
              in win.panel_b.model_list_result.text(),
              win.panel_b.model_list_result.text())
        win.panel_b.base_url.setText(srv.base_url)

        # 走真实入口：点击"开始对话"
        win._on_start()
        check("开始后编排器已创建", win.orchestrator is not None)
        check("开始后状态为运行中",
              win.orchestrator.state is RunState.RUNNING,
              win.orchestrator.state.value)
        check("辩题标签已更新", "测试辩题" in win.lbl_topic_show.text(),
              win.lbl_topic_show.text())

        # 让它自然跑一会儿，产生若干轮
        deadline = time.time() + 12
        while time.time() < deadline:
            app.processEvents()
            time.sleep(0.1)
            if win.orchestrator.ctx.total_turns >= 3:
                break
        app.processEvents()

        produced = win.orchestrator.ctx.total_turns
        check("自动对话产生了多轮", produced >= 3, str(produced))

        transcript_text = win.transcript.toPlainText()
        check("对话区显示了内容", len(transcript_text) > 0, str(len(transcript_text)))
        check("对话区出现提问方", "提问方 A" in transcript_text)
        check("对话区出现回答方", "回答方 B" in transcript_text)
        check("对话区显示轮次", "第 1 轮" in transcript_text,
              transcript_text[:200])
        check("对话区消息带日期时间戳", re.search(r"第 1 轮 · \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", transcript_text) is not None,
              transcript_text[:300])
        check("对话区显示辩题", "测试辩题" in win.lbl_topic_show.text(),
              win.lbl_topic_show.text())

        # 统计条应已刷新
        check("轮次统计已更新", int(win.card_turns.value.text()) >= 3,
              win.card_turns.value.text())
        check("时长统计在走", win.card_elapsed.value.text() not in ("", "-"),
              win.card_elapsed.value.text())
        check("A tokens 已更新", win.card_a_tokens.value.text() not in ("", "0"),
              win.card_a_tokens.value.text())
        check("B tokens 已更新", win.card_b_tokens.value.text() not in ("", "0"),
              win.card_b_tokens.value.text())
        check("合计 tokens 已更新",
              win.card_total_tokens.value.text() not in ("", "0"),
              win.card_total_tokens.value.text())

        # 运行时按钮态（主按钮变「暂停」且可用）
        orch = win.orchestrator
        check("运行时主按钮变「暂停」", win.btn_start.text() == "暂停",
              win.btn_start.text())
        check("运行时主按钮可用", win.btn_start.isEnabled())
        check("运行时停止按钮可用", win.btn_stop.isEnabled())
        check("运行时暂停按钮可用", win.btn_pause.isEnabled())
        # 点击主按钮（运行中）→ 暂停
        win.btn_start.click()
        app.processEvents()
        check("点击后状态为 PAUSED", orch.state is RunState.PAUSED,
              orch.state.value if orch else "?")
        check("暂停后主按钮变「继续」", win.btn_start.text() == "继续",
              win.btn_start.text())
        # 再点 → 继续
        win.btn_start.click()
        app.processEvents()
        check("再次点击后回到 RUNNING", orch.state is RunState.RUNNING,
              orch.state.value)

        # 走真实入口：点击"停止对话"
        t0 = time.time()
        win._on_stop()
        converged = orch.join(timeout=10)
        app.processEvents()
        check("停止后线程收敛", converged)
        check("停止响应及时（<=10s）", (time.time() - t0) <= 10,
              f"{time.time() - t0:.2f}s")
        check("停止后状态为 STOPPED", orch.state is RunState.STOPPED,
              orch.state.value)
        check("停止后开始按钮恢复", win.btn_start.isEnabled())
        check("停止后停止按钮禁用", not win.btn_stop.isEnabled())

        # 日志确实落盘，且含完整提示词。
        # v1.5.0：完整提示词内联于每日事件文件（events-YYYY-MM-DD.jsonl），
        # 不再为每次调用生成 prompts/*.txt 小文件。
        call_events = [e for e in orch.journal.events()
                       if e.get("type") == "llm_call"]
        snap = orch.stats.snapshot()
        check("调用次数等于双方调用之和",
              len(call_events) == orch.stats.a.calls + orch.stats.b.calls,
              f"事件 {len(call_events)}，"
              f"A {orch.stats.a.calls} + B {orch.stats.b.calls}")
        check("每次调用都有完整提示词留痕",
              len(call_events) > 0
              and all(e.get("prompt_messages") for e in call_events))
        day_files = [p for p in orch.session_dir.iterdir()
                     if p.is_file() and p.name.startswith("events-")]
        check("当日事件文件仅 1 个", len(day_files) == 1,
              str([p.name for p in day_files]))
        check("不再生成 prompts 小文件",
              not (orch.session_dir / "prompts").exists()
              or not list((orch.session_dir / "prompts").glob("*_prompt.txt")))
        sample = json.dumps(call_events[0].get("prompt_messages"), ensure_ascii=False) \
            if call_events else ""
        check("提示词含 system 段", "system" in sample)
        check("提示词含 user 段", "user" in sample)
        raw = day_files[0].read_text(encoding="utf-8") if day_files else ""
        check("事件流无明文密钥", "sk-aaaaaaaaaaaa" not in raw)

        # 每个调用事件都带完整提示词
        check("每个调用事件都含完整提示词",
              all(e.get("prompt_messages") for e in call_events))

        # ---- 导出功能（在同一作用域内，目录尚未清理）----
        print("\n[5] 导出功能")
        out = Path(tmp) / "export.md"
        orch.journal.export_transcript(out)
        check("导出对话稿成功", out.exists() and out.stat().st_size > 0)
        check("导出内容含对话", "提问方" in out.read_text(encoding="utf-8"))

        events_out = Path(tmp) / "export.jsonl"
        orch.journal.export_events(events_out)
        check("导出事件流成功", events_out.exists() and events_out.stat().st_size > 0)

        orch_mod.LOG_DIR = original_log_dir

    print("\n[6] 清空显示")
    win._on_clear()
    check("清空后对话区为空", win.transcript.toPlainText().strip() == "",
          win.transcript.toPlainText()[:60])

    print("\n[7] 防污染护栏：测试不得改写用户 config.json")
    import config as cfgmod
    # test_gui 已关闭自动保存，因此 config.json 的内容应与测试前一致。
    # 这里做一次显式校验，防止将来有人重新打开自动保存导致回归。
    before = _CONFIG_SNAPSHOT
    if cfgmod.CONFIG_PATH.exists():
        after = cfgmod.CONFIG_PATH.read_text(encoding="utf-8")
    else:
        after = None
    check("config.json 未被测试改写", before == after,
          "测试修改了用户配置文件！")
    if before != after:
        print("    测试前长度:", len(before) if before else 0)
        print("    测试后长度:", len(after) if after else 0)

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
