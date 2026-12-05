"""验证 GUI 是否正确加载了 Web API 配置，并检查界面渲染。

用离屏方式实例化 MainWindow，检查其从 config.json 读到的配置，
并驱动一小段真实对话验证链路。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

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


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    from gui import STATS_STYLE, STYLE, MainWindow
    app.setStyleSheet(STYLE + STATS_STYLE)

    print("=" * 70)
    print("  GUI 配置加载验证（指向 MobileWork Web API）")
    print("=" * 70)

    win = MainWindow()
    # 不要在验证过程中改写用户的 config.json
    win.autosave_on_start = False
    win.resize(1440, 940)
    win.show()
    app.processEvents()

    print("\n[1] 界面是否加载了 Web API 配置")
    base_a = win.panel_a.base_url.text()
    base_b = win.panel_b.base_url.text()
    model_a = win.panel_a.model.currentText()
    model_b = win.panel_b.model.currentText()
    print(f"  A 地址：{base_a}")
    print(f"  B 地址：{base_b}")
    print(f"  A 模型：{model_a}")
    print(f"  B 模型：{model_b}")

    check("A 指向 Web API 8788", "8788" in base_a, base_a)
    check("B 指向 Web API 8788", "8788" in base_b, base_b)
    check("A 模型为 auto", model_a == "auto", model_a)
    check("B 模型为 auto", model_b == "auto", model_b)
    check("辩题已加载", len(win.topic.toPlainText().strip()) > 0,
          win.topic.toPlainText()[:40])
    check("A max_tokens 充裕（>=4096）", win.panel_a.max_tokens.value() >= 4096,
          str(win.panel_a.max_tokens.value()))

    print("\n[2] 连接测试（真实调用 Web API）")
    res = None
    from llm_client import LlmClient
    cfg = win.collect_config()
    res = LlmClient(cfg.speaker_a).test_connection(timeout=120)
    check("A 连接测试通过", res.ok, res.error)
    if res.ok:
        print(f"  回复：{(res.text or '').strip()[:60]}")
        print(f"  耗时：{res.latency_ms} ms")

    print("\n[3] 界面启动真实对话（3 轮）")
    win._on_start()
    check("编排器已创建", win.orchestrator is not None)

    deadline = time.time() + 180
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.2)
        if win.orchestrator.ctx.total_turns >= 3:
            break
    app.processEvents()

    turns = win.orchestrator.ctx.total_turns
    check("产生了 3 轮真实对话", turns >= 3, str(turns))

    win._on_stop()
    # 优雅停止需等当前回答完成。真实模型单次响应可达 20-40 秒，
    # 因此这里等待时间必须足够长，否则会误判为"停止失败"。
    # GUI 内部的 4 秒兜底会自动升级为立即停止，这里给足余量。
    win.orchestrator.join(timeout=90)
    app.processEvents()

    check("停止后状态为已停止",
          win.card_status.value.text() == "已停止", win.card_status.value.text())
    check("轮次统计已更新", int(win.card_turns.value.text()) >= 3,
          win.card_turns.value.text())
    check("合计 tokens 已更新",
          win.card_total_tokens.value.text() not in ("", "0"),
          win.card_total_tokens.value.text())

    text = win.transcript.toPlainText()
    check("对话区显示了内容", len(text) > 0)
    check("对话区含提问方", "提问方 A" in text)
    check("对话区含回答方", "回答方 B" in text)

    print("\n  统计条：")
    for cap, card in (("状态", win.card_status), ("时长", win.card_elapsed),
                      ("轮次", win.card_turns), ("A tokens", win.card_a_tokens),
                      ("B tokens", win.card_b_tokens),
                      ("合计", win.card_total_tokens)):
        print(f"    {cap}: {card.value.text()}")

    print("\n[4] 渲染像素检查")
    pix = win.grab()
    img = pix.toImage()
    w, h = img.width(), img.height()
    check("渲染尺寸正常", w > 0 and h > 0, f"{w}x{h}")
    colored = 0
    total = 0
    for y in range(0, h, 6):
        for x in range(0, w, 6):
            c = img.pixelColor(x, y)
            total += 1
            if (c.red(), c.green(), c.blue()) != (255, 255, 255):
                colored += 1
    ratio = colored / max(1, total)
    print(f"  非纯白像素占比：{ratio:.1%}")
    check("界面非空白", ratio > 0.15, f"{ratio:.1%}")
    pix.save(str(ROOT / "_final_render.png"))

    print("\n  日志目录：" + str(win.orchestrator.session_dir))

    print("\n" + "=" * 70)
    print(f"  通过 {PASS} 项，失败 {FAIL} 项")
    if FAILURES:
        print("\n  失败明细：")
        for f in FAILURES:
            print(f"    - {f}")
    print("=" * 70)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
