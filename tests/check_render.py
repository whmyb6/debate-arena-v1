"""界面渲染检查：用 Qt 自身渲染主窗口并做像素级分析。

目的：客观判断界面是否存在空白区域 / 渲染异常，
不依赖视觉模型，也不依赖人眼。

做法：
1. 离屏实例化真实 MainWindow；
2. 填入配置并驱动若干轮真实对话（Mock 上游）；
3. grab() 得到实际渲染像素；
4. 统计非背景像素占比、各区域色彩分布，判断是否有大片空白。
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.mock_llm import MockServer  # noqa: E402


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    from gui import STATS_STYLE, STYLE, MainWindow
    app.setStyleSheet(STYLE + STATS_STYLE)

    # ---- 防污染护栏：记录测试前的 config.json 快照，末尾比对 ----
    import config as cfgmod
    cfg_snapshot = (
        cfgmod.CONFIG_PATH.read_text(encoding="utf-8")
        if cfgmod.CONFIG_PATH.exists()
        else None
    )

    win = MainWindow()
    # 防污染护栏：渲染检查会向表单填入 mock 配置并触发 _on_start()，
    # 必须关闭自动保存，否则会覆盖用户真实的 config.json。
    win.autosave_on_start = False
    win.resize(1440, 940)
    win.show()
    app.processEvents()

    print("=" * 68)
    print("  界面渲染检查（离屏 + 像素分析）")
    print("=" * 68)

    # ---- 空白状态渲染 ----
    pix = win.grab()
    img = pix.toImage()
    w, h = img.width(), img.height()
    print(f"\n[1] 初始渲染尺寸：{w} x {h}")
    assert w > 0 and h > 0, "渲染尺寸异常"

    # 采样统计
    def analyze(image, label: str) -> None:
        counter: Counter = Counter()
        step = 4  # 采样步长，加速
        total = 0
        for y in range(0, image.height(), step):
            for x in range(0, image.width(), step):
                c = image.pixelColor(x, y)
                counter[(c.red(), c.green(), c.blue())] += 1
                total += 1
        bg = counter.most_common(1)[0]
        bg_ratio = bg[1] / total
        distinct = len(counter)
        print(f"    {label}：主色 {bg[0]} 占比 {bg_ratio:.1%}，"
              f"不同颜色数 {distinct}")

    analyze(img, "初始")
    pix.save(str(ROOT / "_render_initial.png"))
    print(f"    已保存：_render_initial.png")

    # ---- 驱动真实对话后渲染 ----
    with MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
        import orchestrator as orch_mod
        orig = orch_mod.LOG_DIR
        orch_mod.LOG_DIR = Path(tmp)

        win.panel_a.base_url.setText(srv.base_url)
        win.panel_a.model.setCurrentText("mock-a")
        win.panel_b.base_url.setText(srv.base_url)
        win.panel_b.model.setCurrentText("mock-b")
        win.topic.setPlainText("人工智能是否应当拥有法律人格")
        win._on_start()

        import time
        deadline = time.time() + 10
        while time.time() < deadline:
            app.processEvents()
            time.sleep(0.1)
            if win.orchestrator.ctx.total_turns >= 3:
                break
        win.orchestrator.stop(immediate=False)
        win.orchestrator.join(timeout=8)
        app.processEvents()

        print(f"\n[2] 对话后渲染（完成 {win.orchestrator.ctx.total_turns} 轮）")
        pix2 = win.grab()
        img2 = pix2.toImage()
        analyze(img2, "对话后")
        pix2.save(str(ROOT / "_render_running.png"))
        print(f"    已保存：_render_running.png")

        # ---- 关键区域专项检查 ----
        print("\n[3] 关键区域非空白检查")
        # 对话区应有内容（非纯白）
        tb = win.transcript
        tb_img = tb.grab().toImage()
        colored = 0
        total_px = 0
        for y in range(0, tb_img.height(), 5):
            for x in range(0, tb_img.width(), 5):
                c = tb_img.pixelColor(x, y)
                total_px += 1
                if (c.red(), c.green(), c.blue()) != (255, 255, 255):
                    colored += 1
        ratio = colored / max(1, total_px)
        print(f"    对话区非纯白像素占比：{ratio:.1%}")
        ok_transcript = ratio > 0.01
        print(f"    对话区{'有' if ok_transcript else '无'}实际内容渲染")

        # 统计卡片文字
        cards = {
            "状态": win.card_status.value.text(),
            "时长": win.card_elapsed.value.text(),
            "轮次": win.card_turns.value.text(),
            "A tokens": win.card_a_tokens.value.text(),
            "B tokens": win.card_b_tokens.value.text(),
            "合计": win.card_total_tokens.value.text(),
        }
        print("    统计条数值：")
        for k, v in cards.items():
            print(f"      {k}: {v}")
        all_filled = all(v not in ("", "-") for v in cards.values())
        print(f"    统计条{'全部有值' if all_filled else '存在空值'}")

        win._on_stop() if False else None
        orch_mod.LOG_DIR = orig

    print("\n" + "=" * 68)
    verdict = "界面渲染正常，无空白异常" if ok_transcript and all_filled \
        else "界面存在渲染问题，需要排查"
    print(f"  结论：{verdict}")
    print("=" * 68)

    # ---- 防污染护栏校验：config.json 必须保持不变 ----
    after = (
        cfgmod.CONFIG_PATH.read_text(encoding="utf-8")
        if cfgmod.CONFIG_PATH.exists()
        else None
    )
    if cfg_snapshot != after:
        print("=" * 68)
        print("  [FAIL] 防污染栏杆：本脚本改写了用户 config.json！")
        print(f"          测试前长度 {len(cfg_snapshot or '')}，测试后 {len(after or '')}")
        print("=" * 68)
        return 1
    print("  防污染校验通过：config.json 未被改写")
    return 0 if (ok_transcript and all_filled) else 1


if __name__ == "__main__":
    raise SystemExit(main())
