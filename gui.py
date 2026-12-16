"""PySide6 主界面。

结构：
  MainWindow
    ├─ 顶部：统计条（运行时长 / 轮次 / 累计 tokens / 状态）——用户明确要求常驻可见
    ├─ 中部左：对话展示区（实时滚动，A/B 分色气泡）
    ├─ 中部右：配置区（辩题、双方模型、滑动窗口、停止模式）
    └─ 底部：控制按钮（开始 / 暂停 / 停止）+ 状态栏 + 日志目录提示

线程约定：
  编排在后台线程跑，事件经 QtBridge(QObject) 的 signal 投递回主线程，
  由主线程完成所有界面更新。绝不在工作线程里直接碰控件。
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QDoubleSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from config import LOG_DIR, load_config, save_config
from llm_client import LlmClient
from models import (
    RunState,
    SessionConfig,
    Speaker,
    SpeakerConfig,
    StopMode,
)


# --------------------------------------------------------------------------
# 线程桥：把后台事件安全地投递到主线程
# --------------------------------------------------------------------------

class QtBridge(QObject):
    """后台线程 → 主线程的事件桥。"""

    event = Signal(str, dict)


# --------------------------------------------------------------------------
# 样式
# --------------------------------------------------------------------------

STYLE = """
QMainWindow, QWidget { background: #f5f6f8; color: #1f2329; }
QGroupBox {
    background: #ffffff; border: 1px solid #e3e5e9; border-radius: 8px;
    margin-top: 10px; padding: 12px 10px 10px 10px; font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #2f6fd0; }
QLabel { font-weight: normal; }
QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #ffffff; border: 1px solid #d8dbe0; border-radius: 5px;
    padding: 4px 6px; font-weight: normal;
}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #2f6fd0;
}
QPushButton {
    background: #ffffff; border: 1px solid #d8dbe0; border-radius: 6px;
    padding: 7px 16px; font-weight: 600;
}
QPushButton:hover { background: #eef3fb; border-color: #2f6fd0; }
QPushButton:disabled { color: #b0b4bb; background: #f2f3f5; }
QPushButton#primary { background: #2f6fd0; color: #ffffff; border: none; }
QPushButton#primary:hover { background: #245bb0; }
QPushButton#danger { background: #d64545; color: #ffffff; border: none; }
QPushButton#danger:hover { background: #b93a3a; }
QTextBrowser { background: #ffffff; border: 1px solid #e3e5e9; border-radius: 8px; }
QStatusBar { background: #eceef1; }
"""

STATS_STYLE = """
QLabel#statCard {
    background: #ffffff; border: 1px solid #e3e5e9; border-radius: 8px;
    padding: 8px 14px; font-weight: 600;
}
QLabel#statCaption { color: #6b7280; font-size: 11px; font-weight: normal; }
"""


# --------------------------------------------------------------------------
# 说话人配置面板
# --------------------------------------------------------------------------

class SpeakerPanel(QGroupBox):
    """单个说话人的模型配置表单。"""

    def __init__(self, speaker: Speaker, parent: QWidget | None = None) -> None:
        super().__init__(f"{speaker.label} {speaker.value}", parent)
        self.speaker = speaker

        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.base_url = QLineEdit()
        self.base_url.setPlaceholderText("https://api.example.com/v1  或  http://127.0.0.1:8788/v1")
        form.addRow("接口地址", self.base_url)

        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText("sk-...（仅本机加密保存，日志中自动脱敏）")
        form.addRow("API Key", self.api_key)

        self.model = QComboBox()
        self.model.setEditable(True)  # 下拉选择 + 手工输入
        self.model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model.setPlaceholderText("gpt-4o-mini / dsv4.1-flash-vip ...")
        self.model.setCurrentText("")
        model_row = QHBoxLayout()
        model_row.addWidget(self.model, 1)
        self.btn_refresh_models = QPushButton("刷新模型")
        self.btn_refresh_models.setToolTip(
            "拉取该接口地址下的全部可用模型名（GET /models）"
        )
        model_row.addWidget(self.btn_refresh_models)
        model_wrap = QWidget()
        model_wrap.setLayout(model_row)
        form.addRow("模型名", model_wrap)

        self.model_list_result = QLabel("")
        self.model_list_result.setWordWrap(True)
        form.addRow("", self.model_list_result)

        row = QHBoxLayout()
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.01, 1.99)
        self.temperature.setSingleStep(0.1)
        self.temperature.setDecimals(2)
        row.addWidget(QLabel("温度"))
        row.addWidget(self.temperature)
        row.addSpacing(10)
        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(1, 262144)
        self.max_tokens.setSingleStep(256)
        row.addWidget(QLabel("max_tokens"))
        row.addWidget(self.max_tokens)
        row.addStretch(1)
        wrap = QWidget()
        wrap.setLayout(row)
        form.addRow("参数", wrap)

        self.timeout = QDoubleSpinBox()
        self.timeout.setRange(5, 1200)
        self.timeout.setSingleStep(10)
        self.timeout.setDecimals(0)
        form.addRow("超时(秒)", self.timeout)

        self.system_prompt = QPlainTextEdit()
        self.system_prompt.setPlaceholderText("该模型的系统提示词（人设与行为约束）")
        self.system_prompt.setFixedHeight(110)
        form.addRow("系统提示词", self.system_prompt)

        btn_row = QHBoxLayout()
        self.btn_test = QPushButton("连接测试")
        btn_row.addWidget(self.btn_test)
        btn_row.addStretch(1)
        wrap2 = QWidget()
        wrap2.setLayout(btn_row)
        form.addRow("", wrap2)

        self.test_result = QLabel("")
        self.test_result.setWordWrap(True)
        form.addRow("", self.test_result)

    # -- 读写 --------------------------------------------------------------

    def load(self, cfg: SpeakerConfig) -> None:
        self.base_url.setText(cfg.base_url)
        self.api_key.setText(cfg.api_key)
        self.set_model_current(cfg.model)
        self.temperature.setValue(float(cfg.temperature))
        self.max_tokens.setValue(int(cfg.max_tokens))
        self.timeout.setValue(float(cfg.timeout))
        self.system_prompt.setPlainText(cfg.system_prompt)

    def set_model_current(self, name: str) -> None:
        """设置当前模型名（保留已加载的下拉候选，不破坏用户列表）。"""
        name = (name or "").strip()
        self.model.setCurrentText(name)

    def set_model_list(self, models: list[str], current: str = "") -> None:
        """填入下拉候选，尽量保留当前选择。"""
        self.model.blockSignals(True)
        try:
            cur = current or self.model.currentText().strip()
            self.model.clear()
            self.model.addItems(models)
            self.model.setCurrentText(cur)
        finally:
            self.model.blockSignals(False)

    def get_model_text(self) -> str:
        return self.model.currentText().strip()

    def set_model_list_result(self, ok: bool, text: str) -> None:
        color = "#1a7f37" if ok else "#d64545"
        self.model_list_result.setStyleSheet(f"color: {color};")
        self.model_list_result.setText(text)

    def dump(self) -> SpeakerConfig:
        return SpeakerConfig(
            name=self.speaker.value,
            label=self.speaker.label,
            base_url=self.base_url.text().strip(),
            api_key=self.api_key.text().strip(),
            model=self.get_model_text(),
            system_prompt=self.system_prompt.toPlainText().strip(),
            temperature=self.temperature.value(),
            max_tokens=self.max_tokens.value(),
            timeout=self.timeout.value(),
        )

    def set_test_result(self, ok: bool, text: str) -> None:
        color = "#1a7f37" if ok else "#d64545"
        self.test_result.setStyleSheet(f"color: {color};")
        self.test_result.setText(text)

# --------------------------------------------------------------------------
# 统计卡片
# --------------------------------------------------------------------------

class StatCard(QWidget):
    """单个统计指标卡片。"""

    def __init__(self, caption: str, value: str = "-") -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        self.caption = QLabel(caption)
        self.caption.setObjectName("statCaption")
        self.value = QLabel(value)
        self.value.setObjectName("statCard")
        self.value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.caption)
        lay.addWidget(self.value)


# --------------------------------------------------------------------------
# 主窗口
# --------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """对话博弈系统主窗口。"""

    def __init__(self) -> None:
        super().__init__()
        try:
            from version import __version__ as _ver
            _title = f"大模型对话博弈系统 v{_ver}  |  Dual-LLM Debate Arena"
        except Exception:
            _title = "大模型对话博弈系统  |  Dual-LLM Debate Arena"
        self.setWindowTitle(_title)
        self.setWindowIcon(self._load_app_icon())
        self.resize(1440, 940)

        #: 恢复上次窗口几何（状态保持）
        try:
            from state import load_state
            st = load_state()
            geo = st.get("window_geometry")
            if st.get("window_maximized"):
                self.showMaximized()  # 以最大化显示（需在 show 后生效）
            elif isinstance(geo, (list, tuple)) and len(geo) == 4:
                self.setGeometry(int(geo[0]), int(geo[1]),
                                 max(800, int(geo[2])), max(600, int(geo[3])))
        except Exception:
            pass

        #: show() 时只显示、不抢前台焦点（Windows 上 Qt 新窗口默认会激活并置前，
        #: 用户在多程序场景下不希望 v1 每次启动/守护重启worker 时自动弹到最前。
        #: 设置后窗口仍可见可交互，只是不主动抢占焦点。）
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)


        #: 为 False 时，「开始对话」不会自动保存配置。
        #: 自动化测试用它避免污染用户的 config.json。
        self.autosave_on_start = True

        self.config = load_config()
        self.orchestrator = None
        self._turn_blocks: list[str] = []
        #: 窗口关闭中标志：阻止关窗期间异步到达的 finished 事件
        #: 清除 just-write 的恢复标记（RUNNING）。会话自然结束时该标志为
        #: False，clear_last_session() 正常工作。
        self._closing = False
        #: 加载配置到控件的过程中置 True：抑制 setValue 触发的
        #: valueChanged → _autosave_config 误写盘（加载≠用户修改）。
        self._loading_config = False
        #: UI 对话区最大驻留区块数：防止超长会话下 QTextBrowser 无限膨胀
        #: 拖垮内存/渲染（配合 _append_html 的裁剪策略，0 = 不限）。
        self._max_view_blocks = 2000

        self.bridge = QtBridge()
        self.bridge.event.connect(self._on_event, Qt.ConnectionType.QueuedConnection)

        self._build_ui()
        self._load_config_into_ui()

        # 运行时长刷新定时器（每秒一次，仅更新统计条）
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._refresh_stats)
        self.timer.start()

        self._set_running_state(RunState.IDLE)

        # -- 界面构建 ----------------------------------------------------------

    @staticmethod
    def _load_app_icon() -> "QIcon":
        """加载应用图标（标题栏/任务栏用）。

        查找顺序：exe 打包资源（_MEIPASS/icon.ico）→ 程序目录 icon.ico
        → 无图标时返回空 QIcon（Qt 显示默认窗口图标，不影响功能）。
        """
        from PySide6.QtGui import QIcon
        import sys as _sys

        candidates: list[str] = []
        if getattr(_sys, "frozen", False):
            # PyInstaller 冻结：优先 exe 邻目录（用户可替换图标），
            # 其次打包解压资源目录
            import os as _os
            if getattr(_sys, "executable", ""):
                candidates.append(
                    str(Path(_sys.executable).resolve().parent / "icon.ico")
                )
            meipass = getattr(_sys, "_MEIPASS", None)
            if meipass:
                candidates.append(str(Path(meipass) / "icon.ico"))
        else:
            candidates.append(str(Path(__file__).resolve().parent / "icon.ico"))

        for path in candidates:
            try:
                if path and Path(path).exists():
                    icon = QIcon(path)
                    if not icon.isNull():
                        return icon
            except Exception:
                continue
        return QIcon()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 10, 12, 8)
        outer.setSpacing(8)

        # ==== 顶部统计条（常驻可见）====
        stats_box = QGroupBox("运行指标（实时）")
        srow = QHBoxLayout(stats_box)
        srow.setSpacing(10)
        self.card_status = StatCard("当前状态", "空闲")
        self.card_elapsed = StatCard("运行时长", "00:00:00")
        self.card_turns = StatCard("完成轮次", "0")
        self.card_a_tokens = StatCard("A 累计 tokens", "0")
        self.card_b_tokens = StatCard("B 累计 tokens", "0")
        self.card_total_tokens = StatCard("合计 tokens", "0")
        for c in (self.card_status, self.card_elapsed, self.card_turns,
                  self.card_a_tokens, self.card_b_tokens, self.card_total_tokens):
            srow.addWidget(c)
        srow.addStretch(1)
        self.lbl_estimate = QLabel("")
        self.lbl_estimate.setObjectName("statCaption")
        srow.addWidget(self.lbl_estimate)
        outer.addWidget(stats_box)

        # ==== 中部：左对话 / 右配置 ====
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- 左：对话展示 ---
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(6)

        topic_row = QHBoxLayout()
        self.lbl_topic_show = QLabel("辩题：（未设置）")
        self.lbl_topic_show.setStyleSheet("font-weight:600; color:#2f6fd0;")
        topic_row.addWidget(self.lbl_topic_show)
        topic_row.addStretch(1)
        self.chk_autoscroll = QCheckBox("自动滚动")
        self.chk_autoscroll.setChecked(True)
        topic_row.addWidget(self.chk_autoscroll)
        lv.addLayout(topic_row)

        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(False)
        fnt = QFont("Microsoft YaHei UI", 10)
        self.transcript.setFont(fnt)
        lv.addWidget(self.transcript, 1)

        # --- 右：配置 ---
        right = QScrollArea()
        right.setWidgetResizable(True)
        right.setMinimumWidth(460)
        panel = QWidget()
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(2, 2, 8, 8)
        pv.setSpacing(8)

        self.tabs = QTabWidget()
        self.panel_a = SpeakerPanel(Speaker.A)
        self.panel_b = SpeakerPanel(Speaker.B)
        self.tabs.addTab(self.panel_a, "提问方 A")
        self.tabs.addTab(self.panel_b, "回答方 B")
        pv.addWidget(self.tabs)

        # 辩题与通用设置
        gen = QGroupBox("辩题与运行设置")
        gf = QFormLayout(gen)
        gf.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.topic = QPlainTextEdit()
        self.topic.setPlaceholderText("输入本次博弈的辩题 / 议题 / 初始设定")
        self.topic.setFixedHeight(80)
        gf.addRow("辩题", self.topic)

        self.window_turns = QSpinBox()
        self.window_turns.setRange(1, 200)
        gf.addRow("滑动窗口(轮)", self.window_turns)

        self.context_budget = QSpinBox()
        self.context_budget.setRange(0, 200000)
        self.context_budget.setSingleStep(1000)
        self.context_budget.setSpecialValueText("不启用")
        gf.addRow("上下文预算(字符)", self.context_budget)

        self.anchor_interval = QSpinBox()
        self.anchor_interval.setRange(0, 200)
        self.anchor_interval.setSingleStep(5)
        self.anchor_interval.setSpecialValueText("不启用")
        gf.addRow("回锚间隔(轮)", self.anchor_interval)

        self.summary_interval = QSpinBox()
        self.summary_interval.setRange(0, 200)
        self.summary_interval.setSingleStep(5)
        self.summary_interval.setSpecialValueText("不启用")
        gf.addRow("摘要间隔(轮)", self.summary_interval)

        self.stop_mode = QComboBox()
        self.stop_mode.addItem(StopMode.GRACEFUL.label, StopMode.GRACEFUL.value)
        self.stop_mode.addItem(StopMode.IMMEDIATE.label, StopMode.IMMEDIATE.value)
        gf.addRow("停止模式", self.stop_mode)

        self.max_retries = QSpinBox()
        self.max_retries.setRange(0, 10)
        gf.addRow("失败重试次数", self.max_retries)

        self.chk_raw = QCheckBox("日志保存原始响应全文")
        self.chk_raw.setChecked(True)
        gf.addRow("", self.chk_raw)

        pv.addWidget(gen)

        # 操作按钮
        ops = QGroupBox("操作")
        ov = QVBoxLayout(ops)
        r1 = QHBoxLayout()
        self.btn_save = QPushButton("保存配置")
        self.btn_load = QPushButton("加载配置")
        r1.addWidget(self.btn_save)
        r1.addWidget(self.btn_load)
        ov.addLayout(r1)
        r2 = QHBoxLayout()
        self.btn_copy = QPushButton("复制 A 配置到 B")
        r2.addWidget(self.btn_copy)
        ov.addLayout(r2)
        r3 = QHBoxLayout()
        self.btn_open_logs = QPushButton("打开日志目录")
        r3.addWidget(self.btn_open_logs)
        self.btn_load_full = QPushButton("加载全文")
        self.btn_load_full.setToolTip(
            "把超长历史对话完整载入预览区（后台异步，避免卡界面）"
        )
        r3.addWidget(self.btn_load_full)
        ov.addLayout(r3)
        pv.addWidget(ops)
        pv.addStretch(1)

        right.setWidget(panel)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        outer.addWidget(splitter, 1)

        # ==== 底部控制 ====
        ctrl = QHBoxLayout()
        # 主按钮：空闲显示「开始对话」，运行中显示「暂停」，暂停时显示「继续」。
        # 点击一次变卦逻辑在 _on_start/_on_toggle_pause 中处理。
        self.btn_start = QPushButton("开始对话")
        self.btn_start.setObjectName("primary")
        self.btn_pause = QPushButton("暂停")
        self.btn_pause.hide()  # 已并入 btn_start 复合状态，保留控件以兼容测试引用
        self.btn_stop = QPushButton("停止对话")
        self.btn_stop.setObjectName("danger")
        self.btn_export = QPushButton("导出记录")
        self.btn_clear = QPushButton("清空显示")
        ctrl.addWidget(self.btn_start)
        ctrl.addWidget(self.btn_pause)
        ctrl.addWidget(self.btn_stop)
        ctrl.addSpacing(20)
        ctrl.addWidget(self.btn_export)
        ctrl.addWidget(self.btn_clear)
        ctrl.addStretch(1)
        self.lbl_logdir = QLabel("")
        self.lbl_logdir.setObjectName("statCaption")
        ctrl.addWidget(self.lbl_logdir)
        outer.addLayout(ctrl)

        # ==== 状态栏 ====
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("就绪")

        # ==== 信号连接 ====
        self.btn_start.clicked.connect(self._on_start_clicked)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_pause.clicked.connect(self._on_toggle_pause)
        self.btn_save.clicked.connect(self._on_save_config)
        self.btn_load.clicked.connect(self._on_load_config)
        self.btn_copy.clicked.connect(self._on_copy_a_to_b)
        self.btn_open_logs.clicked.connect(self._on_open_logs)
        self.btn_load_full.clicked.connect(self._on_load_full_transcript)
        self.btn_export.clicked.connect(self._on_export)
        self.btn_clear.clicked.connect(self._on_clear)
        self.panel_a.btn_test.clicked.connect(lambda: self._on_test(Speaker.A))
        self.panel_b.btn_test.clicked.connect(lambda: self._on_test(Speaker.B))
        self.panel_a.btn_refresh_models.clicked.connect(
            lambda: self._on_refresh_models(Speaker.A)
        )
        self.panel_b.btn_refresh_models.clicked.connect(
            lambda: self._on_refresh_models(Speaker.B)
        )

        # 运行中热更新：仅在会话运行中生效；空闲时只改配置（下次启动生效）
        self.window_turns.valueChanged.connect(self._on_hot_update_window)
        self.context_budget.valueChanged.connect(self._on_hot_update_context_budget)
        self.anchor_interval.valueChanged.connect(self._on_hot_update_anchor)
        self.summary_interval.valueChanged.connect(self._on_hot_update_summary)

    # -- 配置读写 ----------------------------------------------------------

    def _load_config_into_ui(self) -> None:
        # 加载期间抑制自动保存（setValue 会触发 valueChanged → 热更新回调）
        self._loading_config = True
        try:
            self._load_config_into_ui_impl()
        finally:
            self._loading_config = False

    def _load_config_into_ui_impl(self) -> None:
        cfg = self.config
        self.panel_a.load(cfg.speaker_a)
        self.panel_b.load(cfg.speaker_b)
        self.topic.setPlainText(cfg.topic)
        self.window_turns.setValue(cfg.window_turns)
        self.context_budget.setValue(cfg.context_budget_chars)
        self.anchor_interval.setValue(cfg.anchor_interval)
        self.summary_interval.setValue(cfg.summary_interval)
        idx = self.stop_mode.findData(cfg.stop_mode.value)
        self.stop_mode.setCurrentIndex(max(0, idx))
        self.max_retries.setValue(cfg.max_retries)
        self.chk_raw.setChecked(cfg.log_raw_response)
        self.lbl_topic_show.setText(f"辩题：{cfg.topic or '（未设置）'}")

    def collect_config(self) -> SessionConfig:
        """从界面收集配置。"""
        cfg = SessionConfig()
        cfg.topic = self.topic.toPlainText().strip()
        cfg.speaker_a = self.panel_a.dump()
        cfg.speaker_b = self.panel_b.dump()
        cfg.window_turns = self.window_turns.value()
        cfg.context_budget_chars = self.context_budget.value()
        cfg.anchor_interval = self.anchor_interval.value()
        cfg.summary_interval = self.summary_interval.value()
        cfg.stop_mode = StopMode(self.stop_mode.currentData())
        cfg.max_retries = self.max_retries.value()
        cfg.log_raw_response = self.chk_raw.isChecked()
        return cfg

    # -- 控制逻辑 ----------------------------------------------------------

    def auto_start_resume(self, session_dir: str) -> None:
        """窗口启动后自动从指定会话目录断点续跑（先渲染历史，再启动编排）。"""
        cfg = self.config
        # 会话目录对应的最终配置：回到该会话的 session.json 快照，保留 A/B 配置
        snap = Path(session_dir) / "session.json"
        import json as _json

        if snap.exists():
            try:
                old = _json.loads(snap.read_text(encoding="utf-8"))
                if isinstance(old, dict) and isinstance(old.get("speaker_a"), dict):
                    cfg = SessionConfig.from_dict(old)
                    # 用当前 secrets.dat 的真实密钥填充（快照里是脱敏的）
                    from config import load_secrets

                    sec = load_secrets()
                    if sec.get("a"):
                        cfg.speaker_a.api_key = sec["a"]
                    if sec.get("b"):
                        cfg.speaker_b.api_key = sec["b"]
            except Exception:
                pass

        # 临时渲染历史对话，避免启动瞬间一片空白
        self._load_history_into_view(session_dir)

        from orchestrator import Orchestrator

        self.config = cfg

        def _cb(t, p):
            self.bridge.event.emit(t, p)

        try:
            self.orchestrator = Orchestrator(
                cfg,
                on_event=_cb,
                resume_from=Path(session_dir),
            )
        except Exception as exc:  # 兜底：恢复失败退回普通会话
            self._append_system(f"断点续跑初始化失败（{exc}），已退回新会话模式。")
            self.orchestrator = Orchestrator(
                cfg, on_event=_cb,
            )
        self.orchestrator.start()

        from config import LOG_DIR as _LOG_DIR

        self.lbl_logdir.setText(f"日志：{self.orchestrator.session_dir}")
        self._append_system(
            f"已从 {session_dir} 断点续跑。历史轮次已加载，开始自动继续…"
        )
        self._set_running_state(RunState.RUNNING)
        self.status.showMessage("断点续跑已启动（自动继续）…")
        # 状态保持：记录当前运行中的会话（下次退出后重启可恢复）
        try:
            from state import keep_running_session
            keep_running_session(
                str(self.orchestrator.session_dir), self.config.topic,
                RunState.RUNNING, self.config,
            )
        except Exception:
            pass

    def _load_history_into_view(self, session_dir: str) -> None:
        """把旧会话的 transcript 载入右侧展示区（只读预览）。

        超长会话（数万轮、数百 MB）下**绝不整体读入**（会卡死 UI）：
        默认只读尾部最近片段；若用户需要看全文，点「加载全文」按钮
        后台线程异步读取，读完经事件桥回主线程一次性渲染。
        """
        self._history_session_dir = session_dir
        try:
            tp = Path(session_dir) / "transcript.md"
            if not tp.exists():
                return
            size = tp.stat().st_size
            self._history_size = size
            if size > 80000:
                with tp.open("r", encoding="utf-8") as fh:
                    fh.seek(max(0, size - 80000))
                    tail = fh.read()
                text = (
                    f"> ⏪ 历史较长（{size:,} 字符），已自动预览最近片段。\n"
                    "点击上方「加载全文」可查看完整记录（后台加载）。\n\n…\n\n"
                    + tail
                )
                self.transcript.setMarkdown(text)
                self.transcript.moveCursor(QTextCursor.MoveOperation.End)
                self.lbl_topic_show.setText(f"辩题:{self.config.topic}")
            else:
                text = tp.read_text(encoding="utf-8")
                self.transcript.setMarkdown(text)
                self.transcript.moveCursor(QTextCursor.MoveOperation.End)
                self.lbl_topic_show.setText(f"辩题:{self.config.topic}")
        except Exception:
            pass

    def _on_load_full_transcript(self) -> None:
        """「加载全文」按钮：后台线程读取完整 transcript，异步渲染。

        超长 transcript（数百 MB）不能直接在 UI 线程 read_text——
        阻塞会卡死界面。方案：后台线程读取，经 QtBridge 信号回主线程渲染。
        """
        sdir = getattr(self, "_history_session_dir", None)
        if not sdir:
            return
        self.btn_export.setEnabled(False)
        self.status.showMessage("正在加载完整历史（后台读取，可能较慢）…")
        self._append_system("正在后台加载完整历史…")

        def _load() -> dict:
            try:
                tp = Path(sdir) / "transcript.md"
                text = tp.read_text(encoding="utf-8") if tp.exists() else ""
                return {"ok": True, "text": text}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        import threading as _th

        box: dict[str, object] = {}

        def _worker() -> None:
            box.update(_load())

        _th.Thread(target=_worker, daemon=True).start()

        # 简单可靠的轮询：200ms 查一次结果，完成后渲染并停止
        def _poll() -> None:
            if not box:
                return
            self.btn_export.setEnabled(True)
            timer.stop()
            if box.get("ok"):
                self.transcript.setMarkdown(str(box.get("text") or ""))
                self.transcript.moveCursor(QTextCursor.MoveOperation.End)
                size = getattr(self, "_history_size", 0)
                self.status.showMessage(f"已加载完整历史（{size:,} 字符）。")
                self._append_system("完整历史已加载。")
            else:
                self.status.showMessage("加载完整历史失败。")
                self._append_system(f"加载完整历史失败：{box.get('error')}")

        timer = QTimer(self)
        timer.setInterval(200)
        timer.timeout.connect(_poll)
        timer.start()

    def _validate(self, cfg: SessionConfig) -> str:
        """返回错误信息；空字符串表示通过。"""
        for sp, name in ((cfg.speaker_a, "提问方 A"), (cfg.speaker_b, "回答方 B")):
            if not sp.base_url.strip():
                return f"{name} 未填写接口地址"
            if not sp.model.strip():
                return f"{name} 未填写模型名"
        if not cfg.topic.strip():
            return "请先填写辩题"
        return ""

    def _on_start_clicked(self) -> None:
        """主按钮点击入口：空闲→开始；运行中→暂停；暂停→继续。"""
        state = self.orchestrator.state if self.orchestrator is not None else RunState.IDLE
        if state is RunState.RUNNING:
            self._on_toggle_pause()  # 运行中点击 → 暂停
        elif state is RunState.PAUSED:
            self._on_toggle_pause()  # 暂停中点击 → 继续
        else:
            self._on_start()  # 空闲 → 开始

    def _on_start(self) -> None:
        if self.orchestrator is not None and self.orchestrator.is_running:
            QMessageBox.information(self, "提示", "对话正在进行中。")
            return
        cfg = self.collect_config()
        err = self._validate(cfg)
        if err:
            QMessageBox.warning(self, "配置不完整", err)
            return

        self.config = cfg
        # 自动保存配置，便于复现；测试可通过 autosave_on_start=False 关闭，
        # 避免污染用户真实的 config.json。
        if self.autosave_on_start:
            save_config(cfg)

        self._turn_blocks.clear()
        self.transcript.clear()
        self.lbl_topic_show.setText(f"辩题：{cfg.topic}")
        self.lbl_estimate.setText("")

        from orchestrator import Orchestrator
        self.orchestrator = Orchestrator(
            cfg,
            on_event=lambda t, p: self.bridge.event.emit(t, p),
        )
        self.orchestrator.start()

        self.lbl_logdir.setText(f"日志：{self.orchestrator.session_dir}")
        self._append_system(
            f"会话已启动。日志目录：{self.orchestrator.session_dir}"
        )
        self._set_running_state(RunState.RUNNING)
        self.status.showMessage("对话进行中…")

    def _on_stop(self) -> None:
        if self.orchestrator is None:
            return
        if not self.orchestrator.is_running:
            self.status.showMessage("当前没有正在进行的对话。")
            return
        mode = StopMode(self.stop_mode.currentData())
        immediate = mode is StopMode.IMMEDIATE
        self._set_running_state(RunState.STOPPING)
        self.status.showMessage("正在停止…")
        self._append_system(
            f"用户请求停止（{mode.label}）…"
        )
        self.orchestrator.stop(immediate=immediate)
        # 在按钮回调里不做长阻塞，交给事件回调收尾
        QTimer.singleShot(4000, self._force_stop_check)

    def _force_stop_check(self) -> None:
        if self.orchestrator and not self.orchestrator.is_running:
            return
        if self.orchestrator:
            self._append_system("等待线程收敛超时，尝试强制中断…")
            self.orchestrator.stop(immediate=True)

    def _on_toggle_pause(self) -> None:
        if self.orchestrator is None:
            return
        state = self.orchestrator.state
        if state is RunState.RUNNING:
            self.orchestrator.pause()
            self.btn_start.setText("继续")
            self.status.showMessage("已暂停")
            self._sync_session_state(RunState.PAUSED)
        elif state is RunState.PAUSED:
            self.orchestrator.resume()
            self.btn_start.setText("暂停")
            self.status.showMessage("已继续")
            self._sync_session_state(RunState.RUNNING)

    def _sync_session_state(self, status: RunState) -> None:
        """把当前会话状态同步到 state.json（暂停/继续等状态变化时）。"""
        if self.orchestrator is None:
            return
        try:
            from state import keep_running_session
            keep_running_session(
                str(self.orchestrator.session_dir),
                self.config.topic,
                status,
                self.config,
            )
        except Exception:
            pass

    # -- 运行中热更新（会话运行时即时生效） --------------------------------

    def _hot_or_note(self, message: str) -> bool:
        """会话运行时返回 True 并给出提示；否则仅提示需下次启动生效。"""
        if self.orchestrator is not None and self.orchestrator.is_running:
            self.status.showMessage(message)
            return True
        self.status.showMessage(f"{message}（当前未运行，将在下次启动时生效）")
        return False

    def _autosave_config(self) -> None:
        """配置自动保存：热更新/连接成功后立即持久化，重启后保持。"""
        try:
            if self._loading_config:
                return  # 加载配置到控件≠用户修改，不写盘
            if self.autosave_on_start:
                save_config(self.collect_config())
        except Exception:
            pass

    def _on_hot_update_window(self, value: int) -> None:
        if self.orchestrator is not None and self.orchestrator.is_running:
            real = self.orchestrator.update_window_turns(value)
            self.window_turns.setValue(real)
        else:
            self.status.showMessage(f"滑动窗口已设为 {value} 轮（下次启动生效）")
        self._autosave_config()

    def _on_hot_update_context_budget(self, value: int) -> None:
        if self.orchestrator is not None and self.orchestrator.is_running:
            self.orchestrator.update_context_budget(value)
        else:
            self.status.showMessage(
                f"上下文预算已设为 {value} 字符（下次启动生效）"
            )
        self._autosave_config()

    def _on_hot_update_anchor(self, value: int) -> None:
        if self.orchestrator is not None and self.orchestrator.is_running:
            self.orchestrator.update_anchor_interval(value)
        else:
            self.status.showMessage(f"回锚间隔已设为每 {value} 轮（下次启动生效）")
        self._autosave_config()

    def _on_hot_update_summary(self, value: int) -> None:
        if self.orchestrator is not None and self.orchestrator.is_running:
            self.orchestrator.update_summary_interval(value)
        else:
            self.status.showMessage(f"摘要间隔已设为每 {value} 轮（下次启动生效）")
        self._autosave_config()

    def _on_test(self, speaker: Speaker) -> None:
        panel = self.panel_a if speaker is Speaker.A else self.panel_b
        cfg = self.collect_config()
        sp = cfg.speaker_a if speaker is Speaker.A else cfg.speaker_b
        if not sp.base_url.strip() or not sp.model.strip():
            panel.set_test_result(False, "请先填写接口地址与模型名")
            return
        panel.set_test_result(True, "测试中…")
        # 同步调用会短暂卡界面，用 QTimer 让界面先刷新一次
        QTimer.singleShot(50, lambda: self._do_test(speaker, sp, panel))

    def _do_test(self, speaker: Speaker, sp: SpeakerConfig, panel: SpeakerPanel) -> None:
        result = LlmClient(sp).test_connection()
        if result.ok:
            preview = (result.text or "").strip().replace("\n", " ")[:60]
            panel.set_test_result(
                True,
                f"连接成功（{result.latency_ms} ms）：{preview}",
            )
            # 配置自动保存：连接成功说明当前配置可用，立即持久化
            self._autosave_config()
        else:
            panel.set_test_result(False, f"连接失败：{result.error}")

    def _on_refresh_models(self, speaker: Speaker) -> None:
        """点击「刷新模型」：拉取该接口下的模型列表，填充下拉框。"""
        panel = self.panel_a if speaker is Speaker.A else self.panel_b
        cfg = self.collect_config()
        sp = cfg.speaker_a if speaker is Speaker.A else cfg.speaker_b
        if not sp.base_url.strip():
            panel.set_model_list_result(False, "请先填写接口地址（base_url）")
            return
        panel.btn_refresh_models.setEnabled(False)
        panel.set_model_list_result(True, "正在拉取模型列表…")
        self.status.showMessage(f"正在刷新 {panel.speaker.label} 的模型列表…")
        # 同步调用会短暂卡界面，先让界面刷新
        QTimer.singleShot(
            50,
            lambda: self._do_refresh_models(speaker, sp, panel),
        )

    def _do_refresh_models(self, speaker: Speaker, sp: SpeakerConfig,
                           panel: SpeakerPanel) -> None:
        try:
            result = LlmClient(sp).list_models()
        finally:
            panel.btn_refresh_models.setEnabled(True)
        if result.ok:
            models: list[str] = list(result.raw or [])
            panel.set_model_list(models, current=sp.model)
            panel.set_model_list_result(
                True,
                f"共 {len(models)} 个模型（{result.latency_ms} ms）："
                f"{'、'.join(models[:5])}{'…' if len(models) > 5 else ''}",
            )
            self.status.showMessage(
                f"已获取 {len(models)} 个模型，可从下拉列表选择"
            )
        else:
            panel.set_model_list_result(False, f"刷新失败：{result.error}")

    # -- 配置按钮 ----------------------------------------------------------

    def _on_save_config(self) -> None:
        cfg = self.collect_config()
        if save_config(cfg):
            self.status.showMessage("配置已保存（密钥本机加密存储，配置文件内脱敏）")
        else:
            QMessageBox.warning(self, "保存失败", "配置写入失败，请检查目录权限。")

    def _on_load_config(self) -> None:
        cfg = load_config()
        self.config = cfg
        self._load_config_into_ui()
        self.status.showMessage("已加载已保存的配置")

    def _on_copy_a_to_b(self) -> None:
        cfg = self.collect_config()
        target = cfg.speaker_b
        src = cfg.speaker_a
        target.base_url = src.base_url
        target.api_key = src.api_key
        target.model = src.model
        target.temperature = src.temperature
        target.max_tokens = src.max_tokens
        target.timeout = src.timeout
        target.extra_headers = dict(src.extra_headers)
        # 系统提示词不同：A 是提问方，B 是回答方，保持 B 的原文
        self.panel_b.load(target)
        self.status.showMessage("已复制 A 的连接配置到 B（保留 B 的系统提示词）")

    def _on_open_logs(self) -> None:
        target = LOG_DIR
        if self.orchestrator is not None:
            target = self.orchestrator.session_dir
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target))  # type: ignore[attr-defined]

    def _on_export(self) -> None:
        if self.orchestrator is None:
            QMessageBox.information(self, "提示", "尚未产生可导出的记录。")
            return
        default = str(Path.home() / f"debate_transcript_{self.orchestrator.session_id}.md")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出对话记录", default, "Markdown (*.md);;文本 (*.txt)"
        )
        if not path:
            return
        try:
            self.orchestrator.journal.export_transcript(Path(path))
            self.status.showMessage(f"已导出：{path}")
        except OSError as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def _on_clear(self) -> None:
        self.transcript.clear()
        self._turn_blocks.clear()

    # -- 事件处理（主线程）------------------------------------------------

    def _append_system(self, text: str) -> None:
        self._append_html(
            f'<div style="color:#6b7280; font-size:12px; margin:6px 0;">'
            f'〔系统〕{self._esc(text)}</div>'
        )

    def _append_message(self, speaker: str, turn: int, text: str) -> None:
        if speaker == Speaker.A.value:
            name, color, bg = "提问方 A", "#2f6fd0", "#eef3fb"
        else:
            name, color, bg = "回答方 B", "#1a7f37", "#eef9f0"
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        body = self._esc(text).replace("\n", "<br>")
        self._append_html(
            f'<div style="margin:10px 0;">'
            f'<div style="color:{color}; font-weight:600; margin-bottom:3px;">'
            f'{name}　<span style="color:#9aa0a6; font-weight:400; font-size:12px;">'
            f'第 {turn} 轮 · {now}</span></div>'
            f'<div style="background:{bg}; border-radius:8px; padding:9px 12px; '
            f'line-height:1.65;">{body}</div></div>'
        )

    def _append_html(self, html: str) -> None:
        self.transcript.append(html)
        # QTextDocument.setMaximumBlockCount 自动裁剪最旧区块，
        # 防止超长会话下 QTextBrowser 无限膨胀（内存/渲染卡死隐患）。
        max_block = getattr(self, "_max_view_blocks", 2000)
        if max_block > 0:
            doc = self.transcript.document()
            if doc is not None and doc.blockCount() > max_block:
                doc.setMaximumBlockCount(max_block)
        if self.chk_autoscroll.isChecked():
            self.transcript.moveCursor(QTextCursor.MoveOperation.End)

    @staticmethod
    def _esc(text: str) -> str:
        return (
            str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    def _on_event(self, event_type: str, payload: dict) -> None:
        """后台线程事件的唯一入口（已在主线程执行）。"""
        if event_type == "message":
            self._append_message(
                payload.get("speaker", "A"),
                int(payload.get("turn", 0)),
                payload.get("text", ""),
            )
        elif event_type == "log":
            msg = payload.get("message", "")
            level = payload.get("level", "info")
            prefix = {"warning": "⚠ ", "error": "✖ "}.get(level, "")
            self._append_system(prefix + msg)
            if level in ("warning", "error"):
                self.status.showMessage(msg)
        elif event_type == "state":
            state = RunState(payload.get("state", RunState.IDLE.value))
            self._set_running_state(state)
        elif event_type == "stats":
            self._apply_stats(payload)
        elif event_type == "gateway_status":
            # 网关健康探活提示（不自动暂停，只提示）
            ok = bool(payload.get("ok"))
            fails = int(payload.get("consecutive_failures", 0) or 0)
            if not ok and fails >= 3:
                self.status.showMessage(
                    f"⚠ 网关连续 {fails} 次连接失败，请检查 MobileWork/网关是否正常。"
                    "（系统仍会继续重试，可手动暂停）"
                )
                self._append_system(
                    f"⚠ 网关连续 {fails} 次连接失败，请检查网关（8788）是否正常。"
                )
            elif ok:
                self.status.showMessage("对话进行中…")
        elif event_type == "finished":
            self._append_system(
                f"会话结束。共完成 {payload.get('turns', 0)} 轮。"
                f"记录：{payload.get('session_dir', '')}"
            )
            self._set_running_state(RunState.STOPPED)
            self.status.showMessage("已停止")
            # 会话自然结束：清除恢复标记（关窗流程中不清除，
            # 因为 closeEvent 已调用 keep_running_session 保留会话）。
            if not self._closing:
                try:
                    from state import clear_last_session
                    clear_last_session()
                except Exception:
                    pass

    def _set_running_state(self, state: RunState) -> None:
        self.card_status.value.setText(state.label)
        running = state in (RunState.RUNNING, RunState.PAUSED, RunState.STOPPING)
        # 主按钮：空闲→「开始对话」，运行中→「暂停」，暂停→「继续」。
        # 停止中/停止/错误 → 恢复「开始对话」但禁用（等待线程收敛）。
        if state is RunState.RUNNING:
            self.btn_start.setText("暂停")
        elif state is RunState.PAUSED:
            self.btn_start.setText("继续")
        else:
            self.btn_start.setText("开始对话")
        self.btn_start.setEnabled(not (state is RunState.STOPPING))
        self.btn_stop.setEnabled(running)
        # 独立暂停按钮已并入主按钮，保持隐藏但状态兼容（测试引用）
        self.btn_pause.setEnabled(state in (RunState.RUNNING, RunState.PAUSED))
        if state is RunState.PAUSED:
            self.btn_pause.setText("继续")
        elif state is RunState.RUNNING:
            self.btn_pause.setText("暂停")

    def _apply_stats(self, snap: dict) -> None:
        self.card_elapsed.value.setText(str(snap.get("elapsed", "00:00:00")))
        self.card_turns.value.setText(str(snap.get("turns_completed", 0)))
        self.card_a_tokens.value.setText(self._fmt(snap.get("a_tokens", 0)))
        self.card_b_tokens.value.setText(self._fmt(snap.get("b_tokens", 0)))
        self.card_total_tokens.value.setText(self._fmt(snap.get("total_tokens", 0)))
        failed = int(snap.get("turns_failed", 0))
        interrupted = int(snap.get("turns_interrupted", 0))
        notes: list[str] = []
        if failed:
            notes.append(f"失败 {failed} 轮")
        if interrupted:
            notes.append(f"中断 {interrupted} 轮")
        if snap.get("estimated"):
            notes.append("token 含估算值")
        self.lbl_estimate.setText("　".join(notes))

    @staticmethod
    def _fmt(value: object) -> str:
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    def _refresh_stats(self) -> None:
        """定时刷新：确保暂停/运行时长的展示始终最新。"""
        if self.orchestrator is not None and self.orchestrator.is_running:
            self._apply_stats(self.orchestrator.stats.snapshot())

    def closeEvent(self, event) -> None:  # noqa: N802
        """关窗前：

        1. 若对话仍在进行，询问用户并停止；
        2. 保存会话状态（运行中/暂停中保留会话目录 → 下次自动恢复）；
        3. 保存窗口几何。
        """
        from state import (
            clear_last_session,
            keep_running_session,
            save_window_geometry,
        )

        running = self.orchestrator is not None and self.orchestrator.is_running
        # 进入关窗流程：此后 ignored 也不清除状态（安全方向）
        self._closing = True
        if running:
            reply = QMessageBox.question(
                self, "确认退出", "对话仍在进行中。\n\n"
                "选择「是」：停止并退出（下次启动将自动恢复本次会话）。\n"
                "选择「否」：不退出，继续对话。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self._closing = False  # 用户取消关闭，恢复正常语义
                event.ignore()
                return
            self.orchestrator.stop(immediate=True)
            self.orchestrator.join(timeout=3.0)
            # 停止后保留会话目录，标记为运行中 → 下次自动恢复（断点续跑）
            keep_running_session(
                str(self.orchestrator.session_dir),
                self.config.topic,
                RunState.RUNNING,
                self.config,
            )
        else:
            # 正常空闲退出：清理恢复标记（不误恢复）
            clear_last_session()

        # 保存窗口几何
        try:
            if self.isMaximized():
                save_window_geometry(0, 0, 0, 0, True)
            else:
                geo = self.geometry()
                save_window_geometry(geo.x(), geo.y(), geo.width(), geo.height(), False)
        except Exception:
            pass

        event.accept()

# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------

def run_app(argv: list[str] | None = None) -> int:
    """程序入口。

    支持命令行参数（供断点续跑/无人值守启动）：
      --resume <会话目录>   从指定会话目录断点续跑，加载历史并自动开始
      --no-autosave         不自动保存配置（测试用）
      --headless            不显示窗口（仅跑编排，供守护进程/无人值守）
    """
    argv = list(sys.argv if argv is None else argv)
    resume_dir: str | None = None
    headless = False
    autosave = True
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--resume" and i + 1 < len(argv):
            resume_dir = argv[i + 1]
            i += 2
            continue
        if arg == "--no-autosave":
            autosave = False
        elif arg == "--headless":
            headless = True
        i += 1

    app = QApplication.instance() or QApplication([argv[0]] if argv else [])
    app.setStyleSheet(STYLE + STATS_STYLE)

    if headless:
        # 无人值守续跑：不创建窗口，直接跑编排线程，直至手动停止/进程结束
        from orchestrator import Orchestrator
        from config import load_config

        config = load_config()
        result: dict[str, object] = {}

        # pythonw（无控制台）下 sys.stdout 为 None，print 会崩；
        # 统一走 _headless_log：有控制台则打印，否则写日志文件。
        _log_handle = None
        if sys.stdout is None:
            import io

            try:
                _log_handle = open(
                    Path(__file__).resolve().parent / "_v1_headless.log",
                    "a", encoding="utf-8",
                )
                sys.stdout = sys.stderr = _log_handle
            except OSError:
                _log_handle = None

        def _out(line: str) -> None:
            try:
                print(line)
                if sys.stdout is not None:
                    sys.stdout.flush()
            except Exception:
                pass

        def _cb(evt_type: str, payload: dict) -> None:
            if evt_type in ("log", "message", "state", "stats"):
                if evt_type == "log":
                    _out(f"[{payload.get('level','info')}] {payload.get('message','')}")
                elif evt_type == "message":
                    spk = payload.get("speaker", "?")
                    if spk in ("A", "B"):
                        _out(f"【{spk}】{payload.get('text','')[:80]}")
            if evt_type == "finished":
                result.update(payload)

        orch = Orchestrator(
            config,
            on_event=_cb,
            resume_from=Path(resume_dir) if resume_dir else None,
        )
        _out(
            f"[headless] {'断点续跑 ' + resume_dir if resume_dir else '新会话'}，"
            f"日志：{orch.session_dir}"
        )
        orch.start()
        # 需要保持进程存活：以轮询方式等待，直到 Ctrl+C / 进程结束
        import time as _time

        try:
            while True:
                _time.sleep(2.0)
                if not orch.is_running:
                    _out("[headless] 编排线程已结束。")
                    break
        except KeyboardInterrupt:
            _out("[headless] 收到中断，正在停止…")
            orch.stop(immediate=True)
            orch.join(timeout=5.0)
        if _log_handle is not None:
            try:
                _log_handle.flush()
                _log_handle.close()
            except OSError:
                pass
        return 0

    win = MainWindow()
    win.autosave_on_start = autosave

    # ---- 状态保持：自动恢复上次会话（断点续跑）----
    # 若命令行显式给了 --resume，优先用它；否则查 state.json。
    if not resume_dir:
        try:
            from state import should_restore
            do_restore, last_dir = should_restore()
            if do_restore and Path(last_dir).exists():
                resume_dir = last_dir
                win.status.showMessage(
                    f"正在恢复上次会话：{Path(last_dir).name} …"
                )
        except Exception:
            pass

    if resume_dir:
        win.auto_start_resume(resume_dir)
    win.show()

    # 系统关机/注销优雅退出钩子（Windows）：收到关机通知时限时落盘退出
    try:
        from shutdown_hook import install_shutdown_hook

        win._shutdown_filter = install_shutdown_hook(
            win, lambda: win.orchestrator
        )
    except Exception:
        pass

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run_app())
