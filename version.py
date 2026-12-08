"""版本号与变更历史（大模型对话博弈系统）。

规则：每次修改（修复 bug 或功能增强）都必须递增修订号（patch）或
次版本号（minor），并在 HISTORY 顶部追加变更记录（新版本在前）。
"""

#: 当前版本号（major.minor.patch）
__version__ = "1.3.0"

#: 变更历史（新版本在前）
HISTORY: list[tuple[str, str]] = [
    (
        "1.3.0",
        "界面显示日期时间 + 取消自动暂停：\n"
        "  - GUI 对话区：提问方/回答方标题行新增时间戳（格式 YYYY-MM-DD HH:MM:SS）；\n"
        "  - transcript.md 导出：每条消息新增「时间：…」字段（取自真实调用时间）；\n"
        "  - 移除空转保护：连续失败不再自动暂停（保留失败统计与重试），\n"
        "    由用户手动控制暂停/停止；\n"
        "  - GUI 移除「连续失败自动暂停」设置项，models.py 移除\n"
        "    stall_pause_threshold 字段（旧 config.json 兼容读取）；\n"
        "  - 测试配套：test_core [10] 改为验证「连续失败不再自动暂停」。",
    ),
    (
        "1.2.0",
        "新增模型列表拉取与下拉选择：\n"
        "  - llm_client 新增 list_models()（GET /models），兼容 OpenAI 标准/\n"
        "    扁平数组/顶层映射三种响应格式；\n"
        "  - GUI 模型名输入升级为「可编辑下拉框」：点「刷新模型」拉取该接口\n"
        "    全部模型名，可下拉选择或手工输入；未填地址时友好拦截；\n"
        "  - 面板新增 btn_refresh_models / model_list_result 控件；\n"
        "  - 测试配套：test_core 新增 8 项（list_models + 解析兼容），\n"
        "    test_gui 新增 10 项（刷新按钮链路/手输保留/拦截），共 72 项 GUI 断言。",
    ),
    (
        "1.1.0",
        "新增状态保持与配置自动保存：\n"
        "  - 新增 state.py，退出时保存会话状态/窗口几何，重启自动断点续跑；\n"
        "  - 运行中退出保留会话（下次自动恢复），空闲退出清理恢复标记；\n"
        "  - 暂停/继续/热更新参数/连接测试成功后自动写盘 config.json；\n"
        "  - 修复：state 模块 RLock + global（避免自死锁与状态不落盘）；\n"
        "  - 修复：_closing 标志阻止关窗期间 finished 事件误清恢复标记；\n"
        "  - 修复：_loading_config 抑制加载配置到控件时的误写盘；\n"
        "  - 窗口标题显示版本号；run_app 中 autosave 赋值提前。",
    ),
    (
        "1.0.0",
        "v1 基线：双模型对话博弈（追问/回答、滑动窗口、Token 统计、\n"
        "  日志分卷、DPAPI 密钥加密、断点续跑 CLI、PyInstaller 打包、桌面快捷方式）。",
    ),
]


def version_string() -> str:
    """返回形如 '1.1.0' 的版本字符串。"""
    return __version__
