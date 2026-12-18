"""版本号与变更历史（大模型对话博弈系统）。

规则：每次修改（修复 bug 或功能增强）都必须递增修订号（patch）或
次版本号（minor），并在 HISTORY 顶部追加变更记录（新版本在前）。
"""

#: 当前版本号（major.minor.patch）
__version__ = "1.5.1"

#: 变更历史（新版本在前）
HISTORY: list[tuple[str, str]] = [
    (
        "1.5.1",
        "日志成本模型 8 项问题全部修复（评估报告 P0-P3 落地）：\n"
        "  - [P0-1] 失败调用轻量化：status != ok 时不再落盘 prompt_messages 全文，\n"
        "    只记录 prompt_digest（sha1）+ prompt_chars + prompt_messages_omitted；\n"
        "    失败风暴下日志体积降 50-90%（硬核约束：成功调用仍完整保留全文）；\n"
        "  - [P0-2] 存量 prompts/*.txt 去重清理：dedupe_legacy_prompts() 删除与\n"
        "    事件 prompt_messages 重复的旧小文件（仅确认事件流已存在才删，防丢数据）；\n"
        "  - [P1-3] 日志总量上限：新增 max_total_log_gb（默认 50GB）与\n"
        "    prune_logs_by_total()，超过上限从最旧会话开始整棵清理；\n"
        "  - [P2-4] checkpoint.prev 语义修复：替换前先把旧 _checkpoint.json\n"
        "    备份为 .prev，真正可兜底（旧实现写的是同一份）；\n"
        "  - [P2-5] 旧单文件按天拆分：split_legacy_events() 按事件 timestamp 日期\n"
        "    拆成 events-YYYY-MM-DD.jsonl，旧 104MB events.jsonl 纳入每日保留体系；\n"
        "  - [P2-6] transcript 流式化：trim_orphan_turn_title 只读尾部 64KB（大文件\n"
        "    流式截断 + 原子替换），export_transcript 改 shutil.copyfile；\n"
        "  - [P3-7] response_raw 仅失败/异常时保留（成功响应正文已在 response_text）；\n"
        "  - [P3-8] 外来文件隔离：quarantine_foreign_files() 把 _parsed_debate.json\n"
        "    等分析产物移入 <会话>/attachments/（保留原文，不删除）；\n"
        "  - 启动流程接入历史治理 migrate_legacy_logs()（幂等、keep_dirs 保护当前会话）；\n"
        "  - 新增 41 项回归断言（失败轻量化/prev 语义/流式截断/拆分/总量上限/隔离）。",
    ),
    (
        "1.5.0",
        "日志机制重构：每日一个日志文件 + 只保留最近 30 天：\n"
        "  - 事件流改为按天一个文件 events-YYYY-MM-DD.jsonl（每日所有调用合一），\n"
        "    不再按 64MB 轮转 events.NNNNN.jsonl 分卷；\n"
        "  - 取消每次调用单独生成 prompts/*.txt 小文件（单会话曾产生数千个，\n"
        "    把小文件目录写满）；完整提示词仍完整保留在事件的 prompt_messages 字段；\n"
        "  - 新增 log_retention_days（默认 30 天）：启动时 prune_old_logs() 清理\n"
        "    超过 30 天的过期会话目录、归档目录与过期每日事件文件，当前会话永不删；\n"
        "  - 兼容旧日志布局：events.jsonl / events.NNNNN.jsonl 旧会话仍可读取与续跑；\n"
        "  - 新增 18 项回归断言（每日文件/30天清理/keep_dirs/旧格式兼容）。",
    ),
    (
        "1.4.2",
        "修复归档命名叠加 .v2（2026-12-18 .v2.v2… 事故事后根治）：\n"
        "  - 新增 journal.base_session_name()：统一剥离 .vN 与 .ARCHIVED.<时间戳>\n"
        "    后缀，得到纯净基础会话名；\n"
        "  - archive_session_dir() 新卷名改为基于基础名扫描递增\n"
        "    （扫描 root 内 base.vN 取最大版本+1），不再在已含后缀的当前名上\n"
        "    拼接 .v2。即便对「已叠 28 层 .v2」的事故目录归档，新卷也回到\n"
        "    干净的 base.v3，绝不再叠加；\n"
        "  - 修复连续归档时因 base.v2 被改名而重复创建同名目录的问题\n"
        "    （此前第 3 次归档会彼此覆盖，仅产生 2 个归档）；\n"
        "  - 新增 18 项回归断言（后缀剥离/连续 6 次归档版本递增/28 层事故目录回退）。",
    ),
    (
        "1.4.1",
        "归档无上限修复 + 禁用开新卷（日志磁盘占用治理）：\n"
        "  - 新增归档卷保留上限：max_archived_volumes（默认 2 份）与\n"
        "    max_archived_total_gb（默认 80GB），份数/总量双上限同时生效；\n"
        "  - journal.prune_archived_volumes() 按时间从旧到新清理，\n"
        "    journal.list_archived_volumes()/_dir_size() 支撑归档统计；\n"
        "    删除失败时先把文件截断为 0 释放空间再重试（磁盘满 Errno 28 兜底）；\n"
        "  - archive_session_dir() 归档改名后立即执行保留清理；\n"
        "    Orchestrator.start() 启动时按 prune_archives_on_start 清理历史遗留归档；\n"
        "  - 默认 volume_roll_enabled=False：达到 max_turns_per_session 不再\n"
        "    开 .v2 新卷，改为记录 volume_roll_disabled 事件并停止本场会话；\n"
        "    旧跨卷链行为需显式开启 volume_roll_enabled（测试已覆盖）；\n"
        "  - 修复 2026-12-18 事故根因：28 个归档卷 / 767GB 写满 D 盘、\n"
        "    每 15~35 分钟滚一卷且无任何清理；\n"
        "  - 新增 16 项回归断言（配置序列化/份数上限/总量上限/归档内清理/禁用开新卷）。",
    ),
    (
        "1.4.0",
        "卡死根因治理（稳定性大版本）：\n"
        "  - 会话轮次上限自动归档：达到上限（默认 20000 轮）自动把旧日志目录\n"
        "    改名归档并开新卷（.v2）跨卷续跑，_chain.json 记录跨卷基数，\n"
        "    轮次/seq 全局唯一不重号（config.max_turns_per_session）；\n"
        "  - 断点续跑懒加载：超长会话只回放最近 N 轮为上下文（默认 120），\n"
        "    其余仅统计定位，流式逐行读事件卷不拼接大字符串；\n"
        "  - checkpoint 增量恢复：每 N 轮（默认 100）落盘轻量进度快照，\n"
        "    重启恢复只读最近一两卷（实测 11ms vs 旧全量扫描 144s/10.7GB），\n"
        "    真正根治『启动卡死』（config.checkpoint_interval）；\n"
        "  - GUI 历史预览只读尾部 + 「加载全文」按钮（后台异步读取）；\n"
        "    对话区 QTextDocument 限高（2000 块）防无限膨胀；\n"
        "  - 网关健康探活：连续连接失败发出 gateway_status 事件，\n"
        "    GUI 在连续 3 次失败时明确提示（不自动暂停，保持 v1.3.0 约定）；\n"
        "  - 重试退避封顶可配置：指数退避 1,2,4,8,16…默认封顶 30s\n"
        "    （config.retry_backoff_max），防网关长期不可用时的重试风暴；\n"
        "  - Windows 优雅关机钩子：收到 WM_QUERYENDSESSION/ENDSESSION 时\n"
        "    限时（≤2s）停止编排线程并保存状态，缩短关机时进程延迟退出；\n"
        "  - 新增 checkpoint/_chain.json 审计；shutdown_hook.py 模块；\n"
        "  - 测试配套：新增 36 项断言（归档跨卷/懒加载/退避/探活/checkpoint）。",
    ),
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
