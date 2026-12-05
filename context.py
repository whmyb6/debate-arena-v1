"""滑动窗口上下文管理。

职责：
1. 维护一份**完整**的对话历史（全量，永不丢弃）——这是日志留痕的事实来源；
2. 按窗口配置裁剪出**发往模型**的消息列表——只影响请求，不影响留痕。

这是本项目"永不停止 + 可追溯"两个目标能同时成立的关键：
裁剪发生在请求构造阶段，而不是历史存储阶段。

增强（本次改进）：
- update_window_turns()：运行中热更新窗口大小（线程安全，GUI 线程也可调用）；
- budgeted_slice()：在窗口基础上按字符预算裁剪（token 级裁剪，防止单轮超长挤占窗口）；
- 摘要注入：窗口外的早期轮次按 interval 生成滚动摘要，作为一条 system 消息注入，
  赋予模型"远距离记忆"，让它能引用早期观点；
- 回锚指令：周期性地在指令中重申辩题，抑制无锚点主题漂移；
- 离题检测：用辩题关键词出现率衡量当前轮是否偏题，连续漂移时强制回锚。
"""

from __future__ import annotations

import re
import threading
from collections import Counter

from models import ChatMessage, Speaker, Turn


class ConversationContext:
    """线程安全：核心读写通过 _lock 保护，GUI 线程改配置、编排线程读请求均安全。

    原实现"仅在编排线程内使用，不做内部加锁"，本次为支持 GUI 热更新改为加锁。
    """

    def __init__(self, window_turns: int = 10) -> None:
        self._lock = threading.RLock()
        self.window_turns = max(1, int(window_turns))
        #: 全量历史（永不裁剪），用于日志与统计
        self._turns: list[Turn] = []
        #: 用户设定的开场议题
        self.topic: str = ""
        #: 当前生效的窗口大小（允许运行中被 GUI 热更新；与 window_turns 同步）
        self._window_turns = max(1, int(window_turns))
        #: 上下文预算（字符数）。窗口内消息总字符超限时从远向近裁剪（token 级裁剪）。
        self.context_budget_chars: int = 0  # 0 = 不启用预算
        #: 回锚间隔（轮）：每 N 轮在指令中重申辩题；0 = 不启用
        self.anchor_interval: int = 0
        #: 摘要间隔（轮）：每 N 轮对窗口外历史生成滚动摘要；0 = 不启用
        self.summary_interval: int = 0
        #: 辩题关键词（离题检测用，set_topic 时自动提取）
        self.drift_keywords: list[str] = []
        #: 离题检测近端轮数
        self._drift_radius = 3
        #: 摘要块缓存 {block_idx: text}
        self._summary_blocks: dict[int, str] = {}

    # -- 写入 --------------------------------------------------------------

    def append_turn(self, turn: Turn) -> None:
        """追加一轮完整对话。"""
        with self._lock:
            self._turns.append(turn)

    def set_topic(self, topic: str) -> None:
        with self._lock:
            self.topic = topic or ""
            self.drift_keywords = self._extract_keywords(self.topic)

    def update_window_turns(self, window_turns: int) -> int:
        """运行中热更新窗口大小。返回实际生效的值。"""
        with self._lock:
            val = max(1, int(window_turns))
            self._window_turns = val
            self.window_turns = val
            return val

    def set_context_budget(self, budget_chars: int) -> None:
        """运行中热更新上下文预算（字符数）。0 表示不启用。"""
        with self._lock:
            self.context_budget_chars = max(0, int(budget_chars))

    def set_anchor_interval(self, interval: int) -> None:
        """运行中热更新回锚间隔。0 表示不启用。"""
        with self._lock:
            self.anchor_interval = max(0, int(interval))

    def set_summary_interval(self, interval: int) -> None:
        """运行中热更新摘要间隔。0 表示不启用。"""
        with self._lock:
            self.summary_interval = max(0, int(interval))

    # -- 读取 --------------------------------------------------------------

    @property
    def total_turns(self) -> int:
        """全量已完成轮数（不受窗口影响）。"""
        with self._lock:
            return len(self._turns)

    @property
    def all_turns(self) -> list[Turn]:
        """全量历史只读视图。"""
        with self._lock:
            return list(self._turns)

    def window_turns_slice(self) -> list[Turn]:
        """窗口内的最近若干轮。"""
        with self._lock:
            n = self._window_turns
            if n <= 0:
                return list(self._turns)
            return self._turns[-n:]

    def budgeted_slice(self) -> list[Turn]:
        """窗口 + 预算双重裁剪：先按轮窗口，再按字符预算从远向近裁掉超限轮。

        返回的轮列表保持时序（旧的在前）。
        """
        with self._lock:
            turns = self.window_turns_slice()
            if self.context_budget_chars <= 0:
                return turns
            budget = int(self.context_budget_chars)
            while len(turns) > 1 and self._turns_chars(turns) > budget:
                turns = turns[1:]  # 丢掉最旧一轮
            return turns

    @staticmethod
    def _turns_chars(turns: list[Turn]) -> int:
        total = 0
        for t in turns:
            if t.failed:
                continue
            total += len(t.question or "") + len(t.answer or "")
        return total

    # -- 构造请求 ----------------------------------------------------------

    def build_messages(
        self,
        speaker: Speaker,
        system_prompt: str,
        *,
        extra_instruction: str = "",
        include_topic_in_system: bool = True,
        turn_index: int | None = None,
        force_anchor: bool = False,
    ) -> list[ChatMessage]:
        """构造发给指定说话人的完整提示词。

        结构（按顺序）：
          1. system：说话人系统提示词（含身份与规则），可选附带议题 + 可选历史摘要
          2. 历史：窗口内最近 N 轮（预算裁剪后），按对方视角组织
          3. 最后一条 user：本轮指令（extra_instruction 或默认），可能含回锚

        force_anchor=True 时无论是否到间隔都注入回锚（离题检测触发时用）。
        """
        with self._lock:
            turn_index = max(0, int(turn_index or 0))
            messages: list[ChatMessage] = []

            # --- 1. system ---
            sys_text = (system_prompt or "").strip()
            if include_topic_in_system and self.topic.strip():
                sys_text = (
                    f"{sys_text}\n\n【本次辩题】{self.topic.strip()}"
                    if sys_text
                    else f"【本次辩题】{self.topic.strip()}"
                )
            summary = self._build_summary_text()
            if summary:
                sys_text = f"{sys_text}\n\n【历史共识摘要】{summary}" if sys_text else summary
            if sys_text:
                messages.append(ChatMessage(role="system", content=sys_text))

            # --- 2. 窗口内历史（预算裁剪） ---
            for turn in self.budgeted_slice():
                if turn.failed:
                    continue
                if speaker is Speaker.A:
                    if turn.question:
                        messages.append(ChatMessage(role="assistant", content=turn.question))
                    if turn.answer:
                        messages.append(ChatMessage(role="user", content=turn.answer))
                else:
                    if turn.question:
                        messages.append(ChatMessage(role="user", content=turn.question))
                    if turn.answer:
                        messages.append(ChatMessage(role="assistant", content=turn.answer))

            # --- 3. 本轮指令 ---
            instruction = (extra_instruction or "").strip()
            if not instruction:
                instruction = self.default_instruction(speaker)
            if force_anchor:
                instruction = self._with_anchor(instruction)
            elif self.anchor_interval and turn_index and turn_index % self.anchor_interval == 0:
                instruction = self._with_anchor(instruction)
            messages.append(ChatMessage(role="user", content=instruction))

            return self._normalize(messages)

    def _with_anchor(self, instruction: str) -> str:
        """把回锚提醒附加到本轮指令上。"""
        if not self.topic.strip():
            return instruction
        return (
            f"{instruction}\n\n"
            f"【回锚提醒】本次辩题是「{self.topic.strip()}」。"
            "若对话已明显偏离该议题，请立即把讨论拉回辩题本身，"
            "并从双方已确立的共识继续。"
        )

    def _build_summary_text(self) -> str:
        """构造滚动摘要文本（仅注入到 system 中）。"""
        with self._lock:
            if not self._turns or self.summary_interval <= 0:
                return ""
            n = self._window_turns
            cutoff = len(self._turns) - n
            if cutoff <= 0 or not self._summary_blocks:
                return ""
            per = self.summary_interval
            parts: list[str] = []
            for block_idx in range(1, cutoff // per + 1):
                text = self._summary_blocks.get(block_idx)
                if text:
                    parts.append(f"[§{(block_idx - 1) * per + 1}-{block_idx * per}] {text}")
            return "\n".join(parts)

    def maybe_summarize(self, interval: int, summarizer=None) -> None:
        """在每次轮次结束时检查并补齐窗口外摘要块（幂等，按块去重）。

        summarizer: 可调用(raw_text: str) -> str，返回摘要文本。
        若为 None 则生成基于抽取的本地摘要（取每轮首句 + 高频关键词）。
        摘要器失败时降级为本地摘要，不影响主流程。
        """
        with self._lock:
            if interval <= 0:
                return
            self.summary_interval = interval
            n = self._window_turns
            cutoff = len(self._turns) - n
            if cutoff < interval:
                return
            latest_block = cutoff // interval
            for block_idx in range(1, latest_block + 1):
                if block_idx in self._summary_blocks:
                    continue
                start = (block_idx - 1) * interval
                end = min(block_idx * interval, cutoff)
                texts = self._turns[start:end]
                lines: list[str] = []
                for t in texts:
                    if t.failed:
                        continue
                    if (t.question or "").strip():
                        lines.append(f"A：{t.question.strip()}")
                    if (t.answer or "").strip():
                        lines.append(f"B：{t.answer.strip()}")
                raw = "\n".join(lines)
                if not raw.strip():
                    self._summary_blocks[block_idx] = "（本轮区间全部失败，无有效内容）"
                    continue
                if summarizer is not None:
                    try:
                        out = summarizer(raw)
                        if out and str(out).strip():
                            self._summary_blocks[block_idx] = str(out).strip()
                            continue
                    except Exception:
                        pass
                self._summary_blocks[block_idx] = self._local_summarize(raw)

    @staticmethod
    def _local_summarize(text: str) -> str:
        """本地抽取式摘要：取前 2 个非空句 + 最高频关键词。"""
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        preview = "；".join(lines[:2])[:180]
        words = re.findall(r"[\u4e00-\u9fa5]{2,4}", text)
        top = [w for w, _ in Counter(words).most_common(6) if len(w) >= 2]
        return f"要点：{preview}" + (f"；关键词：{'、'.join(top)}" if top else "")

    def detect_drift(self, recent_turns: list[Turn] | None = None) -> bool:
        """离题检测：最近几轮有效轮内，辩题关键词命中率低于阈值判定为漂移。

        返回 True 表示"已漂移"（应强制回锚）。
        宽松启发式：取每轮前 240 字判断是否命中任一关键词。
        """
        with self._lock:
            if not self.drift_keywords or not self.topic:
                return False
            radius = max(1, int(self._drift_radius))
            turns = list(recent_turns) if recent_turns is not None else self._turns[-radius:]
            effective = [t for t in turns if not t.failed]
            if not effective:
                return False
            hits = 0
            for t in effective:
                sample = ((t.question or "") + " " + (t.answer or ""))[:240]
                if any(k in sample for k in self.drift_keywords):
                    hits += 1
            # 判定：命中轮占比 < 30% 视为漂移（至少 2 轮有效才做判定）
            if len(effective) < 2:
                return False
            return (hits / len(effective)) < 0.3

    @staticmethod
    def _extract_keywords(topic: str) -> list[str]:
        """从辩题中提取代表性关键词（2 字 bigram，去停用词、去子串重复）。

        bigram 方式保证"法律/人格/智能"这类核心概念被捕获，
        同时避免整句切块产生无意义词。
        """
        if not topic:
            return []
        text = topic.strip()
        stop = {
            "是否", "应当", "应该", "一个", "什么", "如何", "可以",
            "我们", "这个", "那个", "以及", "或者", "关于", "对于",
            "拥有", "享有", "是否应当", "也正是", "不是", "不能",
            "问题", "一个法", "这个问",
        }
        candidates: list[str] = []
        for i in range(len(text) - 1):
            word = text[i : i + 2]
            if word in stop or not re.fullmatch(r"[\u4e00-\u9fa5]{2}", word):
                continue
            candidates.append(word)
        # 按词频降序 + 去子串（同一概念仅保留一例）
        freq: dict[str, int] = {}
        for w in candidates:
            freq[w] = freq.get(w, 0) + 1
        seen: set[str] = set()
        ranked: list[str] = []
        for word, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])):
            if any(word in s for s in seen):
                continue
            seen.add(word)
            ranked.append(word)
        return ranked[:10]

    def default_instruction(self, speaker: Speaker) -> str:
        """默认本轮指令：第一轮与后续轮不同。"""
        with self._lock:
            is_first = not any(not t.failed for t in self._turns)
        if speaker is Speaker.A:
            if is_first:
                return (
                    "请作为提问方，围绕本次辩题提出你的第一个问题或核心论点。"
                    "要求观点明确、有追问价值。直接输出内容，不要复述本条指令。"
                )
            return (
                "请针对对方刚才的回答，提出下一个问题或发起反驳。"
                "必须直接针对对方上一轮的具体观点，禁止重复你已经提过的内容。"
                "直接输出内容，不要复述本条指令。"
            )
        if is_first:
            return (
                "请作为回答方，针对本次辩题直接给出你的应答或反方立场。"
                "要求论证充分、逻辑清晰。直接输出内容，不要复述本条指令。"
            )
        return (
            "请回应对方刚才的提问，给出你的回答或反驳。"
            "必须直接针对对方上一轮的具体观点展开，禁止回避或复读。"
            "直接输出内容，不要复述本条指令。"
        )

    # -- 内部 --------------------------------------------------------------

    @staticmethod
    def _normalize(messages: list[ChatMessage]) -> list[ChatMessage]:
        """规范化消息序列，避免触发部分网关的严格校验：

        1. 合并相邻同 role 的消息（有些网关不接受连续同角色）；
        2. 确保最后一条是 user（绝大多数模型要求以 user 收尾）。
        """
        merged: list[ChatMessage] = []
        for msg in messages:
            content = (msg.content or "").strip()
            if not content:
                continue
            if merged and merged[-1].role == msg.role:
                merged[-1] = ChatMessage(
                    role=msg.role, content=merged[-1].content + "\n\n" + content
                )
            else:
                merged.append(ChatMessage(role=msg.role, content=content))

        if not merged:
            merged.append(ChatMessage(role="user", content="请继续。"))
        elif merged[-1].role != "user":
            merged.append(ChatMessage(role="user", content="请继续。"))
        return merged
