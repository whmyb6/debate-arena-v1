"""OpenAI 兼容模型客户端。

只用标准库 urllib，零额外依赖。支持：
- 非流式调用（默认，便于稳定统计与重试）
- 超时控制、指数退避重试
- 连接测试（事先验通，避免开跑就失败）
- 严格保留"实际发出的请求体"，供日志留痕

错误分类很重要：连接类瞬时错误才重试；参数/鉴权类错误立即上抛，
避免把配额浪费在必然失败的重试上。
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any

from models import ChatMessage, SpeakerConfig, mask_secret


#: 全局共享线程池：用于在硬超时保护下执行 urlopen+read。
#: urllib 的 timeout 只约束单次 socket 操作，上游"慢速滴流"时 resp.read()
#: 可持续挂起数小时（v1 2026-12-01 卡死根因）。用 future.result(timeout=)
#: 施加端到端总时长上限，超时后关闭 resp 强制中断读取线程。
_IO_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm-io")

#: 单次调用端到端硬上限（秒）。应 >= 上游 CONNECT_TIMEOUT(180s) + 合理生成时间，
#: 但显著小于"永久"。超时会走 chat_with_retry 的重试逻辑而非无限挂起。
HARD_CALL_TIMEOUT = 240.0


# --------------------------------------------------------------------------
# 结果与错误
# --------------------------------------------------------------------------

@dataclass
class LlmResult:
    """一次调用的结果。"""

    ok: bool
    text: str = ""
    raw: Any = None
    latency_ms: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    #: 实际发出的请求体，供日志精确留痕
    request_body: dict[str, Any] = field(default_factory=dict)
    #: 是否可重试（连接类错误为 True）
    retryable: bool = False
    #: 上游给出的结束原因（stop / length / ...）
    finish_reason: str = ""
    #: 推理模型消耗在 reasoning 字段上的 token（若上游提供）
    reasoning_tokens: int = 0
    #: 是否因 token 不足被截断（推理模型常见）
    truncated: bool = False


class LlmError(Exception):
    """调用失败。retryable 决定是否值得重试。"""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


# --------------------------------------------------------------------------
# 客户端
# --------------------------------------------------------------------------

class LlmClient:
    """单个说话人的模型客户端。无状态，线程内复用。"""

    def __init__(self, config: SpeakerConfig) -> None:
        self.config = config

    # -- 请求构造 ----------------------------------------------------------

    def build_body(self, messages: list[ChatMessage]) -> dict[str, Any]:
        """构造请求体。temperature 越界时夹到合法区间，避免无谓失败。"""
        temp = self.config.temperature
        try:
            temp = float(temp)
        except (TypeError, ValueError):
            temp = 0.7
        # OpenAI 协议为开区间 (0, 2)
        if temp <= 0:
            temp = 0.01
        if temp >= 2:
            temp = 1.99

        max_tokens = int(self.config.max_tokens or 2048)
        if max_tokens < 1:
            max_tokens = 1

        return {
            "model": self.config.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temp,
            "max_tokens": max_tokens,
            "stream": False,
        }

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        key = (self.config.api_key or "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        for k, v in (self.config.extra_headers or {}).items():
            headers[str(k)] = str(v)
        return headers

    # -- 调用 --------------------------------------------------------------

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        timeout: float | None = None,
        cancel_event: Any = None,
    ) -> LlmResult:
        """发起一次对话补全。

        cancel_event：threading.Event，若在等待中断期间被置位则放弃本次调用。
        """
        url = self.config.chat_url
        if not url:
            return LlmResult(ok=False, error="未配置接口地址（base_url）")
        if not (self.config.model or "").strip():
            return LlmResult(ok=False, error="未配置模型名（model）")

        body = self.build_body(messages)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=self._headers(),
                                     method="POST")
        eff_timeout = float(timeout or self.config.timeout or 120.0)

        started = time.time()
        hard_timeout = max(eff_timeout + 120.0, HARD_CALL_TIMEOUT)
        resp_holder: dict[str, Any] = {}
        try:
            def _do_read():
                resp = urllib.request.urlopen(req, timeout=eff_timeout)
                resp_holder["resp"] = resp
                try:
                    return resp.read()
                except BaseException:
                    resp.close()
                    raise

            future = _IO_POOL.submit(_do_read)
            try:
                raw_bytes = future.result(timeout=hard_timeout)
            except FutureTimeout:
                # 端到端超时：强制关闭响应流，中断后台 read，标记为可重试
                future.cancel()
                resp = resp_holder.get("resp")
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                latency = int((time.time() - started) * 1000)
                return LlmResult(
                    ok=False,
                    latency_ms=latency,
                    error=f"调用端到端超时（>{hard_timeout:.0f}s，已强制中断慢速响应）",
                    retryable=True,
                    request_body=body,
                )
            resp = resp_holder.get("resp")
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
        except urllib.error.HTTPError as exc:
            latency = int((time.time() - started) * 1000)
            detail = self._read_http_error(exc)
            # 429 / 5xx 值得重试；4xx（鉴权、参数）不重试
            retryable = exc.code == 429 or 500 <= exc.code < 600
            return LlmResult(
                ok=False,
                latency_ms=latency,
                error=f"HTTP {exc.code}: {detail}",
                retryable=retryable,
                request_body=body,
            )
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            latency = int((time.time() - started) * 1000)
            return LlmResult(
                ok=False,
                latency_ms=latency,
                error=f"连接失败: {exc}",
                retryable=True,
                request_body=body,
            )
        except Exception as exc:  # 兜底，绝不让异常穿透到编排层
            latency = int((time.time() - started) * 1000)
            return LlmResult(
                ok=False,
                latency_ms=latency,
                error=f"未知错误: {exc}",
                retryable=False,
                request_body=body,
            )

        latency = int((time.time() - started) * 1000)

        try:
            raw = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            return LlmResult(
                ok=False,
                latency_ms=latency,
                error=f"响应不是合法 JSON: {exc}",
                retryable=True,
                request_body=body,
            )

        text = self.extract_text(raw)
        usage = self.extract_usage(raw)
        finish_reason = self.extract_finish_reason(raw)
        reasoning_tokens = self.extract_reasoning_tokens(raw)

        if text is None:
            # 推理模型特例：max_tokens 被 reasoning 全部吃掉，
            # 导致 content 为 null 且 finish_reason=length。
            # 这是"预算不足"而非"协议错误"，必须明确区分，
            # 否则会误导用户去排查根本不存在的协议问题。
            if finish_reason == "length":
                consumed = usage.get("completion_tokens", 0)
                return LlmResult(
                    ok=False,
                    latency_ms=latency,
                    raw=raw,
                    usage=usage,
                    finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens,
                    truncated=True,
                    # 标记可重试，由上层放大 max_tokens 后重来
                    retryable=True,
                    error=(
                        f"输出被 token 上限截断（finish_reason=length，"
                        f"已用 completion_tokens={consumed}"
                        + (f"，其中推理 {reasoning_tokens}" if reasoning_tokens else "")
                        + "）。该模型可能为推理模型，"
                        "需要更大的 max_tokens 才能产出正文。"
                    ),
                    request_body=body,
                )
            return LlmResult(
                ok=False,
                latency_ms=latency,
                raw=raw,
                usage=usage,
                finish_reason=finish_reason,
                error="响应中未找到 choices[0].message.content",
                retryable=False,
                request_body=body,
            )

        # content 为空字符串且被截断，同样按预算不足处理
        if not text.strip() and finish_reason == "length":
            return LlmResult(
                ok=False,
                latency_ms=latency,
                raw=raw,
                usage=usage,
                finish_reason=finish_reason,
                reasoning_tokens=reasoning_tokens,
                truncated=True,
                retryable=True,
                error="输出为空且被 token 上限截断，需要更大的 max_tokens。",
                request_body=body,
            )

        # 有正文但被 token 上限截断：这仍是一次"不完整"的回答。
        # 必须如实标记，否则截断的半句话会被当成完整论点使用（会误导用户）。
        if finish_reason == "length" and text.strip():
            return LlmResult(
                ok=True,
                text=text,
                raw=raw,
                latency_ms=latency,
                usage=usage,
                finish_reason=finish_reason,
                reasoning_tokens=reasoning_tokens,
                truncated=True,
                error="回答被 token 上限截断，内容可能不完整",
                request_body=body,
            )

        return LlmResult(
            ok=True,
            text=text,
            raw=raw,
            latency_ms=latency,
            usage=usage,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
            request_body=body,
        )

    # -- 解析 --------------------------------------------------------------

    @staticmethod
    def extract_text(raw: Any) -> str | None:
        """从响应中提取正文。兼容若干常见变体。"""
        if not isinstance(raw, dict):
            return None
        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str):
                        return content
                    # 部分实现返回分段 content
                    if isinstance(content, list):
                        parts = [
                            str(p.get("text", ""))
                            for p in content
                            if isinstance(p, dict)
                        ]
                        joined = "".join(parts)
                        if joined:
                            return joined
                # 兼容旧式 text 字段
                if isinstance(first.get("text"), str):
                    return first["text"]
        # 少数网关直接给 content
        if isinstance(raw.get("content"), str):
            return raw["content"]
        return None

    @staticmethod
    def extract_usage(raw: Any) -> dict[str, Any]:
        """提取 usage；缺失时返回空字典（由上层决定是否估算）。"""
        if not isinstance(raw, dict):
            return {}
        usage = raw.get("usage")
        if not isinstance(usage, dict):
            return {}
        prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
        completion = usage.get("completion_tokens", usage.get("output_tokens"))
        total = usage.get("total_tokens")
        if total is None and (prompt is not None or completion is not None):
            total = int(prompt or 0) + int(completion or 0)
        out: dict[str, Any] = {}
        if prompt is not None:
            out["prompt_tokens"] = int(prompt)
        if completion is not None:
            out["completion_tokens"] = int(completion)
        if total is not None:
            out["total_tokens"] = int(total)
        return out

    @staticmethod
    def extract_finish_reason(raw: Any) -> str:
        """提取结束原因：stop / length / content_filter 等。"""
        if not isinstance(raw, dict):
            return ""
        choices = raw.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            return str(choices[0].get("finish_reason") or "")
        return ""

    @staticmethod
    def extract_reasoning_tokens(raw: Any) -> int:
        """提取推理模型在 reasoning 上消耗的 token（上游可能不提供）。"""
        if not isinstance(raw, dict):
            return 0
        usage = raw.get("usage")
        if not isinstance(usage, dict):
            return 0
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            value = details.get("reasoning_tokens")
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return 0
        return 0

    @staticmethod
    def _read_http_error(exc: urllib.error.HTTPError) -> str:
        """从 HTTPError 中尽量读出可读的错误正文。"""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:
            return exc.reason or "无正文"
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    return str(err.get("message") or err)
                if err:
                    return str(err)
                if data.get("message"):
                    return str(data["message"])
        except json.JSONDecodeError:
            pass
        return raw[:500] or (exc.reason or "无正文")

    # -- 带重试的调用 ------------------------------------------------------

    def chat_with_retry(
        self,
        messages: list[ChatMessage],
        *,
        max_retries: int = 3,
        cancel_event: Any = None,
        on_retry: Any = None,
        auto_expand_tokens: bool = True,
        token_ceiling: int = 32768,
        backoff_max: float | None = None,
    ) -> LlmResult:
        """带指数退避的调用。仅对 retryable 错误重试。

        针对推理模型的特例：若因 token 上限被截断（truncated），
        则自动放大 max_tokens 后重试——这是唯一有意义的恢复手段。

        cancel_event 置位时立即放弃，保证停止响应及时。
        on_retry(attempt, wait_seconds, error)：重试回调，供界面展示。
        backoff_max：退避封顶秒数（指数退避 1,2,4,... 不超过该值）；
        0/None 时使用旧默认 16。防止网关持续不可用时无限退避拖死系统。
        """
        attempt = 0
        last = LlmResult(ok=False, error="未执行")
        original_max_tokens = int(self.config.max_tokens or 2048)
        expanded = original_max_tokens
        backoff_cap = float(backoff_max) if backoff_max and backoff_max > 0 else 0.0
        try:
            while attempt <= max_retries:
                if cancel_event is not None and cancel_event.is_set():
                    return LlmResult(ok=False, error="已取消", retryable=False)
                last = self.chat(messages, cancel_event=cancel_event)

                # 完整成功：直接返回
                if last.ok and not last.truncated:
                    return last

                # 有正文但被截断：优先尝试放大 token 重新生成完整回答；
                # 若已无法放大或已达重试上限，则接受当前内容（上层会标注不完整）。
                if last.ok and last.truncated:
                    if (auto_expand_tokens and attempt < max_retries):
                        new_value = min(expanded * 2, token_ceiling)
                        if new_value > expanded:
                            expanded = new_value
                            self.config.max_tokens = expanded
                            if on_retry is not None:
                                try:
                                    on_retry(attempt + 1, 0,
                                             f"回答被截断，已提升 max_tokens 至 {expanded}")
                                except Exception:
                                    pass
                            attempt += 1
                            continue
                    return last

                if not last.retryable or attempt >= max_retries:
                    return last

                if last.truncated and auto_expand_tokens:
                    # token 预算不足：翻倍并重试，直到天花板
                    new_value = min(expanded * 2, token_ceiling)
                    if new_value <= expanded:
                        return last  # 已到天花板，无法再扩大
                    expanded = new_value
                    self.config.max_tokens = expanded
                    if on_retry is not None:
                        try:
                            on_retry(attempt + 1, 0,
                                     f"{last.error} 已自动提升 max_tokens 至 {expanded}")
                        except Exception:
                            pass
                    attempt += 1
                    continue

                # 指数退避：1,2,4,8,16...(默认上限 16s)；配置可抬高/压低封顶
                wait = min(2 ** attempt, 16)
                if backoff_cap > 0:
                    wait = min(wait, backoff_cap)
                if on_retry is not None:
                    try:
                        on_retry(attempt + 1, wait, last.error)
                    except Exception:
                        pass
                # 分段等待，保证停止信号能被及时响应
                self._sleep_interruptible(wait, cancel_event)
                attempt += 1
            return last
        finally:
            # 恢复原始配置，避免影响后续调用与日志中的参数记录
            self.config.max_tokens = original_max_tokens

    @staticmethod
    def _sleep_interruptible(seconds: float, cancel_event: Any) -> None:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                return
            time.sleep(min(0.1, max(0.0, deadline - time.time())))

    # -- 模型列表 ----------------------------------------------------------

    def list_models(self, timeout: float = 15.0) -> LlmResult:
        """拉取该端点支持的模型列表（OpenAI 兼容 GET /models）。

        返回 LlmResult：
        - ok=True 时，raw 为 sorted 后的模型 id 列表（list[str]）；
        - ok=False 时，error 为可读错误信息，raw 可能为原始响应。
        """
        base = (self.config.base_url or "").strip().rstrip("/")
        if not base:
            return LlmResult(ok=False, error="未配置接口地址（base_url）")
        url = base if base.endswith("/models") else f"{base}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")

        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            return LlmResult(
                ok=False,
                latency_ms=int((time.time() - started) * 1000),
                error=f"HTTP {exc.code}: {self._read_http_error(exc)}",
                raw=None,
            )
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            return LlmResult(
                ok=False,
                latency_ms=int((time.time() - started) * 1000),
                error=f"连接失败: {exc}",
            )
        except Exception as exc:
            return LlmResult(
                ok=False,
                latency_ms=int((time.time() - started) * 1000),
                error=f"未知错误: {exc}",
            )

        latency = int((time.time() - started) * 1000)
        try:
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            return LlmResult(
                ok=False,
                latency_ms=latency,
                error=f"响应不是合法 JSON: {exc}",
            )

        models = self.extract_models(data)
        if not models:
            return LlmResult(
                ok=False,
                latency_ms=latency,
                error="响应中未找到模型列表（data[].id 字段为空）。",
                raw=data,
            )
        return LlmResult(ok=True, latency_ms=latency, raw=sorted(models))

    @staticmethod
    def extract_models(raw: Any) -> list[str]:
        """从 GET /models 的响应中提取模型 id 列表。

        兼容 OpenAI 标准（data[].id）与少数变体：
        - data 为 ["id1", "id2"] 的简化数组；
        - 顶层 keys 即模型名（个别网关实现）。
        """
        if not isinstance(raw, dict):
            return []
        data = raw.get("data")
        if isinstance(data, list):
            ids: list[str] = []
            for item in data:
                if isinstance(item, str):
                    ids.append(item)
                elif isinstance(item, dict):
                    mid = item.get("id")
                    if isinstance(mid, str) and mid:
                        ids.append(mid)
            return [i for i in ids if i.strip()]
        # 顶层映射变体：{"deepseek-r1": {...}, ...}
        try:
            keys = [k for k in raw.keys() if isinstance(k, str) and k.strip()]
            # 排除纯元数据键
            meta = {"object", "data", "error", "message", "status", "success"}
            keys = [k for k in keys if k not in meta]
        except Exception:
            keys = []
        return keys

    # -- 连接测试 ----------------------------------------------------------

    def test_connection(self, timeout: float = 20.0) -> LlmResult:
        """用一条最小请求验证配置是否可用。

        注意 max_tokens 的取值：不能设得太小。推理模型会先把预算花在
        reasoning 上，若上限过小会导致 content 为空，从而把"连接正常"
        误报成失败。这里给 512，足以让推理模型产出正文，代价也很小。
        """
        messages = [
            ChatMessage(role="system", content="你是连接测试助手，只需简短回应。"),
            ChatMessage(role="user", content="请回复：OK"),
        ]
        original = self.config.max_tokens
        try:
            self.config.max_tokens = min(int(original or 512), 512)
            result = self.chat(messages, timeout=timeout)
        finally:
            self.config.max_tokens = original

        # 连接测试的目的是"能不能通"，而不是"回答完不完整"。
        # 只要拿到了 HTTP 响应并解析成功，即使正文被截断，
        # 也说明端点、鉴权、模型名都是可用的。
        if not result.ok and result.truncated:
            return LlmResult(
                ok=True,
                text=result.text or "（连接正常；响应被 token 上限截断，属正常现象）",
                raw=result.raw,
                latency_ms=result.latency_ms,
                usage=result.usage,
                finish_reason=result.finish_reason,
                truncated=True,
                error="",
            )
        return result

    def describe(self) -> str:
        """安全描述（密钥脱敏）。"""
        return (
            f"{self.config.model or '未配置模型'}"
            f" @ {self.config.chat_url or '未配置地址'}"
            f" (key={mask_secret(self.config.api_key) or '无'})"
        )
