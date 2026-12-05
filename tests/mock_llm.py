"""Mock OpenAI 兼容模型服务，用于离线测试。

能力：
- 实现 /v1/chat/completions，返回可预期的回答
- 支持故障剧本（超时 / 500 / 429 / 畸形 JSON / 空响应 / 断连）
- 记录收到的全部请求，便于断言"提示词是否完整送达"

不依赖任何第三方库。
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class MockState:
    """跨请求共享的状态。"""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        #: 故障剧本：按调用序号依次生效；为空表示正常
        self.failures: list[str] = []
        self.call_count = 0
        #: 固定延迟（秒），用于测试停止的及时性
        self.delay = 0.0
        #: 回复前缀，便于识别是 A 还是 B
        self.tag = "MOCK"
        #: 模拟推理模型 token 耗尽：返回 finish_reason=length 且 content=null
        self.force_truncated = False
        #: 触发截断的 max_tokens 阈值（小于该值即截断）
        self.truncate_below = 256

    def next_failure(self) -> str | None:
        with self.lock:
            self.call_count += 1
            if not self.failures:
                return None
            return self.failures.pop(0)

    def record(self, body: dict[str, Any]) -> None:
        with self.lock:
            self.requests.append(body)


class MockHandler(BaseHTTPRequestHandler):
    state: MockState  # 由外部注入

    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # 静音
        pass

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": {"message": "请求体不是合法 JSON"}})
            return

        self.state.record(body)

        if self.state.delay:
            time.sleep(self.state.delay)

        failure = self.state.next_failure()
        if failure == "timeout":
            # 保持连接不响应，触发客户端超时
            time.sleep(30)
            return
        if failure == "disconnect":
            # 直接粗暴断开
            try:
                self.connection.close()
            except OSError:
                pass
            return
        if failure == "500":
            self._send_json(500, {"error": {"message": "模拟服务端错误"}})
            return
        if failure == "429":
            self._send_json(429, {"error": {"message": "模拟限流"}})
            return
        if failure == "badjson":
            data = b"this is not json at all"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if failure == "empty":
            self._send_json(200, {
                "id": "mock", "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
            })
            return

        # ---- 推理模型 token 耗尽模拟 ----
        # 真实场景：推理模型把 max_tokens 全花在 reasoning 上，
        # 导致 content 为 null、finish_reason 为 length。
        if self.state.force_truncated:
            max_tok = int(body.get("max_tokens", 0) or 0)
            # max_tokens 足够大时视为"放大后成功"，恢复正常响应
            if max_tok < self.state.truncate_below:
                self._send_json(200, {
                    "id": "mock-truncated", "object": "chat.completion",
                    "model": body.get("model", "reasoner"),
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning": "这是一段消耗了大量 token 的推理过程…",
                        },
                        "finish_reason": "length",
                    }],
                    "usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": max_tok,
                        "total_tokens": 30 + max_tok,
                        "completion_tokens_details": {"reasoning_tokens": max_tok},
                    },
                })
                return

        # ---- 正常响应 ----
        messages = body.get("messages") or []
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        reply = (
            f"[{self.state.tag}] 收到 {len(messages)} 条消息。"
            f"最后一条指令摘要：{last_user[:40]}"
        )
        payload = {
            "id": "mock-completion",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "mock-model"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": max(1, prompt_chars // 4),
                "completion_tokens": max(1, len(reply) // 4),
                "total_tokens": max(1, prompt_chars // 4) + max(1, len(reply) // 4),
            },
        }
        self._send_json(200, payload)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send_json(200, {
                "object": "list",
                "data": [{"id": "mock-model", "object": "model"}],
            })
            return
        self._send_json(404, {"error": {"message": "not found"}})


class MockServer:
    """可启停的 Mock 服务。"""

    def __init__(self, *, portrait: int = 0) -> None:
        self.state = MockState()
        handler = type("BoundHandler", (MockHandler,), {"state": self.state})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", portrait), handler)
        self.port = self.httpd.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> "MockServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def free_port() -> int:
    """取一个空闲端口。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
