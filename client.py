"""记忆服务的可复用 HTTP 客户端，以及可选的终端对话入口。

调用方只需提供 thread_id 与问题；HTTP 状态、JSON 体和 SSE 帧格式由本模块消化。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from typing import Any

import httpx


class MemoryAgentClient:
    """对已启动的记忆服务发问答；同一实例复用连接，普通与流式语义与 HTTP API 一致。

    失败时上抛 httpx 异常或 RuntimeError，由调用方决定重试或结束，本类不吞掉错误。
    """

    # 服务根地址，不含尾斜杠；路径固定拼到 /agent/invoke 与 /agent/stream。
    base_url: str
    # 底层会话；关闭客户端时释放连接池。
    _http: httpx.Client

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: httpx.Timeout | float | None = None,
    ) -> None:
        """绑定服务地址。默认无读超时，适合本地慢模型；可传入 httpx.Timeout 收紧连接等待。"""
        self.base_url = base_url.rstrip("/")
        if timeout is None:
            timeout = httpx.Timeout(None, connect=10.0)
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        """释放连接池；关闭后不应再调用 invoke/stream。"""
        self._http.close()

    def __enter__(self) -> MemoryAgentClient:
        """支持 with 语句，退出时自动 close。"""
        return self

    def __exit__(self, *_exc: object) -> None:
        """上下文退出时关闭底层会话。"""
        self.close()

    def invoke(self, question: str, thread_id: str) -> str:
        """阻塞直到本轮归档完成，返回最终答复文本。"""
        response = self._http.post(
            "/agent/invoke",
            json={"thread_id": thread_id, "question": question},
        )
        response.raise_for_status()
        return response.json()["answer"]

    def stream(
        self, question: str, thread_id: str
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """按服务端顺序产出 (事件名, 数据)，事件名与 README 一致：token / event / answer / error。

        调用方必须消费完迭代器，否则流连接可能未正常关闭。
        """
        with self._http.stream(
            "POST",
            "/agent/stream",
            json={"thread_id": thread_id, "question": question},
        ) as response:
            response.raise_for_status()
            yield from self._iter_sse_frames(response)

    def _iter_sse_frames(
        self, response: httpx.Response
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """把 SSE 文本行聚合成完整帧；空行结束一帧，忽略注释行。"""
        event_name = "message"
        data_lines: list[str] = []
        for line in response.iter_lines():
            if line.startswith(":"):
                continue
            if line == "":
                if data_lines:
                    yield event_name, json.loads("\n".join(data_lines))
                event_name = "message"
                data_lines = []
                continue
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_lines.append(line.removeprefix("data:").lstrip())
        if data_lines:
            yield event_name, json.loads("\n".join(data_lines))


def _run_chat_loop(client: MemoryAgentClient, thread_id: str, mode: str) -> None:
    """在终端循环提问；空行或 quit/exit 退出。单轮失败打印后继续，不中断整场对话。"""
    print(
        f"记忆对话 | mode={mode} | thread_id={thread_id} | 空行或 quit 退出",
        file=sys.stderr,
    )
    while True:
        try:
            question = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if not question or question.lower() in {"quit", "exit"}:
            break
        try:
            if mode == "invoke":
                answer = client.invoke(question, thread_id)
                print(f"助手> {answer}")
            else:
                print("助手> ", end="", flush=True)
                for event_name, payload in client.stream(question, thread_id):
                    if event_name == "token":
                        print(payload["text"], end="", flush=True)
                    elif event_name == "event":
                        print(
                            f"\n[{payload['kind']}] {payload['name']} {payload['phase']}",
                            file=sys.stderr,
                        )
                    elif event_name == "answer":
                        print()
                        print(f"(完整答复) {payload['answer']}", file=sys.stderr)
                    elif event_name == "error":
                        print()
                        print(f"错误: {payload}", file=sys.stderr)
        except (httpx.HTTPError, KeyError, json.JSONDecodeError, RuntimeError) as error:
            print(f"本轮失败: {error}", file=sys.stderr)


def main() -> None:
    """解析命令行并进入对话循环；默认连本机 8000 端口的普通模式。"""
    parser = argparse.ArgumentParser(description="记忆服务终端对话客户端")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="记忆服务根地址",
    )
    parser.add_argument(
        "--thread-id",
        default="cli",
        help="会话标识，复用同一值可续接上下文",
    )
    parser.add_argument(
        "--mode",
        choices=("invoke", "stream"),
        default="invoke",
        help="invoke=整轮返回；stream=边收边打字",
    )
    arguments = parser.parse_args()
    with MemoryAgentClient(arguments.base_url) as client:
        _run_chat_loop(client, arguments.thread_id, arguments.mode)


if __name__ == "__main__":
    main()
