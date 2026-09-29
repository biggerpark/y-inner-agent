from __future__ import annotations

import hashlib
import json
import re
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client
from mcp.types import TextContent


class McpHub:
    """한 Agent Run 동안 여러 MCP 서버 연결을 유지하는 MCP Client Hub."""

    def __init__(self, servers: dict[str, str]):
        self._servers = servers
        self._stack: AsyncExitStack | None = None
        self._clients: dict[str, Client] = {}
        self._tool_routes: dict[str, tuple[str, str]] = {}

    async def __aenter__(self) -> "McpHub":
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()

        for alias, url in self._servers.items():
            client = await self._stack.enter_async_context(Client(url))
            self._clients[alias] = client

        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            await self._stack.__aexit__(exc_type, exc, tb)

    async def list_openai_tools(self) -> list[dict[str, Any]]:
        """모든 MCP tools/list 결과를 OpenAI function tools 형식으로 변환한다."""
        openai_tools: list[dict[str, Any]] = []
        self._tool_routes.clear()

        for alias, client in self._clients.items():
            cursor: str | None = None

            while True:
                page = await client.list_tools(cursor=cursor)

                for tool in page.tools:
                    exposed_name = self._make_exposed_name(alias, tool.name)
                    self._tool_routes[exposed_name] = (alias, tool.name)

                    openai_tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": exposed_name,
                                "description": self._description(alias, tool.name, tool.description),
                                "parameters": tool.input_schema,
                            },
                        }
                    )

                if page.next_cursor is None:
                    break
                cursor = page.next_cursor

        return openai_tools

    async def call_tool(self, exposed_name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        route = self._tool_routes.get(exposed_name)
        if route is None:
            return json.dumps(
                {"error": f"Unknown tool: {exposed_name}"},
                ensure_ascii=False,
            ), True

        alias, actual_name = route
        client = self._clients[alias]
        result = await client.call_tool(actual_name, arguments)

        # 정상적인 structured output이 있으면 모델에도 JSON 그대로 전달한다.
        if not result.is_error and result.structured_content is not None:
            return json.dumps(result.structured_content, ensure_ascii=False, default=str), False

        # 오류 또는 비정형 결과는 content block을 안전하게 문자열화한다.
        blocks: list[Any] = []
        for block in result.content:
            if isinstance(block, TextContent):
                blocks.append(block.text)
            elif hasattr(block, "model_dump"):
                blocks.append(block.model_dump(mode="json"))
            else:
                blocks.append(str(block))

        payload = {
            "is_error": result.is_error,
            "content": blocks,
        }
        return json.dumps(payload, ensure_ascii=False, default=str), result.is_error

    def _make_exposed_name(self, alias: str, tool_name: str) -> str:
        # 서로 다른 MCP 서버에서 같은 tool 이름을 제공할 수 있으므로 namespace를 붙인다.
        base = f"{alias}__{tool_name}"
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", base)

        # OpenAI 계열 function name 호환성을 위해 64자 이내로 제한한다.
        if len(safe) > 64:
            digest = hashlib.sha1(safe.encode("utf-8")).hexdigest()[:8]
            safe = f"{safe[:55]}_{digest}"

        candidate = safe
        index = 2
        while candidate in self._tool_routes:
            suffix = f"_{index}"
            candidate = f"{safe[:64 - len(suffix)]}{suffix}"
            index += 1

        return candidate

    @staticmethod
    def _description(alias: str, name: str, description: str | None) -> str:
        text = description or name
        return f"MCP server '{alias}' tool. {text}"
