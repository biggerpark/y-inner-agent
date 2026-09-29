from __future__ import annotations

import hashlib
import json
import re

from contextlib import AsyncExitStack
from typing import Any

from mcp import Client
from mcp.types import TextContent


class McpHub:
    """
    한 Agent Run 동안 여러 MCP 서버 연결을 유지하는
    MCP Client Hub.

    역할:
    - 여러 MCP Server 연결 관리
    - MCP tools/list 조회
    - Responses API Function Tool Schema 변환
    - Agent에서 노출된 Tool 이름과 실제 MCP Tool 매핑
    - MCP Tool 실행 및 결과 JSON 변환
    """

    def __init__(
        self,
        servers: dict[str, str],
    ):
        self._servers = servers

        self._stack: AsyncExitStack | None = None

        self._clients: dict[
            str,
            Client,
        ] = {}

        # Agent에 노출된 Tool 이름
        #
        # exposed_name
        #   ↓
        # (MCP 서버 alias, 실제 tool name)
        self._tool_routes: dict[
            str,
            tuple[str, str],
        ] = {}


    async def __aenter__(
        self,
    ) -> "McpHub":
        """
        설정된 모든 MCP Server에 연결한다.
        """

        self._stack = AsyncExitStack()

        await self._stack.__aenter__()

        for alias, url in self._servers.items():

            client = await self._stack.enter_async_context(
                Client(url)
            )

            self._clients[alias] = client

        return self


    async def __aexit__(
        self,
        exc_type,
        exc,
        tb,
    ) -> None:
        """
        Agent 실행이 끝나면 연결된 MCP Client를 정리한다.
        """

        if self._stack is not None:

            await self._stack.__aexit__(
                exc_type,
                exc,
                tb,
            )


    async def list_openai_tools(
        self,
    ) -> list[dict[str, Any]]:
        """
        모든 MCP Server의 tools/list 결과를 조회하고
        OpenAI Responses API Function Tool 형식으로 변환한다.

        Responses API Tool 형식:

        {
            "type": "function",
            "name": "...",
            "description": "...",
            "parameters": {...}
        }
        """

        openai_tools: list[
            dict[str, Any]
        ] = []

        # Agent Run마다 Tool Route 재구성
        self._tool_routes.clear()

        for alias, client in self._clients.items():

            cursor: str | None = None

            while True:

                page = await client.list_tools(
                    cursor=cursor
                )

                for tool in page.tools:

                    # 여러 MCP Server에서 동일한 Tool 이름을
                    # 사용할 수 있으므로 namespace를 붙인다.
                    exposed_name = (
                        self._make_exposed_name(
                            alias,
                            tool.name,
                        )
                    )

                    # Agent에 노출되는 Tool 이름과
                    # 실제 MCP Tool을 연결한다.
                    self._tool_routes[
                        exposed_name
                    ] = (
                        alias,
                        tool.name,
                    )

                    # Responses API Function Tool Schema
                    openai_tools.append(
                        {
                            "type":
                                "function",

                            "name":
                                exposed_name,

                            "description":
                                self._description(
                                    alias,
                                    tool.name,
                                    tool.description,
                                ),

                            "parameters":
                                (
                                    tool.input_schema
                                    or {
                                        "type":
                                            "object",

                                        "properties":
                                            {},
                                    }
                                ),
                        }
                    )

                # 다음 페이지가 없으면 종료
                if page.next_cursor is None:
                    break

                cursor = page.next_cursor

        return openai_tools


    async def call_tool(
        self,
        exposed_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, bool]:
        """
        Agent가 요청한 Tool 이름을 실제 MCP Server/Tool로 매핑하여 실행한다.

        반환값:
        - Tool 결과 JSON 문자열
        - 오류 여부
        """

        route = self._tool_routes.get(
            exposed_name
        )

        if route is None:

            return (
                json.dumps(
                    {
                        "error":
                            f"Unknown tool: "
                            f"{exposed_name}"
                    },
                    ensure_ascii=False,
                ),
                True,
            )

        alias, actual_name = route

        client = self._clients[
            alias
        ]

        result = await client.call_tool(
            actual_name,
            arguments,
        )

        # -------------------------------------------------------------
        # MCP structuredContent가 있으면
        # JSON 그대로 LLM에 전달
        # -------------------------------------------------------------

        if (
            not result.is_error
            and result.structured_content
            is not None
        ):

            return (
                json.dumps(
                    result.structured_content,
                    ensure_ascii=False,
                    default=str,
                ),
                False,
            )

        # -------------------------------------------------------------
        # structuredContent가 없는 경우
        # content block을 문자열/JSON 형태로 변환
        # -------------------------------------------------------------

        blocks: list[Any] = []

        for block in result.content:

            if isinstance(
                block,
                TextContent,
            ):
                blocks.append(
                    block.text
                )

            elif hasattr(
                block,
                "model_dump",
            ):
                blocks.append(
                    block.model_dump(
                        mode="json"
                    )
                )

            else:
                blocks.append(
                    str(block)
                )

        payload = {
            "is_error":
                result.is_error,

            "content":
                blocks,
        }

        return (
            json.dumps(
                payload,
                ensure_ascii=False,
                default=str,
            ),
            result.is_error,
        )


    def _make_exposed_name(
        self,
        alias: str,
        tool_name: str,
    ) -> str:
        """
        MCP Server alias를 Tool 이름 앞에 붙여
        Agent에서 사용하는 고유 Tool 이름을 만든다.

        예:
        trend + get_trending_places

        →
        trend__get_trending_places
        """

        base = (
            f"{alias}__{tool_name}"
        )

        # OpenAI function name에서 사용할 수 없는
        # 특수문자를 '_'로 변경한다.
        safe = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            base,
        )

        # OpenAI 계열 Function Tool 이름은
        # 최대 64자 이내로 유지한다.
        if len(safe) > 64:

            digest = hashlib.sha1(
                safe.encode("utf-8")
            ).hexdigest()[:8]

            safe = (
                f"{safe[:55]}_"
                f"{digest}"
            )

        candidate = safe

        index = 2

        # 동일 이름이 이미 존재하면
        # suffix를 붙여 중복을 방지한다.
        while (
            candidate
            in self._tool_routes
        ):

            suffix = (
                f"_{index}"
            )

            candidate = (
                f"{safe[
                    :64 - len(suffix)
                ]}"
                f"{suffix}"
            )

            index += 1

        return candidate


    @staticmethod
    def _description(
        alias: str,
        name: str,
        description: str | None,
    ) -> str:
        """
        Agent에게 전달할 Tool description을 생성한다.

        실제 Tool 사용 조건과 반환 데이터에 대한 설명은
        MCP Server Tool description에 작성하는 것을 권장한다.
        """

        text = (
            description
            or name
        )

        return (
            f"MCP server '{alias}' tool. "
            f"{text}"
        )