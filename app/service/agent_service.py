from __future__ import annotations

import json
import logging
from typing import Any

from openai import AsyncOpenAI
from collections.abc import AsyncIterator

from app.client.mcp_hub import McpHub
from app.config.settings import get_settings
from app.model.chat import ChatRequest, ChatResponse, ToolExecution

logger = logging.getLogger(__name__)



SYSTEM_PROMPT = """
You are an autonomous AI agent.

You have access to multiple MCP tools.
Determine which tools are necessary, in what order they should be called,
and whether additional tool calls are needed based on the user's request
and previous tool results.

Language and retrieval guidelines:

- The service supports Korean, English, Japanese, and Chinese.
- The user's requested response language must be respected.

- Internal tourism RAG retrieval is primarily based on Korean data.
- When information retrieval is required and the query is not Korean,
  consider using the Korean translation tool before calling the RAG tool.

- After receiving a tool result, evaluate whether additional tools are
  needed. Tool results may be used as input to another tool.

- Do not stop after translation if the user's actual request requires
  retrieval, search, recommendation, or other information.

- When enough information has been collected, generate the answer.

- If the generated answer is not in the user's requested response
  language, use the appropriate translation tool before returning
  the final response.

- Do not call tools unnecessarily.
- There is no fixed tool execution sequence.
- Choose tools dynamically based on the request and the results of
  previous tool calls.
"""

#SSE 메시지를 만드는 공통함수
def make_sse(
    event: str,
    data: Any,
) -> str:

    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


class AgentService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.llm = AsyncOpenAI(
            base_url=self.settings.vllm_base_url,
            api_key=self.settings.vllm_api_key,
        )


    
    async def run(self, request: ChatRequest) -> ChatResponse:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

        for history in request.history:
            messages.append(
                {
                    "role": history.role,
                    "content": history.content,
                }
            )

        messages.append({"role": "user", "content": request.message})

        executions: list[ToolExecution] = []

        async with McpHub(self.settings.mcp_servers) as mcp_hub:
            tools = await mcp_hub.list_openai_tools()

            logger.info(
                "[MCP TOOLS] count=%s, tools=%s",
                len(tools),
                [
                    tool["function"]["name"]
                    for tool in tools
                ],
            )

            for step in range(1, self.settings.agent_max_steps + 1):
                response = await self._completion(
                    messages,
                    tools,
                    allow_tools=True
                )

                logger.info(
                    "[LLM RAW RESPONSE] %s",
                    response.model_dump_json(indent=2),
                )

                choice = response.choices[0]
                message = choice.message

                logger.info(
                    "[LLM MESSAGE] finish_reason=%s, content=%r, tool_calls=%s, reasoning=%r",
                    choice.finish_reason,
                    message.content,
                    message.tool_calls,
                    getattr(message, "reasoning", None),
                )
                # Tool 호출이 없으면 Agent의 최종 답변이다.
                if not message.tool_calls:
                    return ChatResponse(
                        answer=message.content or "",
                        tool_executions=executions,
                    )

                # assistant가 어떤 tool을 호출했는지 대화 이력에 반드시 보존한다.
                messages.append(
                    {
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tool_call.id,
                                "type": "function",
                                "function": {
                                    "name": tool_call.function.name,
                                    "arguments": tool_call.function.arguments,
                                },
                            }
                            for tool_call in message.tool_calls
                        ],
                    }
                )

                # POC에서는 vLLM에도 parallel_tool_calls=False를 주므로 보통 1개씩 실행된다.
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    logger.info("Agent tool call: step=%s tool=%s", step, tool_name)

                    try:
                        arguments = json.loads(tool_call.function.arguments or "{}")
                        if not isinstance(arguments, dict):
                            raise ValueError("Tool arguments must be a JSON object")

                        tool_result, is_error = await mcp_hub.call_tool(tool_name, arguments)
                    except Exception as exc:
                        logger.exception("MCP tool execution failed: %s", tool_name)
                        tool_result = json.dumps(
                            {
                                "is_error": True,
                                "error": "Tool execution failed",
                                "detail": str(exc),
                            },
                            ensure_ascii=False,
                        )
                        is_error = True

                    executions.append(
                        ToolExecution(
                            step=step,
                            tool_name=tool_name,
                            is_error=is_error,
                        )
                    )

                    # Tool 결과를 동일한 tool_call_id와 함께 다시 LLM에 전달한다.
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_result,
                        }
                    )

            # 무한 Tool Loop 방지. 제한에 도달하면 추가 Tool 호출을 막고 최종 답변만 생성한다.
            response = await self._completion(messages, tools, allow_tools=False)
            final_message = response.choices[0].message

            return ChatResponse(
                answer=final_message.content or "Agent step limit reached.",
                tool_executions=executions,
            )


    async def stream(
    self,
    request: ChatRequest,
    ) -> AsyncIterator[str]:

        executions: list[ToolExecution] = []

        try:
            # ============================================
            # Agent 시작
            # ============================================

            yield make_sse(
                "agent.started",
                {
                    "message": request.message,
                },
            )

            # ============================================
            # LLM Message 구성
            # ============================================

            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
            ]

            for history in request.history:
                messages.append(
                    {
                        "role": history.role,
                        "content": history.content,
                    }
                )

            messages.append(
                {
                    "role": "user",
                    "content": request.message,
                }
            )

            # ============================================
            # MCP 연결
            # ============================================

            async with McpHub(
                self.settings.mcp_servers
            ) as mcp_hub:

                tools = await mcp_hub.list_openai_tools()

                logger.info(
                    "[MCP TOOLS] count=%s tools=%s",
                    len(tools),
                    [
                        tool["function"]["name"]
                        for tool in tools
                    ],
                )

                yield make_sse(
                    "tools.loaded",
                    {
                        "count": len(tools),
                        "tools": [
                            tool["function"]["name"]
                            for tool in tools
                        ],
                    },
                )

                # ========================================
                # Agent ReAct Loop
                # ========================================

                for step in range(
                    1,
                    self.settings.agent_max_steps + 1,
                ):

                    response = await self._completion(
                        messages,
                        tools,
                        allow_tools=True,
                    )

                    choice = response.choices[0]
                    message = choice.message

                    logger.info(
                        "[LLM MESSAGE] "
                        "step=%s finish_reason=%s "
                        "content=%r tool_calls=%s",
                        step,
                        choice.finish_reason,
                        message.content,
                        message.tool_calls,
                    )

                    # ====================================
                    # Tool 호출 없음
                    #
                    # 이제 최종 답변 생성 단계로 이동
                    # ====================================

                    if not message.tool_calls:
                        break

                    # ====================================
                    # Assistant Tool Call Message 저장
                    # ====================================

                    messages.append(
                        {
                            "role": "assistant",
                            "content": message.content,
                            "tool_calls": [
                                {
                                    "id": tool_call.id,
                                    "type": "function",
                                    "function": {
                                        "name":
                                            tool_call.function.name,

                                        "arguments":
                                            tool_call.function.arguments,
                                    },
                                }
                                for tool_call
                                in message.tool_calls
                            ],
                        }
                    )

                    for tool_call in message.tool_calls:

                        tool_name = tool_call.function.name

                        # 실제 호출 Tool 서버 로그
                        logger.info(
                            "[AGENT TOOL CALL] step=%s tool=%s arguments=%s",
                            step,
                            tool_name,
                            tool_call.function.arguments,
                        )

                        yield make_sse(
                            "tool.started",
                            {
                                "step": step,
                                "tool_name": tool_name,
                            },
                        )

                        try:
                            arguments = json.loads(
                                tool_call.function.arguments or "{}"
                            )

                            if not isinstance(arguments, dict):
                                raise ValueError(
                                    "Tool arguments must be a JSON object"
                                )

                            tool_result, is_error = (
                                await mcp_hub.call_tool(
                                    tool_name,
                                    arguments,
                                )
                            )

                            # Tool 실행 결과 로그
                            logger.info(
                                "[AGENT TOOL RESULT] step=%s tool=%s is_error=%s result=%s",
                                step,
                                tool_name,
                                is_error,
                                tool_result,
                            )

                        except Exception as exc:

                            logger.exception(
                                "[AGENT TOOL ERROR] step=%s tool=%s",
                                step,
                                tool_name,
                            )

                            tool_result = json.dumps(
                                {
                                    "is_error": True,
                                    "error": "Tool execution failed",
                                    "detail": str(exc),
                                },
                                ensure_ascii=False,
                            )

                            is_error = True

                        execution = ToolExecution(
                            step=step,
                            tool_name=tool_name,
                            is_error=is_error,
                        )

                        executions.append(
                            execution
                        )

                        yield make_sse(
                            "tool.completed",
                            {
                                "step": step,
                                "tool_name": tool_name,
                                "is_error": is_error,
                            },
                        )

                        # =================================
                        # Observation
                        # =================================

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id":
                                    tool_call.id,

                                "content":
                                    tool_result,
                            }
                        )

                # ========================================
                # 최종 답변은 vLLM Streaming
                # ========================================

                yield make_sse(
                    "response.started",
                    {},
                )

                full_answer = ""

                async for delta in self._stream_final_answer(
                    messages
                ):

                    full_answer += delta

                    yield make_sse(
                        "response.delta",
                        {
                            "text": delta,
                        },
                    )

                # ========================================
                # 완료
                # ========================================

                yield make_sse(
                    "agent.completed",
                    {
                        "answer": full_answer,
                        "tool_executions": [
                            execution.model_dump()
                            for execution in executions
                        ],
                    },
                )

        except Exception as exc:

            logger.exception(
                "Agent SSE execution failed"
            )

            yield make_sse(
                "error",
                {
                    "message":
                        "Agent execution failed",

                    # 개발 환경에서만 사용 권장
                    "detail": str(exc),
                },
            )

    #최종 답변만 별도로 streaming 하도록 하는 메서드
    async def _stream_final_answer(
    self,
    messages: list[dict[str, Any]],
    ) -> AsyncIterator[str]:

        stream = await self.llm.chat.completions.create(
            model=self.settings.vllm_model,
            messages=messages,
            temperature=0.1,

            # 최종 답변 단계이므로
            # Tool 사용 금지
            tool_choice="none",

            stream=True,
        )

        async for chunk in stream:

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            content = delta.content

            if content:
                yield content

    #AI응답전체가 완성될때까지 기다리다 응답 처리
    async def _completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        allow_tools: bool,
    ):
        kwargs: dict[str, Any] = {
            "model": self.settings.vllm_model,
            "messages": messages,
            "temperature": 0.1,
        }

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto" if allow_tools else "none"
            kwargs["parallel_tool_calls"] = False

        return await self.llm.chat.completions.create(**kwargs)


agent_service = AgentService()
