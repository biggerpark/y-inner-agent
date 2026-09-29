from __future__ import annotations

import json
import logging

from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from app.client.mcp_hub import McpHub
from app.config.settings import get_settings
from app.model.chat import (
    ChatRequest,
    ChatResponse,
    ToolExecution,
    ChatResApiRequest
)


logger = logging.getLogger(__name__)


# =============================================================================
# Agent System Prompt
# =============================================================================

# SYSTEM_PROMPT = """
# You are an autonomous AI agent.

# You have access to multiple MCP tools.
# Determine which tools are necessary, in what order they should be called,
# and whether additional tool calls are needed based on the user's request
# and previous tool results.

# Language and retrieval guidelines:

# - The service supports Korean, English, Japanese, and Chinese.
# - The user's requested response language must be respected.

# - Internal tourism RAG retrieval is primarily based on Korean data.
# - When information retrieval is required and the query is not Korean,
#   consider using the Korean translation tool before calling the RAG tool.

# - After receiving a tool result, evaluate whether additional tools are
#   needed. Tool results may be used as input to another tool.

# - Do not stop after translation if the user's actual request requires
#   retrieval, search, recommendation, or other information.

# - When enough information has been collected, generate the answer.

# - If the generated answer is not in the user's requested response
#   language, use the appropriate translation tool before returning
#   the final response.

# - Do not call tools unnecessarily.
# - There is no fixed tool execution sequence.
# - Choose tools dynamically based on the request and the results of
#   previous tool calls.
# """


# =============================================================================
# SSE Utility
# =============================================================================

def make_sse(
    event: str,
    data: Any,
) -> str:
    """
    Foundi Backend로 전달할 SSE 메시지를 생성한다.

    예:
        event: response.delta
        data: {"text":"제주도"}
    """

    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )


# =============================================================================
# Agent Service
# =============================================================================

class AgentService:

    def __init__(self) -> None:

        self.settings = get_settings()

        # OpenAI-compatible vLLM Client
        #
        # base_url 예:
        # http://192.168.0.230:8000/v1
        #
        # responses.create()를 호출하면 실제 요청은:
        #
        # POST /v1/responses
        #
        # 로 전달된다.
        self.llm = AsyncOpenAI(
            base_url=self.settings.vllm_base_url,
            api_key=self.settings.vllm_api_key,
        )


    # =========================================================================
    # 1. 일반 Chat
    # =========================================================================

    async def run(
        self,
        request: ChatResApiRequest,
    ) -> ChatResponse:
        """
        Streaming 없이 Agent를 실행한다.

        처리 흐름:

        사용자 요청
            ↓
        Responses API
            ↓
        function_call 존재 여부 확인
            ↓
        MCP Tool 실행
            ↓
        function_call_output 전달
            ↓
        다시 Responses API 호출
            ↓
        Tool 호출이 없어질 때까지 반복
            ↓
        최종 answer 반환
        """

        # Responses API에 전달할 conversation item 생성
        input_items = self._build_input_items(
            request
        )

        executions: list[ToolExecution] = []

        async with McpHub(
            self.settings.mcp_servers
        ) as mcp_hub:

            # MCP Tool 목록 조회
            tools = await mcp_hub.list_openai_tools()

            # 기존 Chat Completions Tool Schema를
            # Responses API Tool Schema로 변환
            # tools = self._to_responses_tools(
            #     mcp_tools
            # )

            logger.info(
                "[MCP TOOLS] count=%s, tools=%s",
                len(tools),
                [
                    tool.get("name")
                    for tool in tools
                ],
            )

            # ================================================================
            # Agent ReAct Loop
            # ================================================================

            for step in range(
                1,
                self.settings.agent_max_steps + 1,
            ):

                response = await self._response(
                    request=request,
                    input_items=input_items,
                    tools=tools,
                    allow_tools=True,
                )

                logger.info(
                    "[LLM RAW RESPONSE] %s",
                    response.model_dump_json(
                        indent=2
                    ),
                )

                # Responses API output에서
                # function_call만 추출
                function_calls = self._get_function_calls(
                    response
                )

                logger.info(
                    "[LLM RESPONSE] step=%s outputText=%r functionCalls=%s",
                    step,
                    response.output_text,
                    [
                        tool_call.name
                        for tool_call in function_calls
                    ],
                )

                # ------------------------------------------------------------
                # Tool 호출이 없다면 최종 응답
                # ------------------------------------------------------------

                if not function_calls:

                    return ChatResponse(
                        answer=response.output_text or "",
                        tool_executions=executions,
                    )

                # ------------------------------------------------------------
                # LLM이 생성한 output을 다음 요청 context에 보존
                #
                # function_call뿐 아니라 reasoning item 등이 존재할 수 있어
                # response.output 전체를 보존한다.
                # ------------------------------------------------------------

                self._append_response_output(
                    input_items,
                    response,
                )

                # ------------------------------------------------------------
                # MCP Tool 실행
                # ------------------------------------------------------------

                for tool_call in function_calls:

                    tool_name = tool_call.name

                    logger.info(
                        "[AGENT TOOL CALL] "
                        "step=%s tool=%s arguments=%s",
                        step,
                        tool_name,
                        tool_call.arguments,
                    )

                    try:

                        arguments = json.loads(
                            tool_call.arguments or "{}"
                        )

                        if not isinstance(
                            arguments,
                            dict,
                        ):
                            raise ValueError(
                                "Tool arguments must be "
                                "a JSON object"
                            )

                        tool_result, is_error = (
                            await mcp_hub.call_tool(
                                tool_name,
                                arguments,
                            )
                        )

                    except Exception as exc:

                        logger.exception(
                            "[AGENT TOOL ERROR] "
                            "step=%s tool=%s",
                            step,
                            tool_name,
                        )

                        tool_result = json.dumps(
                            {
                                "is_error": True,
                                "error":
                                    "Tool execution failed",
                                "detail": str(exc),
                            },
                            ensure_ascii=False,
                        )

                        is_error = True

                    # Tool 실행 이력 저장
                    executions.append(
                        ToolExecution(
                            step=step,
                            tool_name=tool_name,
                            is_error=is_error,
                        )
                    )

                    # Tool 결과를 문자열 형태로 정규화
                    output = self._normalize_tool_output(
                        tool_result
                    )

                    # --------------------------------------------------------
                    # Responses API Tool Result
                    #
                    # Chat Completions:
                    #
                    # {
                    #   "role": "tool",
                    #   "tool_call_id": "..."
                    # }
                    #
                    # Responses API:
                    #
                    # {
                    #   "type": "function_call_output",
                    #   "call_id": "...",
                    #   "output": "..."
                    # }
                    # --------------------------------------------------------

                    input_items.append(
                        {
                            "type":
                                "function_call_output",

                            "call_id":
                                tool_call.call_id,

                            "output":
                                output,
                        }
                    )

            # ================================================================
            # Agent 최대 Step 도달
            #
            # 추가 Tool 호출을 막고
            # 현재까지 수집된 정보만 가지고 최종 응답 생성
            # ================================================================

            response = await self._response(
                input_items=input_items,
                tools=tools,
                allow_tools=False,
            )

            return ChatResponse(
                answer=(
                    response.output_text
                    or "Agent step limit reached."
                ),
                tool_executions=executions,
            )


    # =========================================================================
    # 2. Streaming Chat
    # =========================================================================

    async def stream(
        self,
        request: ChatResApiRequest,
    ) -> AsyncIterator[str]:
        """
        Agent Tool 실행 과정은 내부에서 처리하고,
        최종 자연어 응답만 Streaming한다.

        Foundi로 전달하는 SSE 구조는 기존과 동일하다.

        event:
        - agent.started
        - tools.loaded
        - tool.started
        - tool.completed
        - response.started
        - response.delta
        - agent.completed
        - error
        """

        executions: list[ToolExecution] = []

        try:

            # ================================================================
            # Agent 시작
            # ================================================================

            yield make_sse(
                "agent.started",
                {
                    "input": request.input,
                },
            )

            # ================================================================
            # Responses API Input 구성
            # ================================================================

            input_items = self._build_input_items(
                request
            )

            # ================================================================
            # MCP 연결
            # ================================================================

            async with McpHub(
                self.settings.mcp_servers
            ) as mcp_hub:

                # MCP Tool 조회
                tools = (
                    await mcp_hub.list_openai_tools()
                )

                # Responses API Tool 형식으로 변환
                # tools = self._to_responses_tools(
                #     mcp_tools
                # )

                logger.info(
                    "[MCP TOOLS] count=%s tools=%s",
                    len(tools),
                    [
                        tool.get("name")
                        for tool in tools
                    ],
                )

                yield make_sse(
                    "tools.loaded",
                    {
                        "count": len(tools),

                        "tools": [
                            tool.get("name")
                            for tool in tools
                        ],
                    },
                )

                # ============================================================
                # Agent ReAct Loop
                # ============================================================

                for step in range(
                    1,
                    self.settings.agent_max_steps + 1,
                ):

                    response = await self._response(
                        request=request,
                        input_items=input_items,
                        tools=tools,
                        allow_tools=True,
                    )

                    #LLM이 어떤 MCP를 사용하면 될지 판단해서 MCP 통신 정보를 알려준다.
                    function_calls = (
                        self._get_function_calls(
                            response
                        )
                    )

                    logger.info(
                        "[LLM RESPONSE] "
                        "step=%s "
                        "outputText=%r "
                        "functionCalls=%s",
                        step,
                        response.output_text,
                        [
                            tool_call.name
                            for tool_call
                            in function_calls
                        ],
                    )

                    # --------------------------------------------------------
                    # Tool 호출 없음
                    #
                    # 필요한 정보 수집이 완료된 것으로 판단하고
                    # 최종 Streaming 단계로 이동
                    # --------------------------------------------------------

                    if not function_calls:
                        break

                    # --------------------------------------------------------
                    # LLM Output 보존
                    #
                    # function_call / reasoning 등을
                    # 다음 Responses API 요청에 그대로 전달
                    # --------------------------------------------------------

                    self._append_response_output(
                        input_items,
                        response,
                    )

                    # --------------------------------------------------------
                    # Tool 실행
                    # --------------------------------------------------------

                    for tool_call in function_calls:

                        tool_name = (
                            tool_call.name
                        )

                        logger.info(
                            "[AGENT TOOL CALL] "
                            "step=%s "
                            "tool=%s "
                            "arguments=%s",
                            step,
                            tool_name,
                            tool_call.arguments,
                        )

                        yield make_sse(
                            "tool.started",
                            {
                                "step":
                                    step,

                                "tool_name":
                                    tool_name,
                            },
                        )

                        try:

                            arguments = json.loads(
                                tool_call.arguments
                                or "{}"
                            )

                            if not isinstance(
                                arguments,
                                dict,
                            ):
                                raise ValueError(
                                    "Tool arguments "
                                    "must be a JSON object"
                                )

                            tool_result, is_error = (
                                await mcp_hub.call_tool(
                                    tool_name,
                                    arguments,
                                )
                            )

                            logger.info(
                                "[AGENT TOOL RESULT] "
                                "step=%s "
                                "tool=%s "
                                "is_error=%s "
                                "result=%s",
                                step,
                                tool_name,
                                is_error,
                                tool_result,
                            )

                        except Exception as exc:

                            logger.exception(
                                "[AGENT TOOL ERROR] "
                                "step=%s tool=%s",
                                step,
                                tool_name,
                            )

                            tool_result = (
                                json.dumps(
                                    {
                                        "is_error":
                                            True,

                                        "error":
                                            "Tool execution "
                                            "failed",

                                        "detail":
                                            str(exc),
                                    },
                                    ensure_ascii=False,
                                )
                            )

                            is_error = True

                        # Tool 실행 이력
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
                                "step":
                                    step,

                                "tool_name":
                                    tool_name,

                                "is_error":
                                    is_error,
                            },
                        )

                        # ----------------------------------------------------
                        # function_call_output 생성
                        # ----------------------------------------------------

                        output = (
                            self._normalize_tool_output(
                                tool_result
                            )
                        )

                        input_items.append(
                            {
                                "type":
                                    "function_call_output",

                                "call_id":
                                    tool_call.call_id,

                                "output":
                                    output,
                            }
                        )

                # ============================================================
                # 최종 응답 Streaming
                #
                # Tool을 전달하지 않으므로
                # 최종 응답 단계에서는 추가 Tool 호출 불가능
                # ============================================================

                yield make_sse(
                    "response.started",
                    {},
                )

                full_answer = ""

                async for delta in (
                    self._stream_final_answer(
                        request,
                        input_items
                    )
                ):

                    full_answer += delta

                    # Foundi Backend 호환을 위해
                    # 기존 response.delta 이벤트 유지
                    yield make_sse(
                        "response.delta",
                        {
                            "text": delta,
                        },
                    )

                # ============================================================
                # 완료
                # ============================================================

                yield make_sse(
                    "agent.completed",
                    {
                        "answer":
                            full_answer,

                        "tool_executions": [
                            execution.model_dump()
                            for execution
                            in executions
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

                    # 개발 환경에서만 상세 오류 출력 권장
                    "detail":
                        str(exc),
                },
            )


    # =========================================================================
    # 3. Responses API 일반 호출
    # =========================================================================

    async def _response(
        self,
        request: ChatResApiRequest,
        input_items: list[Any],
        tools: list[dict[str, Any]],
        *,
        allow_tools: bool,
    ):
        """
        OpenAI-compatible Responses API를 호출한다.

        allow_tools=True:
            LLM이 필요한 MCP Tool을 판단하여 호출할 수 있다.

        allow_tools=False:
            Tool을 요청에 포함하지 않고 최종 답변만 생성한다.
        """

        kwargs: dict[str, Any] = {

            "model":
                self.settings.vllm_model,

            # Responses API에서는 System Prompt를
            # instructions로 전달한다.
            # "instructions":
            #     SYSTEM_PROMPT,

            "input":
                input_items,

            "temperature":
                request.temperature
                if request.temperature is not None
                else 0.1,

            "max_output_tokens":
                request.max_output_tokens
                if request.max_output_tokens is not None
                else 1400,
        }

        # Tool 사용 단계에만 Tool 정보를 전달한다.
        #
        # 최종 응답 단계에서는 tools 자체를 전달하지 않으므로
        # Tool 호출이 불가능하다.
        if allow_tools and tools:

            kwargs["tools"] = tools

            kwargs["tool_choice"] = "auto"

            # POC에서는 순차 Tool 호출을 사용
            kwargs["parallel_tool_calls"] = False

        return await self.llm.responses.create(
            **kwargs
        )


    # =========================================================================
    # 4. Responses API 최종 Streaming
    # =========================================================================

    async def _stream_final_answer(
        self,
        request: ChatResApiRequest,
        input_items: list[Any],
    ) -> AsyncIterator[str]:
        """
        Tool 실행이 모두 끝난 후
        최종 사용자 답변만 Responses API Streaming으로 생성한다.

        Responses API event:

        response.output_text.delta

        의 delta 값만 Foundi로 전달한다.
        """

        stream = await self.llm.responses.create(

            model=self.settings.vllm_model,

            #instructions=SYSTEM_PROMPT,

            input=input_items,

            temperature=(
                request.temperature
                if request.temperature is not None
                else 0.1
            ),

            max_output_tokens=(
                request.max_output_tokens
                if request.max_output_tokens is not None
                else 1400
            ),

            # 최종 응답 단계이므로
            # tools를 전달하지 않는다.

            stream=True,
        )

        async for event in stream:

            # Responses API의 Text Streaming Event
            if (
                event.type
                == "response.output_text.delta"
            ):

                delta = getattr(
                    event,
                    "delta",
                    "",
                )

                if delta:
                    yield delta


    # =========================================================================
    # 5. Responses Input 생성
    # =========================================================================

    def _build_input_items(
        self,
        request: ChatResApiRequest,
    ) -> list[Any]:
        """
        ChatResApiRequest.input을
        Responses API에서 사용할 input item list로 정규화한다.

        input이 문자열이면 user message 1건으로 변환하고,
        이미 list이면 그대로 사용한다.
        """

        if isinstance(request.input, str):
            return [
                {
                    "role": "user",
                    "content": request.input,
                }
            ]

        return list(request.input)


    # =========================================================================
    # 6. Responses Function Call 조회
    # =========================================================================

    def _get_function_calls(
        self,
        response: Any,
    ) -> list[Any]:
        """
        Responses API의 output 중
        function_call item만 추출한다.

        response.output에는 다음 항목들이 섞여 있을 수 있다.

        - reasoning
        - message
        - function_call
        """

        return [
            item
            for item in response.output
            if getattr(
                item,
                "type",
                None,
            ) == "function_call"
        ]


    # =========================================================================
    # 7. Responses Output Context 보존
    # =========================================================================

    def _append_response_output(
        self,
        input_items: list[Any],
        response: Any,
    ) -> None:
        """
        Responses API가 생성한 output item을
        다음 요청의 input에 그대로 추가한다.

        function_call뿐 아니라 reasoning output도
        다음 Agent Step에서 필요한 context가 될 수 있기 때문에
        response.output 전체를 보존한다.
        """

        for item in response.output:

            input_items.append(
                item
            )


    # =========================================================================
    # 8. MCP Tool Schema 변환
    # =========================================================================

    def _to_responses_tools(
        self,
        tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        MCP Hub가 반환하는 Chat Completions Tool Schema를
        Responses API Tool Schema로 변환한다.

        기존 Chat Completions:

        {
            "type": "function",
            "function": {
                "name": "search_place",
                "description": "...",
                "parameters": {...}
            }
        }

        Responses API:

        {
            "type": "function",
            "name": "search_place",
            "description": "...",
            "parameters": {...}
        }
        """

        converted: list[dict[str, Any]] = []

        for tool in tools:

            if tool.get("type") != "function":

                logger.warning(
                    "Unsupported MCP Tool type: %s",
                    tool.get("type"),
                )

                continue

            # ---------------------------------------------------------------
            # 이미 Responses API 형식인 경우
            # ---------------------------------------------------------------

            if "name" in tool:

                converted.append(
                    tool
                )

                continue

            # ---------------------------------------------------------------
            # Chat Completions function schema
            # ---------------------------------------------------------------

            function = tool.get(
                "function"
            )

            if not isinstance(
                function,
                dict,
            ):
                logger.warning(
                    "Invalid MCP Function Tool: %s",
                    tool,
                )

                continue

            name = function.get(
                "name"
            )

            if not name:

                logger.warning(
                    "MCP Tool name is missing: %s",
                    tool,
                )

                continue

            response_tool: dict[str, Any] = {

                "type":
                    "function",

                "name":
                    name,

                "description":
                    function.get(
                        "description",
                        "",
                    ),

                "parameters":
                    function.get(
                        "parameters",
                        {
                            "type":
                                "object",

                            "properties":
                                {},
                        },
                    ),
            }

            # MCP Tool Schema에 strict가 있으면 유지
            if "strict" in function:

                response_tool["strict"] = (
                    function["strict"]
                )

            converted.append(
                response_tool
            )

        return converted


    # =========================================================================
    # 9. MCP Tool Result 변환
    # =========================================================================

    def _normalize_tool_output(
        self,
        tool_result: Any,
    ) -> str:
        """
        MCP Tool 실행 결과를
        function_call_output의 output에 넣을 문자열로 변환한다.

        MCP Hub가 이미 JSON String을 반환하면 그대로 사용하고,
        dict/list 등의 객체라면 JSON 문자열로 변환한다.
        """

        if isinstance(
            tool_result,
            str,
        ):
            return tool_result

        try:

            return json.dumps(
                tool_result,
                ensure_ascii=False,
                default=str,
            )

        except Exception:

            return str(
                tool_result
            )


# =============================================================================
# Singleton
# =============================================================================

agent_service = AgentService()