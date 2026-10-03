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
        Agent의 MCP Tool 판단/실행은 기존처럼 non-streaming Responses API로 처리하고,
        Tool 실행이 끝난 뒤 최종 사용자 응답만 실제 Responses API Streaming으로 생성한다.

        Foundi Backend로 전달하는 SSE 이벤트:
        - agent.started
        - tools.loaded
        - tool.started
        - tool.completed
        - response.started
        - response.delta
        - agent.completed
        - error

        주의:
        - Tool 판단용 _response()는 non-streaming이다.
        - function_call이 더 이상 없으면 _stream_final_answer()를 별도로 호출한다.
        - 따라서 마지막 Tool 판단 응답과 최종 Streaming 응답 사이에 LLM 호출이 한 번 더 발생한다.
        - 대신 최종 TEXT 응답은 response.output_text.delta가 생성되는 즉시 Foundi로 전달된다.
        """

        executions: list[ToolExecution] = []

        try:
            # ------------------------------------------------------------
            # Agent 시작
            # ------------------------------------------------------------
            yield make_sse(
                "agent.started",
                {
                    "input": request.input,
                },
            )

            # Responses API input 구성
            input_items = self._build_input_items(request)

            async with McpHub(
                self.settings.mcp_servers
            ) as mcp_hub:

                # --------------------------------------------------------
                # MCP Tool 목록 조회
                # --------------------------------------------------------
                tools = await mcp_hub.list_openai_tools()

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

                # --------------------------------------------------------
                # Agent ReAct Loop
                #
                # 여기서는 Tool이 필요한지를 판단한다.
                # Tool 판단 단계는 완성된 response.output이 필요하므로
                # non-streaming _response()를 그대로 사용한다.
                # --------------------------------------------------------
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

                    function_calls = self._get_function_calls(
                        response
                    )

                    logger.info(
                        "[LLM RESPONSE] "
                        "step=%s "
                        "outputText=%r "
                        "output=%s "
                        "functionCalls=%s",
                        step,
                        response.output_text,
                        response.output,
                        [
                            tool_call.name
                            for tool_call in function_calls
                        ],
                    )

                    # ----------------------------------------------------
                    # Tool 호출이 더 이상 없는 경우 (tool판단 루프 max step에 도달하지 않은 경우임)
                    #
                    # 현재 non-streaming response에도 output_text가 있을 수 있지만,
                    # TEXT 답변을 실제 생성 시점부터 Streaming하기 위해
                    # 같은 input_items를 이용해 Tool 없는 최종 Streaming 호출을 수행한다.
                    #
                    # 만약 vLLM이 Streaming delta를 전혀 보내지 않는 경우에는
                    # 현재 response.output_text를 fallback으로 사용한다.
                    # ----------------------------------------------------
                    if not function_calls:

                        full_answer = response.output_text or ""

                        yield make_sse(
                            "response.started",
                            {},
                        )

                        # make_sse 함수가 sse로 생성해서 응답하는건 아님.
                        # 지금 여기서는 그래서 최종 llm응답을 한번에 http처럼 반환하고있음.
                        # 그래서 아마 agent에서 응답받는 곳에서도 sse로 말고 한번에 응답이 올거임.20261003
                        yield make_sse(
                            "response.delta",
                            {
                                "text": full_answer,
                            },
                        )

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

                        return
                    # if not function_calls:

                    #     yield make_sse(
                    #         "response.started",
                    #         {},
                    #     )

                    #     full_answer = ""

                    #     async for delta in self._stream_final_answer(
                    #         request=request,
                    #         input_items=input_items,
                    #     ):
                    #         full_answer += delta

                    #         yield make_sse(
                    #             "response.delta",
                    #             {
                    #                 "text": delta,
                    #             },
                    #         )

                    #     # 일부 OpenAI-compatible 구현에서
                    #     # stream=True임에도 output_text delta가 오지 않는 경우를 대비한다.
                    #     if not full_answer:
                    #         fallback_answer = (
                    #             response.output_text
                    #             or ""
                    #         )

                    #         if fallback_answer:
                    #             logger.warning(
                    #                 "[AGENT STREAM FALLBACK] "
                    #                 "Streaming delta가 없어 "
                    #                 "직전 non-streaming outputText를 사용합니다. "
                    #                 "step=%s answerLength=%s",
                    #                 step,
                    #                 len(fallback_answer),
                    #             )

                    #             full_answer = fallback_answer

                    #             yield make_sse(
                    #                 "response.delta",
                    #                 {
                    #                     "text": full_answer,
                    #                 },
                    #             )

                    #     if not full_answer:
                    #         raise RuntimeError(
                    #             "최종 LLM 응답이 비어 있습니다."
                    #         )

                    #     logger.info(
                    #         "[AGENT FINAL RESPONSE] "
                    #         "step=%s answerLength=%s",
                    #         step,
                    #         len(full_answer),
                    #     )

                    #     yield make_sse(
                    #         "agent.completed",
                    #         {
                    #             "answer": full_answer,
                    #             "tool_executions": [
                    #                 execution.model_dump()
                    #                 for execution in executions
                    #             ],
                    #         },
                    #     )

                    #     return

                    # ----------------------------------------------------
                    # LLM이 생성한 function_call/reasoning output을
                    # 다음 Responses API 입력 context에 보존한다.
                    # LLM이 어떤 툴을 호출해야할지 응답한 원문을 저장하는것.
                    # ----------------------------------------------------
                    self._append_response_output(
                        input_items,
                        response,
                    )

                    # ----------------------------------------------------
                    # MCP Tool 실행
                    # ----------------------------------------------------
                    for tool_call in function_calls:

                        tool_name = tool_call.name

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
                                "step": step,
                                "tool_name": tool_name,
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
                                    "Tool arguments must be a JSON object"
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

                        executions.append(execution)

                        yield make_sse(
                            "tool.completed",
                            {
                                "step": step,
                                "tool_name": tool_name,
                                "is_error": is_error,
                            },
                        )

                        # Responses API용 function_call_output 추가
                        output = self._normalize_tool_output(
                            tool_result
                        )

                        input_items.append(
                            {
                                "type": "function_call_output",
                                "call_id": tool_call.call_id,
                                "output": output,
                            }
                        )

                # --------------------------------------------------------
                # 최대 Agent Step 도달
                #
                # 더 이상 Tool을 허용하지 않고 지금까지 수집한 context로
                # 최종 답변을 실제 Streaming으로 생성한다.
                # --------------------------------------------------------
                logger.warning(
                    "[AGENT STEP LIMIT] maxSteps=%s",
                    self.settings.agent_max_steps,
                )

                yield make_sse(
                    "response.started",
                    {},
                )

                full_answer = ""

                async for delta in self._stream_final_answer(
                    request=request,
                    input_items=input_items,
                ):
                    full_answer += delta

                    # AI에게 SSE로 응답 받는 chunk를 response.delta 라는 이벤트 이름으로 반환한다.
                    yield make_sse(
                        "response.delta",
                        {
                            "text": delta,
                        },
                    )

                # Streaming 이벤트 자체가 없었을 때 마지막 안전장치
                if not full_answer:
                    fallback_response = await self._response(
                        request=request,
                        input_items=input_items,
                        tools=tools,
                        allow_tools=False,
                    )

                    full_answer = (
                        fallback_response.output_text
                        or "Agent step limit reached."
                    )

                    yield make_sse(
                        "response.delta",
                        {
                            "text": full_answer,
                        },
                    )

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
                    "message": "Agent execution failed",
                    "detail": str(exc),
                },
            )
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
        Tool 실행이 모두 끝난 후 최종 사용자 답변을 실제 Responses API Streaming으로 생성한다.

        기본적으로 response.output_text.delta의 delta를 즉시 yield한다.

        OpenAI-compatible 서버 구현 차이로 delta가 오지 않고
        response.completed에 최종 response만 포함되는 경우를 대비해,
        response.completed.response.output_text를 fallback으로 사용한다.
        """

        stream = await self.llm.responses.create(
            model=self.settings.vllm_model,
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

            # 최종 응답 생성 단계에서는 Tool을 전달하지 않는다.
            # 따라서 여기서는 추가 function_call이 발생하지 않는다.
            stream=True,
        )

        emitted_text = ""
        completed_text = ""

        async for event in stream:

            event_type = getattr(
                event,
                "type",
                None,
            )

            logger.debug(
                "[FINAL STREAM EVENT] type=%s",
                event_type,
            )

            # ------------------------------------------------------------
            # 실제 Text Delta
            # ------------------------------------------------------------
            if event_type == "response.output_text.delta":

                delta = getattr(
                    event,
                    "delta",
                    "",
                )

                if delta:
                    emitted_text += delta
                    yield delta

                continue

            # ------------------------------------------------------------
            # 일부 OpenAI-compatible 구현에서는
            # delta 이벤트 없이 response.completed만 전달할 수 있다.
            # ------------------------------------------------------------
            if event_type == "response.completed":

                completed_response = getattr(
                    event,
                    "response",
                    None,
                )

                if completed_response is not None:
                    completed_text = (
                        getattr(
                            completed_response,
                            "output_text",
                            "",
                        )
                        or ""
                    )

        # delta가 하나도 없었지만 completed 응답에는 텍스트가 있다면
        # 최종 문자열 전체를 한 번 전달한다.
        if not emitted_text and completed_text:
            logger.warning(
                "[FINAL STREAM FALLBACK] "
                "response.output_text.delta가 없어 "
                "response.completed.output_text를 사용합니다."
            )

            yield completed_text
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
