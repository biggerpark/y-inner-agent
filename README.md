# Company Agent POC

FastAPI + vLLM(OpenAI-compatible Chat Completions) + MCP Streamable HTTP 기반의 최소 Agent Orchestrator입니다.

## 동작 흐름

1. Agent 요청 시작
2. 등록된 MCP 서버에 연결
3. 각 MCP 서버에서 `tools/list` 조회
4. MCP Tool Schema를 OpenAI function tool 형식으로 변환
5. 사용자 질문 + tools를 vLLM에 전달
6. LLM이 tool call을 반환하면 해당 MCP Tool 실행
7. MCP Tool 결과를 `role=tool` 메시지로 다시 LLM에 전달
8. Tool call이 없어질 때까지 반복
9. 최종 답변 반환

## 프로젝트 구조

```text
app/
├── main.py
├── api/
│   └── agent.py
├── client/
│   └── mcp_hub.py
├── config/
│   └── settings.py
├── model/
│   └── chat.py
└── service/
    └── agent_service.py
```

## 설치

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Windows:

```bat
.venv\Scripts\activate
```

## .env

```env
VLLM_BASE_URL=http://localhost:8001/v1
VLLM_API_KEY=EMPTY
VLLM_MODEL=gemma-4-E2B
MCP_SERVERS={"rag":"http://localhost:9001/mcp","employee":"http://localhost:9002/mcp"}
AGENT_MAX_STEPS=8
```

`MCP_SERVERS`의 key는 Agent에 노출할 MCP 서버 alias입니다.

예:

```json
{
  "rag": "http://rag-mcp:8000/mcp",
  "weather": "http://weather-mcp:8000/mcp",
  "internal": "http://internal-mcp:8000/mcp"
}
```

서버 alias가 `rag`, 실제 MCP Tool 이름이 `search_document`라면 LLM에는 아래처럼 노출됩니다.

```text
rag__search_document
```

이렇게 하는 이유는 여러 MCP 서버가 동일한 이름의 Tool을 제공하는 경우 충돌을 막기 위해서입니다.

## vLLM

Gemma 4 계열에서 자동 Tool Calling을 사용하려면 기존 vLLM 실행 옵션에 Tool Calling 설정을 추가합니다.

```bash
--enable-auto-tool-choice \
--tool-call-parser gemma4 \
--chat-template examples/tool_chat_template_gemma4.jinja
```

기존 모델 경로, GPU 메모리, max-model-len 등의 옵션은 그대로 유지하면 됩니다.

## 실행

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8081 --reload
```

Health check:

```bash
curl http://localhost:8081/health
```

## Agent 호출

```bash
curl -X POST http://localhost:8081/api/agent/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "부동산원 RAG 프로젝트 관련 문서를 찾아서 현재 구조를 설명해줘"
  }'
```

응답 예:

```json
{
  "answer": "검색된 사내 문서를 기준으로 현재 구조는 ...",
  "tool_executions": [
    {
      "step": 1,
      "tool_name": "rag__search_document",
      "is_error": false
    }
  ]
}
```

## Agent Loop 핵심

```text
User
  ↓
LLM + MCP Tool Schemas
  ↓
tool_calls 있음?
  ├─ NO → Final Answer
  │
  └─ YES
       ↓
    MCP Tool 실행
       ↓
    role=tool 결과 추가
       ↓
    다시 LLM 호출
       ↓
    반복
```

## 운영 전 추가 권장 사항

- Spring Boot JWT/User context 전달
- MCP Tool별 권한 정책
- Tool allow-list
- Agent Run / Tool Call 감사 로그 DB 저장
- SSE 스트리밍
- 요청별 timeout
- Tool result 최대 크기 제한
- Prompt injection 방어
- Tool 호출 횟수 및 토큰 제한
- 세션/대화 history DB 저장
