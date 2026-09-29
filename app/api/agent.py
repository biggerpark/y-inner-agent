import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse


from app.model.chat import ChatRequest, ChatResponse, ChatResApiRequest
from app.service.agent_service import agent_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatResApiRequest) -> ChatResponse:
    try:
        return await agent_service.run(request)

    except Exception as exc:
        logger.exception(
            "Agent execution failed - message=%r, error=%s",
            request.message,
            str(exc),
        )

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed",
        ) from exc

# SSE 응답 API
@router.post("/chat/stream")
async def chat_stream(
    request: ChatResApiRequest,
) -> StreamingResponse:

    return StreamingResponse(
        agent_service.stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",

            # Nginx 사용 시 SSE buffering 방지
            "X-Accel-Buffering": "no",
        },
    )