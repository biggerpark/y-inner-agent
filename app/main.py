from fastapi import FastAPI
import logging


from app.api.agent import router as agent_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)


app = FastAPI(title="Company Agent", version="0.1.0")
app.include_router(agent_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "UP"}
