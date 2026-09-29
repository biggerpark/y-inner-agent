from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

#env에 설정된 환경변수를 각 변수에 넣어줌
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    vllm_base_url: str
    vllm_api_key: str
    vllm_model: str

    # 환경변수 예:
    # MCP_SERVERS={"rag":"http://localhost:9001/mcp"}
    mcp_servers: dict[str, str] = {}

    agent_max_steps: int = 8


@lru_cache

def get_settings() -> Settings:
    return Settings()
