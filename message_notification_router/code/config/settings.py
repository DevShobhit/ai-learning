from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # API keys (Optional defaults for local run without crashing immediately)
    nvidia_api_key: str = Field("", alias="NVIDIA_API_KEY")
    groq_api_key: str = Field("", alias="GROQ_API_KEY")
    langsmith_tracing:bool = Field(False,alias="LANGSMITH_TRACING")
    langsmith_api_key: str = Field("", alias="LANGSMITH_API_KEY")
    langsmith_endpoint: str = Field("https://api.smith.langchain.com", alias="LANGSMITH_ENDPOINT")

    # Dataset paths
    dataset_dir: str = Field("dataset", alias="DATASET_DIR")
    cache_dir: str = Field("_cache", alias="CACHE_DIR")

    # Model names
    nvidia_text_model_large: str = "openai/gpt-oss-120b"
    nvidia_text_model_small: str = "openai/gpt-oss-20b"
    nvidia_vision_model: str = "meta/llama-3.2-90b-vision-instruct"
    groq_text_model: str = "llama-3.3-70b-versatile"
    groq_whisper_model: str = "whisper-large-v3-turbo"

    # Pipeline behavior
    log_level: str = "INFO"
    langsmith_project: str = "hackerrank-router"

settings = Settings()
