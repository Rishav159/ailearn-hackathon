"""Configuration management for the RAG agent."""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings."""
    
    # LLM Configuration
    llm_provider: str = "openai"
    llm_model: str = "gpt-3.5-turbo"
    openai_api_key: Optional[str] = None
    
    # Database Configuration
    database_url: str = "postgresql://postgres:postgres@localhost:5432/ai_hackathon"
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()

