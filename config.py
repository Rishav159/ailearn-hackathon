"""Configuration management for the RAG agent."""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings."""
    
    # LLM Configuration
    llm_provider: str = "openai"
    llm_model: str = "gpt-3.5-turbo"
    openai_api_key: Optional[str] = None
    
    # Vector Store Configuration
    vector_store_path: str = "./vector_store"
    embedding_model: str = "text-embedding-3-small"  # OpenAI embedding model
    
    # Database Configuration
    database_url: str = "sqlite:///./chat_history.db"
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()

