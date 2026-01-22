"""Configuration management for the application."""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Settings
    API_V1_PREFIX: str = "/api/v1"
    PROJECT_NAME: str = "Legal Compliance AI Agent"
    VERSION: str = "1.0.0"
    
    # Database Settings
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/compliance_db"
    
    # Redis Settings
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    # Vector Store Settings
    VECTOR_STORE_TYPE: str = "chroma"  # or "faiss"
    VECTOR_STORE_PATH: str = "./data/vector_store"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # LLM Settings
    LLM_PROVIDER: str = "huggingface"  # "huggingface" (free, local), "openai", or "anthropic"
    LLM_MODEL: str = "google/flan-t5-large"  # Hugging Face model ID
    # For API providers, set these:
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    # For OpenAI/Anthropic, override LLM_MODEL with: "gpt-4-turbo-preview" or "claude-3-opus-20240229"
    LLM_TEMPERATURE: float = 0.0  # Low temperature for deterministic outputs
    LLM_DEVICE: str = "auto"  # "auto", "cpu", "cuda" for Hugging Face models
    LLM_MAX_LENGTH: int = 512  # Max tokens for local models
    
    # PDF Processing Settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Confidence & Uncertainty Settings
    CONFIDENCE_THRESHOLD_HIGH: float = 0.8
    CONFIDENCE_THRESHOLD_MEDIUM: float = 0.5
    MIN_RAG_SIMILARITY: float = 0.7
    
    # File Upload Settings
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10MB
    UPLOAD_DIR: str = "./data/uploads"
    
    class Config:
        # Check for .env in current directory (backend/) or parent directory (root)
        env_file = [".env", "../.env"]
        case_sensitive = True


settings = Settings()
