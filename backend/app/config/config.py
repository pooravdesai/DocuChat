from pydantic_settings import BaseSettings, SettingsConfigDict

class BackendSettings(BaseSettings):
    """
    Represents the application settings loaded from environment variables and .env file.
    """
    
    # Project metadata
    PROJECT_NAME: str
    PROJECT_VERSION: str

    # Backend settings
    API_BASE_URL: str
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:8000"]  # Frontend origins allowed to access API
    
    # Logging settings
    LOG_LEVEL: str = "INFO"
    
    # Qdrant settings
    QDRANT_URL: str
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION_NAME: str
    QDRANT_VECTOR_SIZE: int
    
    # MongoDB settings
    MONGO_DB_URL: str
    MONGO_DB_NAME: str
    MONGO_DOCUMENTS_COLLECTION: str

    # OpenAI settings
    OPENAI_API_KEY: str
    OPENAI_EMBEDDING_MODEL: str
    
    # Embedding provider settings
    EMBEDDING_PROVIDER: str = "ollama"  # "openai", "ollama", "gemini", "cohere", etc.
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "nomic-embed-text"
    GEMINI_API_KEY: str | None = None
    COHERE_API_KEY: str | None = None
    
    # File storage settings
    FILE_STORAGE_PATH: str
    MAX_FILE_SIZE_MB: int
    ALLOWED_FILE_TYPES: str  # Comma-separated string from .env
    
    # Document processing settings
    CHUNK_SIZE: int
    CHUNK_OVERLAP: int
    
    # Celery settings
    CELERY_BROKER_URL: str
    CELERY_RESULT_BACKEND: str
    CELERY_TASK_SERIALIZER: str
    CELERY_RESULT_SERIALIZER: str
    CELERY_ACCEPT_CONTENT: str  # Comma-separated string from .env
    CELERY_TASK_TIME_LIMIT: int
    CELERY_TASK_SOFT_TIME_LIMIT: int
    
    # LLM provider settings
    LLM_PROVIDER: str = "ollama"  # "openai", "ollama", "gemini", etc.
    OLLAMA_LLM_URL: str = "http://localhost:11434"
    OLLAMA_LLM_MODEL: str = "llama2"
    GEMINI_LLM_API_KEY: str | None = None
    COHERE_LLM_API_KEY: str | None = None
    
    # Conversation settings
    CONVERSATION_MAX_MESSAGES: int = 50  # Max messages per conversation
    CONVERSATION_RETENTION_DAYS: int = 30  # How long to keep conversations
    MONGO_CONVERSATIONS_COLLECTION: str = "conversations"
    RAG_CONTEXT_MESSAGES: int = 10  # Number of past messages to include in RAG context
    
    # User metadata settings
    MONGO_USER_METADATA_COLLECTION: str = "user_metadata"
    ANONYMOUS_SESSION_TIMEOUT_HOURS: int = 12  # Hours before anonymous session expires
    
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

# Create a single, reusable instance of the settings
backend_settings = BackendSettings()

def get_settings() -> BackendSettings:
    """Get the current settings instance."""
    return backend_settings
