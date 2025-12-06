from pydantic_settings import BaseSettings, SettingsConfigDict

class BackendSettings(BaseSettings):
    """
    Represents the application settings.
    """
    
    # Project metadata
    PROJECT_NAME: str = "DocuChat API"
    PROJECT_VERSION: str = "0.1.0"

    # Backend settings
    API_BASE_URL: str = "http://localhost:8000"
    
    # Qdrant settings
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION_NAME: str = "docuchat"
    QDRANT_VECTOR_SIZE: int = 1536
    
    # MongoDB settings
    MONGO_DB_URL: str = "mongodb://localhost:27017"
    MONGO_DB_NAME: str = "docuchat"
    MONGO_DOCUMENTS_COLLECTION: str = "documents"

    # OpenAI settings
    OPENAI_API_KEY: str
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # File storage settings
    FILE_STORAGE_PATH: str = "backend/storage/documents"
    MAX_FILE_SIZE_MB: int = 50
    ALLOWED_FILE_TYPES: list[str] = ["application/pdf", "text/plain", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"]
    
    # Document processing settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

# Create a single, reusable instance of the settings
backendSettings = BackendSettings()
