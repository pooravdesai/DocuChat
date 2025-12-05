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
    
    # This tells Pydantic to load variables from a .env file
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

# Create a single, reusable instance of the settings
backendSettings = BackendSettings()
