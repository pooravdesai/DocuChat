"""
Task context manager for dependency injection in background tasks and Celery workers.
Manages the lifecycle of database connections and client instances.
"""

from typing import Optional
from langchain.embeddings.base import Embeddings
from app.database.connection import get_database_factory
from app.repositories.mongo_metadata_repository import MongoMetadataRepository
from app.repositories.qdrant_vector_repository import QdrantVectorRepository
from app.repositories.conversation_repository import ConversationRepository
from app.config.config import backend_settings
from app.core.embedding_provider import get_embedding_provider
from app.core.llm_provider import get_llm_provider


class TaskContext:
    """
    Provides all dependencies for a task (Celery or BackgroundTask).
    Manages database connection lifecycle and client initialization.
    Includes LangChain components (embeddings, LLM, retrievers).
    """

    def __init__(self):
        """Initialize task context with all required dependencies."""
        self.db_factory = get_database_factory()
        self.db_factory.connect_to_databases()
        
        self._metadata_repo: Optional[MongoMetadataRepository] = None
        self._vector_repo: Optional[QdrantVectorRepository] = None
        self._conversation_repo: Optional[ConversationRepository] = None
        self._embedding_provider: Optional[Embeddings] = None
        self._llm_provider = None

    @property
    def metadata_repo(self) -> MongoMetadataRepository:
        """Get metadata repository instance (lazy initialization)."""
        if self._metadata_repo is None:
            mongo_db = self.db_factory.get_mongo_db()
            self._metadata_repo = MongoMetadataRepository(mongo_db)
        return self._metadata_repo

    @property
    def vector_repo(self) -> QdrantVectorRepository:
        """Get Qdrant-backed vector repository instance (lazy initialization)."""
        if self._vector_repo is None:
            qdrant_client = self.db_factory.get_qdrant_client()
            self._vector_repo = QdrantVectorRepository(
                client=qdrant_client,
                collection_name=backend_settings.QDRANT_COLLECTION_NAME,
                embedding_function=self.embedding_provider,
                vector_size=backend_settings.QDRANT_VECTOR_SIZE
            )
        return self._vector_repo

    @property
    def conversation_repo(self) -> ConversationRepository:
        """Get conversation repository (lazy initialization)."""
        if self._conversation_repo is None:
            mongo_db = self.db_factory.get_mongo_db()
            self._conversation_repo = ConversationRepository(
                db=mongo_db,
                max_messages=backend_settings.CONVERSATION_MAX_MESSAGES
            )
        return self._conversation_repo

    @property
    def embedding_provider(self) -> Embeddings:
        """Get embedding provider instance (lazy initialization)."""
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider()
        return self._embedding_provider

    @property
    def llm_provider(self):
        """Get LLM provider instance (lazy initialization)."""
        if self._llm_provider is None:
            self._llm_provider = get_llm_provider()
        return self._llm_provider

    def close(self) -> None:
        """Close database connections and clean up resources."""
        if self.db_factory:
            self.db_factory.close_database_connections()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup resources."""
        self.close()

