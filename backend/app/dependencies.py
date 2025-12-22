from app.database.connection import get_database_factory
from app.repositories.metadata_repository import AbstractMetadataRepository
from app.repositories.vector_repository import AbstractVectorRepository
from app.repositories.mongo_metadata_repository import MongoMetadataRepository
from app.repositories.qdrant_vector_repository import QdrantVectorRepository
from app.repositories.conversation_repository import ConversationRepository
from app.core.file_storage import LocalFileStorage
from app.core.document_service import DocumentService
from app.core.embedding_provider import get_embedding_provider
from app.core.llm_provider import get_llm_provider
from backend.app.core.chat_service import ChatService
from app.config.config import backend_settings
from app.workers.celery_app import celery_app


async def get_metadata_repository() -> AbstractMetadataRepository:
    """
    FastAPI dependency that provides a metadata repository instance.
    """
    factory = get_database_factory()
    mongo_db = factory.get_mongo_db()
    return MongoMetadataRepository(mongo_db)


async def get_vector_repository() -> QdrantVectorRepository:
    """
    FastAPI dependency that provides a Qdrant vector repository instance.
    Uses Qdrant vector database with LangChain integration for retriever support.
    """
    factory = get_database_factory()
    qdrant_client = factory.get_qdrant_client()
    embedding_provider = get_embedding_provider()
    return QdrantVectorRepository(
        client=qdrant_client,
        collection_name=backend_settings.QDRANT_COLLECTION_NAME,
        embedding_function=embedding_provider,
        vector_size=backend_settings.QDRANT_VECTOR_SIZE
    )


def get_file_storage() -> LocalFileStorage:
    """
    FastAPI dependency that provides a file storage instance.
    """
    return LocalFileStorage(backend_settings.FILE_STORAGE_PATH)


async def get_document_service(
    metadata_repo: AbstractMetadataRepository = None,
    vector_repo: AbstractVectorRepository = None,
    file_storage: LocalFileStorage = None
) -> DocumentService:
    """
    FastAPI dependency that provides a document service instance.
    """
    if metadata_repo is None:
        metadata_repo = await get_metadata_repository()
    if vector_repo is None:
        vector_repo = await get_vector_repository()
    if file_storage is None:
        file_storage = get_file_storage()
    
    return DocumentService(metadata_repo, vector_repo, file_storage, celery_app)


async def get_conversation_repository() -> ConversationRepository:
    """
    FastAPI dependency that provides a conversation repository instance.
    """
    factory = get_database_factory()
    mongo_db = factory.get_mongo_db()
    return ConversationRepository(
        db=mongo_db,
        max_messages=backend_settings.CONVERSATION_MAX_MESSAGES
    )


async def get_chat_service(
    vector_repo: QdrantVectorRepository = None,
    metadata_repo: AbstractMetadataRepository = None
) -> ChatService:
    """
    FastAPI dependency that provides a chat service instance.
    Automatically injects retriever, LLM, and repositories.
    """
    if vector_repo is None:
        vector_repo = await get_vector_repository()
    if metadata_repo is None:
        metadata_repo = await get_metadata_repository()
    
    # Get retriever from LangChain vector store
    retriever = vector_repo.as_retriever(search_kwargs={"k": 5})
    
    # Get LLM provider
    llm = get_llm_provider()
    
    # Create and return chat service
    return ChatService(
        retriever=retriever,
        llm=llm,
        metadata_repo=metadata_repo,
        vector_repo=vector_repo
    )

