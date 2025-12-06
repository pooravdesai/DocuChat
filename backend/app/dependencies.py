from app.database.connection import get_database_factory
from app.repositories.metadata_repository import AbstractMetadataRepository
from app.repositories.vector_repository import AbstractVectorRepository
from app.repositories.mongo_metadata_repository import MongoMetadataRepository
from app.repositories.qdrant_vector_repository import QdrantVectorRepository
from app.core.file_storage import LocalFileStorage
from app.core.document_service import DocumentService
from app.config.config import backend_settings
from openai import OpenAI


async def get_metadata_repository() -> AbstractMetadataRepository:
    """
    FastAPI dependency that provides a metadata repository instance.
    """
    factory = get_database_factory()
    mongo_db = factory.get_mongo_db()
    return MongoMetadataRepository(mongo_db)


async def get_vector_repository() -> AbstractVectorRepository:
    """
    FastAPI dependency that provides a vector repository instance.
    """
    factory = get_database_factory()
    qdrant_client = factory.get_qdrant_client()
    return QdrantVectorRepository(qdrant_client, backend_settings.QDRANT_COLLECTION_NAME)


def get_file_storage() -> LocalFileStorage:
    """
    FastAPI dependency that provides a file storage instance.
    """
    return LocalFileStorage(backend_settings.FILE_STORAGE_PATH)


def get_openai_client() -> OpenAI:
    """
    FastAPI dependency that provides an OpenAI client instance.
    """
    return OpenAI(api_key=backend_settings.OPENAI_API_KEY)


async def get_document_service(
    metadata_repo: AbstractMetadataRepository = None,
    vector_repo: AbstractVectorRepository = None,
    file_storage: LocalFileStorage = None,
    openai_client: OpenAI = None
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
    if openai_client is None:
        openai_client = get_openai_client()
    
    return DocumentService(metadata_repo, vector_repo, file_storage, openai_client)
