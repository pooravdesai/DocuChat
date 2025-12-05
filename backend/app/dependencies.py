from app.database.connection import get_database_factory
from app.repositories.metadata_repository import AbstractMetadataRepository
from app.repositories.vector_repository import AbstractVectorRepository
from app.repositories.mongo_metadata_repository import MongoMetadataRepository
from app.repositories.qdrant_vector_repository import QdrantVectorRepository
from app.config.config import backend_settings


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
