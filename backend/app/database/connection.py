from qdrant_client import QdrantClient
from pymongo import MongoClient
from pymongo.database import Database
from typing import Optional
from app.config.config import backend_settings


class DatabaseFactory:
    """
    A factory for creating and managing database client connections.
    Centralizes the creation and lifecycle management of database clients.
    """

    def __init__(self):
        self.qdrant_client: Optional[QdrantClient] = None
        self.mongo_client: Optional[MongoClient] = None
        self.mongo_db: Optional[Database] = None

    def connect_to_databases(self) -> None:
        """
        Initialize connections to both Qdrant and MongoDB.
        This should be called during application startup.
        """
        try:
            # Initialize Qdrant client
            self.qdrant_client = QdrantClient(
                url=backend_settings.QDRANT_URL,
                api_key=backend_settings.QDRANT_API_KEY,
            )
            print(f"✓ Connected to Qdrant at {backend_settings.QDRANT_URL}")
        except Exception as e:
            print(f"✗ Failed to connect to Qdrant: {e}")
            raise

        try:
            # Initialize MongoDB client
            self.mongo_client = MongoClient(backend_settings.MONGO_DB_URL)
            self.mongo_db = self.mongo_client[backend_settings.MONGO_DB_NAME]
            # Verify the connection by pinging the server
            self.mongo_client.admin.command("ping")
            print(f"✓ Connected to MongoDB at {backend_settings.MONGO_DB_URL}")
        except Exception as e:
            print(f"✗ Failed to connect to MongoDB: {e}")
            raise

    def close_database_connections(self) -> None:
        """
        Close connections to both Qdrant and MongoDB.
        This should be called during application shutdown.
        """
        if self.mongo_client:
            self.mongo_client.close()
            print("✓ Closed MongoDB connection")

        # Qdrant client doesn't have a close method; cleanup is implicit
        if self.qdrant_client:
            print("✓ Cleaned up Qdrant client")

    def get_qdrant_client(self) -> QdrantClient:
        """
        Get the Qdrant client instance.
        """
        if self.qdrant_client is None:
            raise RuntimeError(
                "Qdrant client is not initialized. "
                "Call connect_to_databases() first."
            )
        return self.qdrant_client

    def get_mongo_db(self) -> Database:
        """
        Get the MongoDB database instance.
        """
        if self.mongo_db is None:
            raise RuntimeError(
                "MongoDB connection is not initialized. "
                "Call connect_to_databases() first."
            )
        return self.mongo_db


# Global factory instance
_database_factory: Optional[DatabaseFactory] = None


def get_database_factory() -> DatabaseFactory:
    """
    Get or create the global database factory instance.
    """
    global _database_factory
    if _database_factory is None:
        _database_factory = DatabaseFactory()
    return _database_factory
