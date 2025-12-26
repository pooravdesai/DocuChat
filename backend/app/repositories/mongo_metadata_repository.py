from datetime import datetime
from typing import List, Optional
from pymongo.database import Database
from bson import ObjectId
from .metadata_repository import AbstractMetadataRepository, DocumentMetadata
from app.constants import DocumentStatus
from app.config.config import backend_settings


class MongoMetadataRepository(AbstractMetadataRepository):
    """
    Concrete implementation of the metadata repository using MongoDB.
    """

    def __init__(self, mongo_db: Database):
        """
        Initialize the repository with a MongoDB database instance.

        Args:
            mongo_db (Database): The MongoDB database instance.
        """
        self.db = mongo_db
        self.collection = self.db[backend_settings.MONGO_DOCUMENTS_COLLECTION]

    async def create(
        self,
        document_id: str,
        filename: str,
        file_size: int,
        user_id: Optional[str] = None
    ) -> DocumentMetadata:
        """
        Creates a new document metadata record in MongoDB.
        """
        now = datetime.utcnow()
        document = {
            "document_id": document_id,
            "filename": filename,
            "file_size": file_size,
            "user_id": user_id,
            "created_at": now,
            "updated_at": now,
            "status": DocumentStatus.CREATED
        }
        result = self.collection.insert_one(document)
        document["_id"] = result.inserted_id
        return DocumentMetadata(**document)

    async def get_by_id(self, document_id: str) -> Optional[DocumentMetadata]:
        """
        Retrieves a document's metadata from MongoDB by its ID.
        """
        document = self.collection.find_one({"document_id": document_id})
        if document:
            return DocumentMetadata(**document)
        return None

    async def list_all(self) -> List[DocumentMetadata]:
        """
        Lists all document metadata records from MongoDB.
        """
        documents = list(self.collection.find({}))
        return [DocumentMetadata(**doc) for doc in documents]

    async def list_by_user(self, user_id: str) -> List[DocumentMetadata]:
        """
        Lists all document metadata records for a specific user from MongoDB.
        
        Args:
            user_id (str): The user ID to filter by.
        
        Returns:
            List[DocumentMetadata]: Documents belonging to the user.
        """
        documents = list(self.collection.find({"user_id": user_id}))
        return [DocumentMetadata(**doc) for doc in documents]

    async def update_status(self, document_id: str, status: str) -> Optional[DocumentMetadata]:
        """
        Updates the status of a document in MongoDB.
        """
        result = self.collection.find_one_and_update(
            {"document_id": document_id},
            {
                "$set": {
                    "status": status,
                    "updated_at": datetime.utcnow()
                }
            },
            return_document=True
        )
        if result:
            return DocumentMetadata(**result)
        return None

    async def delete(self, document_id: str) -> bool:
        """
        Deletes a document's metadata from MongoDB.
        """
        result = self.collection.delete_one({"document_id": document_id})
        return result.deleted_count > 0
