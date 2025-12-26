from abc import ABC, abstractmethod
from typing import List, Optional
from pydantic import BaseModel
from datetime import datetime
from models.schemas import DocumentMetadata


class AbstractMetadataRepository(ABC):
    """
    An abstract interface for a metadata repository.
    Defines the contract for managing document metadata in a database.
    """

    @abstractmethod
    async def create(
        self, 
        document_id: str,
        filename: str,
        file_size: int,
        user_id: Optional[str] = None
    ) -> DocumentMetadata:
        """
        Creates a new document metadata record.

        Args:
            document_id (str): A unique identifier for the document.
            filename (str): The name of the uploaded file.
            file_size (int): The size of the file in bytes.
            user_id (Optional[str]): The ID of the user who uploaded the document.

        Returns:
            DocumentMetadata: The created metadata record.
        """
        pass

    @abstractmethod
    async def get_by_id(self, document_id: str) -> Optional[DocumentMetadata]:
        """
        Retrieves a document's metadata by its ID.

        Args:
            document_id (str): The unique identifier of the document.

        Returns:
            Optional[DocumentMetadata]: The metadata record, or None if not found.
        """
        pass

    @abstractmethod
    async def list_all(self) -> List[DocumentMetadata]:
        """
        Lists all document metadata records.

        Returns:
            List[DocumentMetadata]: A list of all document metadata.
        """
        pass

    @abstractmethod
    async def list_by_user(self, user_id: str) -> List[DocumentMetadata]:
        """
        Lists all document metadata records for a specific user.

        Args:
            user_id (str): The user ID to filter by.

        Returns:
            List[DocumentMetadata]: A list of documents for this user.
        """
        pass

    @abstractmethod
    async def update_status(self, document_id: str, status: str) -> Optional[DocumentMetadata]:
        """
        Updates the status of a document.

        Args:
            document_id (str): The unique identifier of the document.
            status (str): The new status (e.g., "processing", "processed", "failed").

        Returns:
            Optional[DocumentMetadata]: The updated metadata record, or None if not found.
        """
        pass

    @abstractmethod
    async def delete(self, document_id: str) -> bool:
        """
        Deletes a document's metadata by its ID.

        Args:
            document_id (str): The unique identifier of the document.

        Returns:
            bool: True if the document was deleted, False if not found.
        """
        pass
