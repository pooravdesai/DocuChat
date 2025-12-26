from fastapi import UploadFile
import logging
from typing import Optional, List
from uuid import uuid4
from app.repositories.metadata_repository import AbstractMetadataRepository, DocumentMetadata
from app.repositories.vector_repository import AbstractVectorRepository
from app.core.file_storage import AbstractFileStorage
from app.core.file_validator import FileValidator
from app.workers.tasks import vectorize_document_task

logger = logging.getLogger(__name__)


class DocumentService:
    """
    Service layer for document management.
    Orchestrates the complete document upload and processing workflow.
    Queues vectorization tasks to Celery for distributed processing.
    """

    def __init__(
        self,
        metadata_repo: AbstractMetadataRepository,
        vector_repo: AbstractVectorRepository,
        file_storage: AbstractFileStorage,
        celery_app
    ):
        """
        Initialize the document service with required dependencies.

        Args:
            metadata_repo (AbstractMetadataRepository): Repository for document metadata.
            vector_repo (AbstractVectorRepository): Repository for vector storage.
            file_storage (AbstractFileStorage): File storage implementation.
            celery_app: Celery application for task queuing.
        """
        self.metadata_repo = metadata_repo
        self.vector_repo = vector_repo
        self.file_storage = file_storage
        self.celery_app = celery_app

    async def upload_document(
        self,
        file: UploadFile,
        user_id: str
    ) -> DocumentMetadata:
        """
        Upload a document and initiate asynchronous vectorization.

        This method:
        1. Validates the file
        2. Generates a unique document ID
        3. Stores the file
        4. Creates metadata record with status "CREATED" associated with user
        5. Queues vectorization task to Celery
        6. Returns metadata immediately

        Args:
            file (UploadFile): The uploaded file.
            user_id (str): The ID of the user uploading the document (required).

        Returns:
            DocumentMetadata: The created metadata record.

        Raises:
            ValueError: If validation fails.
        """
        logger.info(f"Document upload started: {file.filename}, User: {user_id}")
        
        # Step 1: Validate file
        is_valid, error_msg = await FileValidator.validate(file)
        if not is_valid:
            logger.error(f"File validation failed for {file.filename}: {error_msg}")
            raise ValueError(error_msg)
        logger.debug(f"File validation passed for {file.filename}")

        # Step 2: Generate document ID and prepare file path
        document_id = str(uuid4())
        file_path = f"{document_id}/{file.filename}"
        logger.debug(f"Generated document_id: {document_id}")

        # Step 3: Read and save file
        file_content = await file.read()
        full_file_path = await self.file_storage.save(file_content, file_path)
        logger.info(f"File saved: {full_file_path} ({len(file_content)} bytes)")

        # Step 4: Create metadata record with status "CREATED"
        metadata = await self.metadata_repo.create(
            document_id=document_id,
            filename=file.filename or "unknown",
            file_size=len(file_content),
            user_id=user_id
        )
        logger.info(f"Metadata created for document {document_id}")

        # Step 5: Queue vectorization task to Celery
        task = vectorize_document_task.delay(
            document_id=document_id,
            file_path=full_file_path,
            user_id=user_id
        )
        logger.info(f"Vectorization task queued for document {document_id} (task_id: {task.id})")

        return metadata

    async def get_all_documents(self, user_id: str) -> List[DocumentMetadata]:
        """
        Retrieve all documents for a user.
        
        Enforces user-level filtering at repository layer.

        Args:
            user_id (str): The user ID (required).

        Returns:
            List[DocumentMetadata]: List of document metadata records for this user.
        """
        # Query documents with user_id filter at repository level
        documents = await self.metadata_repo.list_by_user(user_id)
        return documents

    async def get_document(self, document_id: str, user_id: str) -> Optional[DocumentMetadata]:
        """
        Retrieve a specific document by ID.
        
        Enforces ownership check - user can only access their own documents.

        Args:
            document_id (str): The unique identifier of the document.
            user_id (str): The user ID (required).

        Returns:
            Optional[DocumentMetadata]: The document metadata, or None if not found or unauthorized.
        """
        document = await self.metadata_repo.get_by_id(document_id)
        
        # Verify ownership
        if document and document.user_id != user_id:
            logger.warning(f"Unauthorized access to document {document_id} by user {user_id}")
            return None
        
        return document

    async def delete_document(self, document_id: str, user_id: str) -> bool:
        """
        Delete a document and its associated vectors and file.
        
        Enforces ownership check - user can only delete their own documents.

        Args:
            document_id (str): The unique identifier of the document.
            user_id (str): The user ID (required).

        Returns:
            bool: True if deletion was successful, False otherwise.
        """
        # Get the document to verify ownership and find the file path
        metadata = await self.metadata_repo.get_by_id(document_id)
        if not metadata:
            logger.warning(f"Document not found: {document_id}")
            return False

        # Verify ownership
        if metadata.user_id != user_id:
            logger.warning(f"Unauthorized deletion attempt for document {document_id} by user {user_id}")
            return False

        try:
            # Delete vectors from Qdrant
            await self.vector_repo.delete(document_id)
            
            # Delete file from storage
            file_path = metadata.file_path
            if file_path:
                await self.file_storage.delete(file_path)
            
            # Delete metadata from MongoDB
            await self.metadata_repo.delete(document_id)
            
            logger.info(f"Document {document_id} deleted successfully by user {user_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {str(e)}", exc_info=True)
            return False
