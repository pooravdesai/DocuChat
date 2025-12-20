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
        user_id: Optional[str] = None
    ) -> DocumentMetadata:
        """
        Upload a document and initiate asynchronous vectorization.

        This method:
        1. Validates the file
        2. Generates a unique document ID
        3. Stores the file
        4. Creates metadata record with status "CREATED"
        5. Queues vectorization task to Celery
        6. Returns metadata immediately

        Args:
            file (UploadFile): The uploaded file.
            user_id (Optional[str]): The ID of the user uploading the document.

        Returns:
            DocumentMetadata: The created metadata record.

        Raises:
            ValueError: If validation fails.
        """
        logger.info(f"Document upload started: {file.filename}")
        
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

    async def get_all_documents(self, user_id: Optional[str] = None) -> List[DocumentMetadata]:
        """
        Retrieve all documents, optionally filtered by user.

        Args:
            user_id (Optional[str]): If provided, returns only documents for this user.

        Returns:
            List[DocumentMetadata]: List of document metadata records.
        """
        # For now, returns all documents. In a real implementation, you'd filter by user_id
        documents = await self.metadata_repo.list_all()
        
        # Filter by user_id if provided
        if user_id:
            documents = [doc for doc in documents if doc.user_id == user_id]
        
        return documents

    async def get_document(self, document_id: str) -> Optional[DocumentMetadata]:
        """
        Retrieve a specific document by ID.

        Args:
            document_id (str): The unique identifier of the document.

        Returns:
            Optional[DocumentMetadata]: The document metadata, or None if not found.
        """
        return await self.metadata_repo.get_by_id(document_id)

    async def delete_document(self, document_id: str) -> bool:
        """
        Delete a document and its associated vectors and file.

        Args:
            document_id (str): The unique identifier of the document.

        Returns:
            bool: True if deletion was successful, False otherwise.
        """
        # Get the document to find the file path
        metadata = await self.metadata_repo.get_by_id(document_id)
        if not metadata:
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
            
            return True
        except Exception:
            return False
