"""
Vectorization background task module.

This module handles asynchronous vectorization of documents.
It can be extended to use Celery, RQ, or other task queue systems for production.
"""

from app.core.text_processor import TextProcessor
from app.repositories.metadata_repository import AbstractMetadataRepository
from app.repositories.vector_repository import AbstractVectorRepository
from app.constants import DocumentStatus
from typing import Optional


async def vectorize_document(
    document_id: str,
    file_path: str,
    metadata_repo: AbstractMetadataRepository,
    vector_repo: AbstractVectorRepository,
    openai_client,
    user_id: Optional[str] = None
) -> None:
    """
    Vectorize a document by extracting text, chunking, and generating embeddings.

    This function is designed to run as a background task.

    Args:
        document_id (str): The unique identifier of the document.
        file_path (str): The path to the document file.
        metadata_repo (AbstractMetadataRepository): Repository for document metadata.
        vector_repo (AbstractVectorRepository): Repository for vector storage.
        openai_client: OpenAI client for generating embeddings.
        user_id (Optional[str]): The ID of the user who owns the document.
    """
    try:
        # Update status to "PROCESSING"
        await metadata_repo.update_status(document_id, DocumentStatus.PROCESSING)

        # Extract text from file
        text = TextProcessor.extract_text(file_path)
        if not text:
            raise ValueError("No text could be extracted from the document")

        # Chunk text
        chunks = TextProcessor.chunk_text(text)
        if not chunks:
            raise ValueError("No chunks could be created from the extracted text")

        # Generate embeddings
        embeddings = await TextProcessor.get_embeddings(chunks, openai_client)

        # Store vectors in Qdrant
        await vector_repo.upsert(
            document_id=document_id,
            chunks=chunks,
            vectors=embeddings
        )

        # Update metadata with status "PROCESSED" and chunk count
        await metadata_repo.update_status(document_id, DocumentStatus.PROCESSED)

        print(f"✓ Successfully vectorized document {document_id} with {len(chunks)} chunks")

    except Exception as e:
        # Update status to "FAILED" with error logging
        await metadata_repo.update_status(document_id, DocumentStatus.FAILED)
        print(f"✗ Error vectorizing document {document_id}: {str(e)}")
        raise
