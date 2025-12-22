"""
Core vectorization business logic.
This module contains the pure vectorization logic that is shared between
FastAPI BackgroundTasks and Celery workers.
"""

import logging
import time
from typing import Optional
from app.core.text_processor import TextProcessor
from app.tasks.task_context import TaskContext
from app.constants import DocumentStatus

logger = logging.getLogger(__name__)


async def perform_vectorization(
    document_id: str,
    file_path: str,
    user_id: Optional[str] = None
) -> None:
    """
    Perform document vectorization.
    
    This is the core vectorization logic that:
    1. Extracts text from the document
    2. Chunks the text
    3. Generates embeddings
    4. Stores vectors in Qdrant
    5. Updates metadata status
    
    This function is used by both BackgroundTasks (in-process) and 
    Celery workers (distributed).
    
    Args:
        document_id (str): The unique identifier of the document.
        file_path (str): The path to the document file.
        user_id (Optional[str]): The ID of the user who owns the document.
    """
    start_time = time.time()
    with TaskContext() as ctx:
        try:
            logger.info(f"[{document_id}] Starting vectorization")
            
            # Update status to "PROCESSING"
            await ctx.metadata_repo.update_status(document_id, DocumentStatus.PROCESSING)
            logger.info(f"[{document_id}] Status updated to PROCESSING")

            # Extract text from file
            text = TextProcessor.extract_text(file_path)
            if not text:
                raise ValueError("No text could be extracted from the document")
            logger.info(f"[{document_id}] Text extracted: {len(text)} characters")

            # Chunk text
            chunks = TextProcessor.chunk_text(text)
            if not chunks:
                raise ValueError("No chunks could be created from the extracted text")
            logger.info(f"[{document_id}] Text chunked into {len(chunks)} chunks")

            # Get document metadata for LangChain Documents and chunk tracking
            metadata = await ctx.metadata_repo.get_by_id(document_id)
            if not metadata:
                raise ValueError(f"Could not find metadata for document {document_id}")
            
            # Convert chunks to LangChain Documents with metadata
            # This includes deterministic chunk_id: document_id:chunk:index
            langchain_docs = TextProcessor.chunks_to_langchain_documents(
                chunks=chunks,
                document_id=document_id,
                filename=metadata.filename,
                user_id=user_id,
                additional_metadata={
                    "file_size": metadata.file_size,
                    "status": DocumentStatus.PROCESSING
                }
            )
            logger.info(f"[{document_id}] Converted {len(chunks)} chunks to LangChain Documents")

            # Generate embeddings using the embedding provider
            embeddings = await TextProcessor.get_embeddings(chunks, ctx.embedding_provider)
            logger.info(f"[{document_id}] Generated {len(embeddings)} embeddings")

            # Extract chunk IDs for persistence
            chunk_ids = [doc.metadata.get("chunk_id") for doc in langchain_docs]
            
            # Extract chunk metadata for Qdrant payload enrichment
            chunk_metadata = [
                {
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "filename": doc.metadata.get("filename"),
                    "user_id": doc.metadata.get("user_id")
                }
                for doc in langchain_docs
            ]

            # Store vectors in Qdrant with chunk IDs and metadata
            await ctx.vector_repo.upsert(
                document_id=document_id,
                chunks=chunks,
                vectors=embeddings,
                chunk_ids=chunk_ids,
                chunk_metadata=chunk_metadata
            )
            logger.info(f"[{document_id}] Vectors stored in Qdrant with chunk IDs")

            # Update metadata with status "PROCESSED"
            await ctx.metadata_repo.update_status(document_id, DocumentStatus.PROCESSED)
            logger.info(f"[{document_id}] Status updated to PROCESSED")
            
            elapsed_time = time.time() - start_time
            logger.info(f"[{document_id}] ✓ Vectorization completed successfully in {elapsed_time:.2f}s")

        except Exception as e:
            # Update status to "FAILED"
            await ctx.metadata_repo.update_status(document_id, DocumentStatus.FAILED)
            logger.error(f"[{document_id}] Status updated to FAILED", exc_info=True)
            logger.error(f"[{document_id}] ✗ Error vectorizing document: {str(e)}")
            raise
