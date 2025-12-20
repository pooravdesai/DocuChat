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

            # Generate embeddings
            embeddings = await TextProcessor.get_embeddings(chunks, ctx.embedding_provider)
            logger.info(f"[{document_id}] Generated {len(embeddings)} embeddings")

            # Store vectors in Qdrant
            await ctx.vector_repo.upsert(
                document_id=document_id,
                chunks=chunks,
                vectors=embeddings
            )
            logger.info(f"[{document_id}] Vectors stored in Qdrant")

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
