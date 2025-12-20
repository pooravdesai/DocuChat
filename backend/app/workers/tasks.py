"""
Celery task definitions.
These tasks wrap the core vectorization logic for execution by Celery workers.
"""

import logging
from typing import Optional
from celery import shared_task
from app.tasks.vectorization import perform_vectorization

logger = logging.getLogger(__name__)


@shared_task(bind=True, max_retries=3)
async def vectorize_document_task(
    self,
    document_id: str,
    file_path: str,
    user_id: Optional[str] = None
) -> str:
    """
    Celery task for vectorizing a document.
    
    Args:
        document_id (str): The unique identifier of the document.
        file_path (str): The path to the document file.
        user_id (Optional[str]): The ID of the user who owns the document.
        
    Returns:
        str: A success message with the document ID.
        
    Raises:
        Exception: If vectorization fails after retries.
    """
    try:
        logger.info(f"Task {self.request.id} - Starting vectorization for document {document_id}")
        await perform_vectorization(
            document_id=document_id,
            file_path=file_path,
            user_id=user_id
        )
        logger.info(f"Task {self.request.id} - Vectorization task completed for document {document_id}")
        return f"Document {document_id} vectorized successfully"
    except Exception as exc:
        logger.warning(
            f"Task {self.request.id} - Vectorization task failed for document {document_id}, "
            f"attempt {self.request.retries + 1}/{self.max_retries}: {str(exc)}"
        )
        # Retry with exponential backoff
        raise self.retry(exc=exc, countdown=60 * (2 ** self.request.retries))
