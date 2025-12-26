"""
Celery task definitions.
These tasks wrap the core vectorization logic for execution by Celery workers.
"""

import logging
from typing import Optional
from celery import shared_task
from app.tasks.vectorization import perform_vectorization
from app.database.connection import get_database_factory
from app.repositories.user_metadata_repository import UserMetadataRepository
from app.repositories.qdrant_vector_repository import QdrantVectorRepository
from app.config.config import backend_settings
from app.core.embedding_provider import get_embedding_provider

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


@shared_task(bind=True)
async def cleanup_expired_anonymous_users_task(
    self,
    inactivity_threshold_seconds: int = 43200  # 12 hours
) -> dict:
    """
    Celery periodic task to clean up expired anonymous user sessions.
    
    Finds all anonymous users with last activity older than inactivity threshold,
    then cascade-deletes all their data (metadata, documents, conversations, vectors).
    
    This task should be scheduled to run every 1-2 hours via Celery Beat.
    
    Args:
        inactivity_threshold_seconds (int): Inactivity threshold in seconds (default: 12 hours).
    
    Returns:
        dict: Summary of cleanup results including deleted users, documents, and conversations.
    
    Raises:
        Exception: If cleanup fails.
    """
    try:
        logger.info(f"Task {self.request.id} - Starting cleanup of expired anonymous users")
        
        # Initialize repositories
        factory = get_database_factory()
        mongo_db = factory.get_mongo_db()
        user_metadata_repo = UserMetadataRepository(mongo_db)
        
        # Get Qdrant vector repository for vector deletion
        qdrant_client = factory.get_qdrant_client()
        embedding_provider = get_embedding_provider()
        vector_repo = QdrantVectorRepository(
            client=qdrant_client,
            collection_name=backend_settings.QDRANT_COLLECTION_NAME,
            embedding_function=embedding_provider,
            vector_size=backend_settings.QDRANT_VECTOR_SIZE
        )
        
        # Find expired anonymous users
        expired_users = await user_metadata_repo.get_expired_anonymous_users(
            inactivity_threshold_seconds=inactivity_threshold_seconds
        )
        
        logger.info(f"Task {self.request.id} - Found {len(expired_users)} expired anonymous users")
        
        deleted_count = 0
        deleted_documents = 0
        deleted_conversations = 0
        failed_users = []
        
        # Cascade delete each expired user
        for user_doc in expired_users:
            user_id = user_doc["user_id"]
            try:
                # Delete vectors first
                await user_metadata_repo.delete_user_vectors(user_id, vector_repo)
                
                # Cascade delete user and all associated data
                success = await user_metadata_repo.cascade_delete_user(user_id)
                
                if success:
                    deleted_count += 1
                    logger.info(f"Task {self.request.id} - Deleted expired user: {user_id}")
                else:
                    logger.warning(f"Task {self.request.id} - Failed to delete user: {user_id}")
                    failed_users.append(user_id)
                    
            except Exception as e:
                logger.error(
                    f"Task {self.request.id} - Error deleting user {user_id}: {str(e)}",
                    exc_info=True
                )
                failed_users.append(user_id)
        
        result = {
            "deleted_users": deleted_count,
            "failed_users": len(failed_users),
            "failed_user_ids": failed_users,
            "total_expired_found": len(expired_users)
        }
        
        logger.info(
            f"Task {self.request.id} - Cleanup completed: "
            f"deleted={deleted_count}, failed={len(failed_users)}"
        )
        
        return result
        
    except Exception as exc:
        logger.error(
            f"Task {self.request.id} - Cleanup task failed: {str(exc)}",
            exc_info=True
        )
        raise

