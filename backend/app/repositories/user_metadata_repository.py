"""
User Metadata Repository
Manages user metadata persistence in MongoDB.
Tracks user sessions (authenticated and anonymous), activity timestamps, and cascade deletion.
"""

import logging
from datetime import datetime
from typing import Optional
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import errors
from app.config.config import backend_settings

logger = logging.getLogger(__name__)


class UserMetadataRepository:
    """
    Repository for managing user metadata in MongoDB.
    
    Handles operations for:
    - Creating user metadata (authenticated and anonymous)
    - Updating last activity timestamps
    - Retrieving user metadata
    - Finding expired anonymous users
    - Cascade-deleting user and associated data
    """

    def __init__(self, db: AsyncIOMotorDatabase, collection_name: Optional[str] = None):
        """
        Initialize the user metadata repository.

        Args:
            db (AsyncIOMotorDatabase): Motor async MongoDB database instance.
            collection_name (Optional[str]): MongoDB collection name. Defaults to config value.
        """
        self.db = db
        self.collection_name = collection_name or backend_settings.MONGO_USER_METADATA_COLLECTION
        self.collection = db[self.collection_name]

    async def _ensure_indexes(self):
        """
        Ensure MongoDB indexes exist for efficient queries.
        Called during initialization.
        """
        try:
            # Index for finding expired anonymous users
            await self.collection.create_index("is_anonymous")
            await self.collection.create_index("last_activity_at")
            
            # Sparse indexes for OAuth lookups (only on authenticated users)
            await self.collection.create_index("email", sparse=True)
            await self.collection.create_index("provider_id", sparse=True)
            
            # Compound index for cleanup query
            await self.collection.create_index([
                ("is_anonymous", 1),
                ("last_activity_at", 1)
            ])
            
            logger.debug(f"Indexes ensured on {self.collection_name}")
        except errors.OperationFailure as e:
            logger.warning(f"Index creation failed: {str(e)}")

    async def create_user(
        self,
        user_id: str,
        is_anonymous: bool,
        email: Optional[str] = None,
        name: Optional[str] = None,
        picture: Optional[str] = None,
        provider: Optional[str] = None,
        provider_id: Optional[str] = None
    ) -> dict:
        """
        Create a new user metadata record.
        Supports both authenticated (OAuth) and anonymous users.

        Args:
            user_id (str): Unique user identifier.
            is_anonymous (bool): Whether this is an anonymous user.
            email (Optional[str]): User email (authenticated only).
            name (Optional[str]): User name (authenticated only).
            picture (Optional[str]): Profile picture URL (authenticated only).
            provider (Optional[str]): OAuth provider name (authenticated only).
            provider_id (Optional[str]): OAuth provider unique ID (authenticated only).

        Returns:
            dict: Created user metadata document.

        Raises:
            Exception: If creation fails.
        """
        try:
            now = datetime.utcnow()
            user_doc = {
                "user_id": user_id,
                "is_anonymous": is_anonymous,
                "created_at": now,
                "last_activity_at": now,
            }

            # Add OAuth fields for authenticated users only
            if not is_anonymous:
                user_doc.update({
                    "email": email,
                    "name": name,
                    "picture": picture,
                    "provider": provider,
                    "provider_id": provider_id,
                    "last_login_at": now,
                    "login_count": 1,
                })

            result = await self.collection.insert_one(user_doc)
            logger.info(f"Created user metadata: {user_id} (anonymous={is_anonymous})")
            return user_doc

        except errors.DuplicateKeyError:
            logger.warning(f"User already exists: {user_id}")
            # For authenticated users, update login info
            if not is_anonymous:
                return await self.update_last_login(user_id)
            return await self.get_user(user_id)
        except Exception as e:
            logger.error(f"Failed to create user metadata: {str(e)}", exc_info=True)
            raise

    async def get_user(self, user_id: str) -> Optional[dict]:
        """
        Retrieve user metadata by ID.

        Args:
            user_id (str): User identifier.

        Returns:
            Optional[dict]: User metadata document or None if not found.
        """
        try:
            user = await self.collection.find_one({"user_id": user_id})
            return user
        except Exception as e:
            logger.error(f"Failed to retrieve user {user_id}: {str(e)}", exc_info=True)
            raise

    async def update_last_activity(self, user_id: str) -> Optional[dict]:
        """
        Update the last activity timestamp for a user.
        Refreshes the session for both authenticated and anonymous users.

        Args:
            user_id (str): User identifier.

        Returns:
            Optional[dict]: Updated user metadata document or None if not found.
        """
        try:
            result = await self.collection.find_one_and_update(
                {"user_id": user_id},
                {"$set": {"last_activity_at": datetime.utcnow()}},
                return_document=True
            )
            if result:
                logger.debug(f"Updated last activity for user {user_id}")
            else:
                logger.warning(f"User not found for activity update: {user_id}")
            return result
        except Exception as e:
            logger.error(f"Failed to update activity for {user_id}: {str(e)}", exc_info=True)
            raise

    async def update_last_login(self, user_id: str) -> Optional[dict]:
        """
        Update last login timestamp and increment login count.
        Called when authenticated user logs in.

        Args:
            user_id (str): User identifier.

        Returns:
            Optional[dict]: Updated user metadata document or None if not found.
        """
        try:
            result = await self.collection.find_one_and_update(
                {"user_id": user_id},
                {
                    "$set": {"last_login_at": datetime.utcnow()},
                    "$inc": {"login_count": 1}
                },
                return_document=True
            )
            if result:
                logger.info(f"Updated login for user {user_id}")
            return result
        except Exception as e:
            logger.error(f"Failed to update login for {user_id}: {str(e)}", exc_info=True)
            raise

    async def get_by_email(self, email: str) -> Optional[dict]:
        """
        Get authenticated user by email.
        Used during OAuth callback to check if user already exists.

        Args:
            email (str): User email address.

        Returns:
            Optional[dict]: User metadata or None if not found.
        """
        try:
            user = await self.collection.find_one({
                "email": email,
                "is_anonymous": False
            })
            return user
        except Exception as e:
            logger.error(f"Failed to get user by email {email}: {str(e)}", exc_info=True)
            raise

    async def get_by_provider_id(self, provider: str, provider_id: str) -> Optional[dict]:
        """
        Get authenticated user by OAuth provider and provider ID.
        Used during OAuth callback to check if user already exists.

        Args:
            provider (str): OAuth provider name (e.g., "google").
            provider_id (str): Unique ID from provider (e.g., Google "sub").

        Returns:
            Optional[dict]: User metadata or None if not found.
        """
        try:
            user = await self.collection.find_one({
                "provider": provider,
                "provider_id": provider_id,
                "is_anonymous": False
            })
            return user
        except Exception as e:
            logger.error(f"Failed to get user by provider: {str(e)}", exc_info=True)
            raise

    async def get_expired_anonymous_users(
        self,
        inactivity_threshold_seconds: int = 43200  # 12 hours
    ) -> list:
        """
        Find all anonymous users that have expired due to inactivity.

        Args:
            inactivity_threshold_seconds (int): Inactivity threshold in seconds (default: 12 hours).

        Returns:
            list: List of expired anonymous user documents.
        """
        try:
            now = datetime.utcnow()
            from datetime import timedelta
            threshold = now - timedelta(seconds=inactivity_threshold_seconds)

            expired_users = await self.collection.find(
                {
                    "is_anonymous": True,
                    "last_activity_at": {"$lt": threshold}
                }
            ).to_list(None)

            logger.info(f"Found {len(expired_users)} expired anonymous users")
            return expired_users

        except Exception as e:
            logger.error(f"Failed to get expired users: {str(e)}", exc_info=True)
            raise

    async def cascade_delete_user(self, user_id: str) -> bool:
        """
        Delete a user and cascade-delete all associated data.
        
        Deletes:
        - User metadata record
        - All documents uploaded by this user
        - All conversations involving this user
        - All vectors associated with user's documents
        
        Uses MongoDB transactions for atomicity.

        Args:
            user_id (str): User identifier.

        Returns:
            bool: True if deletion succeeded, False if user not found.

        Raises:
            Exception: If cascade deletion fails.
        """
        try:
            logger.info(f"Starting cascade deletion for user {user_id}")

            # Use MongoDB session for transaction support
            async with await self.db.client.start_session() as session:
                async with session.start_transaction():
                    # 1. Delete user metadata
                    user_result = await self.collection.delete_one(
                        {"user_id": user_id},
                        session=session
                    )

                    if user_result.deleted_count == 0:
                        logger.warning(f"User not found for deletion: {user_id}")
                        return False

                    # 2. Delete all documents for this user
                    documents_result = await self.db[backend_settings.MONGO_DOCUMENTS_COLLECTION].delete_many(
                        {"user_id": user_id},
                        session=session
                    )
                    logger.info(f"Deleted {documents_result.deleted_count} documents for user {user_id}")

                    # 3. Delete all conversations for this user
                    conversations_result = await self.db[backend_settings.MONGO_CONVERSATIONS_COLLECTION].delete_many(
                        {"user_id": user_id},
                        session=session
                    )
                    logger.info(f"Deleted {conversations_result.deleted_count} conversations for user {user_id}")

                    # 4. Get all document IDs that were deleted (needed for vector deletion)
                    # Note: We already deleted them, so we need to get them first in real implementation
                    # For now, this is handled by the Celery task before calling this method
                    
                    logger.info(f"Cascade deletion completed for user {user_id}")
                    return True

        except Exception as e:
            logger.error(f"Failed cascade deletion for {user_id}: {str(e)}", exc_info=True)
            raise

    async def delete_user_vectors(self, user_id: str, vector_repo) -> int:
        """
        Delete all vectors associated with a user's documents.
        Called before cascade_delete_user to ensure vectors are cleaned up.

        Args:
            user_id (str): User identifier.
            vector_repo: Vector repository instance for deletion.

        Returns:
            int: Number of vectors deleted.
        """
        try:
            # Get all document IDs for this user
            documents = await self.db[backend_settings.MONGO_DOCUMENTS_COLLECTION].find(
                {"user_id": user_id}
            ).to_list(None)

            deleted_count = 0
            for doc in documents:
                try:
                    await vector_repo.delete_by_document_id(doc["document_id"])
                    deleted_count += 1
                except Exception as e:
                    logger.warning(f"Failed to delete vectors for document {doc['document_id']}: {str(e)}")

            logger.info(f"Deleted {deleted_count} vector records for user {user_id}")
            return deleted_count

        except Exception as e:
            logger.error(f"Failed to delete user vectors for {user_id}: {str(e)}", exc_info=True)
            raise
