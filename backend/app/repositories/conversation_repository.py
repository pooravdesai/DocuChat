"""
Conversation Repository
Manages chat conversation persistence in MongoDB.
Stores conversation history, messages, and metadata for RAG interactions.
"""

import logging
from datetime import datetime
from typing import List, Optional
from uuid import uuid4
from motor.motor_asyncio import AsyncIOMotorDatabase
from app.models.schemas import ConversationMetadata, RAGMessage
from app.config.config import backend_settings
from app.constants import DocumentStatus

logger = logging.getLogger(__name__)


class ConversationRepository:
    """
    Repository for managing chat conversations in MongoDB.
    
    Handles CRUD operations for conversations, including:
    - Creating new conversations
    - Appending messages to conversations
    - Retrieving conversation history
    - Listing conversations by user
    - Deleting conversations
    - Enforcing message retention limits
    """

    def __init__(self, db: AsyncIOMotorDatabase, max_messages: int = 50, collection_name: Optional[str] = None):
        """
        Initialize the conversation repository.

        Args:
            db (AsyncIOMotorDatabase): Motor async MongoDB database instance.
            max_messages (int): Maximum messages to keep per conversation.
            collection_name (Optional[str]): MongoDB collection name. Defaults to config value.
        """
        self.db = db
        self.collection_name = collection_name or backend_settings.MONGO_CONVERSATIONS_COLLECTION
        self.collection = db[self.collection_name]
        self.max_messages = max_messages

    async def create(
        self,
        user_id: str,
        document_ids: List[str],
        title: Optional[str] = None
    ) -> ConversationMetadata:
        """
        Create a new conversation.

        Args:
            user_id (str): ID of the user initiating the conversation.
            document_ids (List[str]): IDs of documents to be queried.
            title (Optional[str]): Optional conversation title.

        Returns:
            ConversationMetadata: The created conversation.
        """
        conversation_id = str(uuid4())
        now = datetime.utcnow()

        conversation = {
            "_id": conversation_id,
            "conversation_id": conversation_id,
            "user_id": user_id,
            "document_ids": document_ids,
            "messages": [],
            "title": title or f"Conversation {now.strftime('%Y-%m-%d %H:%M')}",
            "created_at": now,
            "updated_at": now
        }

        try:
            await self.collection.insert_one(conversation)
            logger.info(f"Created new conversation {conversation_id} for user {user_id}")

            return ConversationMetadata(**conversation)
        except Exception as e:
            logger.error(f"Failed to create conversation: {str(e)}", exc_info=True)
            raise

    async def get_by_id(self, conversation_id: str) -> Optional[ConversationMetadata]:
        """
        Retrieve a conversation by ID.

        Args:
            conversation_id (str): The conversation ID.

        Returns:
            Optional[ConversationMetadata]: The conversation, or None if not found.
        """
        try:
            conv_doc = await self.collection.find_one({"_id": conversation_id})
            if conv_doc:
                return ConversationMetadata(**conv_doc)
            return None
        except Exception as e:
            logger.error(
                f"Failed to retrieve conversation {conversation_id}: {str(e)}",
                exc_info=True
            )
            raise

    async def list_by_user(self, user_id: str) -> List[ConversationMetadata]:
        """
        List all conversations for a user.

        Args:
            user_id (str): The user ID.

        Returns:
            List[ConversationMetadata]: List of conversations.
        """
        try:
            cursor = self.collection.find({"user_id": user_id}).sort(
                "updated_at", -1  # Most recent first
            )
            conversations = await cursor.to_list(length=None)
            return [ConversationMetadata(**conv) for conv in conversations]
        except Exception as e:
            logger.error(
                f"Failed to list conversations for user {user_id}: {str(e)}",
                exc_info=True
            )
            raise

    async def add_message(
        self,
        conversation_id: str,
        user_id: str,
        role: str,
        content: str,
        sources: Optional[List[dict]] = None
    ) -> ConversationMetadata:
        """
        Add a message to a conversation.
        
        Verifies that the user owns the conversation before adding message.

        Args:
            conversation_id (str): The conversation ID.
            user_id (str): The user ID (for authorization check).
            role (str): Message role ("user" or "assistant").
            content (str): Message content.
            sources (Optional[List[dict]]): Source documents (for assistant messages).

        Returns:
            ConversationMetadata: Updated conversation.

        Raises:
            ValueError: If conversation not found or user unauthorized.
        """
        if role not in ["user", "assistant"]:
            raise ValueError(f"Invalid role: {role}. Must be 'user' or 'assistant'")

        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow(),
            "sources": sources
        }

        try:
            # Append message and update timestamp (check ownership via user_id)
            result = await self.collection.find_one_and_update(
                {
                    "_id": conversation_id,
                    "user_id": user_id  # Ensure user owns this conversation
                },
                {
                    "$push": {
                        "messages": {
                            # Use $each with $slice to enforce max message limit
                            "$each": [message],
                            "$slice": -self.max_messages  # Keep last N messages
                        }
                    },
                    "$set": {"updated_at": datetime.utcnow()}
                },
                return_document=True
            )

            if not result:
                raise ValueError(f"Conversation {conversation_id} not found or unauthorized")

            logger.debug(
                f"Added {role} message to conversation {conversation_id} "
                f"({len(result.get('messages', []))} total messages)"
            )

            return ConversationMetadata(**result)
        except Exception as e:
            logger.error(
                f"Failed to add message to conversation {conversation_id}: {str(e)}",
                exc_info=True
            )
            raise

    async def delete(self, conversation_id: str) -> bool:
        """
        Delete a conversation.

        Args:
            conversation_id (str): The conversation ID.

        Returns:
            bool: True if deleted, False if not found.
        """
        try:
            result = await self.collection.delete_one({"_id": conversation_id})
            if result.deleted_count > 0:
                logger.info(f"Deleted conversation {conversation_id}")
                return True
            return False
        except Exception as e:
            logger.error(
                f"Failed to delete conversation {conversation_id}: {str(e)}",
                exc_info=True
            )
            raise

    async def cleanup_old_conversations(self, retention_days: int = 30) -> int:
        """
        Delete conversations older than retention period.
        
        This should be run periodically (e.g., daily Celery beat task).

        Args:
            retention_days (int): Days to retain conversations.

        Returns:
            int: Number of conversations deleted.
        """
        from datetime import timedelta

        cutoff_date = datetime.utcnow() - timedelta(days=retention_days)

        try:
            result = await self.collection.delete_many({
                "created_at": {"$lt": cutoff_date}
            })

            if result.deleted_count > 0:
                logger.info(f"Cleaned up {result.deleted_count} old conversations")

            return result.deleted_count
        except Exception as e:
            logger.error(
                f"Failed to cleanup old conversations: {str(e)}",
                exc_info=True
            )
            raise

    async def update_title(
        self,
        conversation_id: str,
        title: str
    ) -> Optional[ConversationMetadata]:
        """
        Update conversation title.

        Args:
            conversation_id (str): The conversation ID.
            title (str): New title.

        Returns:
            Optional[ConversationMetadata]: Updated conversation, or None if not found.
        """
        try:
            result = await self.collection.find_one_and_update(
                {"_id": conversation_id},
                {
                    "$set": {
                        "title": title,
                        "updated_at": datetime.utcnow()
                    }
                },
                return_document=True
            )

            if result:
                return ConversationMetadata(**result)
            return None
        except Exception as e:
            logger.error(
                f"Failed to update title for conversation {conversation_id}: {str(e)}",
                exc_info=True
            )
            raise
