"""
Chat/RAG API Endpoints
Provides HTTP endpoints for semantic search, RAG queries, and conversation management.
"""

import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from app.models.schemas import (
    SearchQuery,
    SearchResult,
    RAGQuery,
    RAGResponse,
    ConversationMetadata,
    RAGMessage
)
from app.repositories.conversation_repository import ConversationRepository
from backend.app.core.chat_service import ChatService
from app.core.embedding_provider import get_embedding_provider
from app.dependencies import get_chat_service, get_conversation_repository, get_user_id

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/search", response_model=List[SearchResult])
async def search_documents(
    query: SearchQuery,
    user_id: str = Depends(get_user_id),
    chat_service: ChatService = Depends(get_chat_service)
) -> List[SearchResult]:
    """
    Semantic search without LLM response generation.
    
    Returns relevant document chunks ranked by similarity.
    Only searches documents owned by the user.

    Args:
        query (SearchQuery): Search parameters including query text and filters.
        user_id (str): Injected user ID (authenticated or anonymous).
        chat_service (ChatService): Injected chat service.

    Returns:
        List[SearchResult]: Ranked search results with metadata.

    Raises:
        HTTPException: If search fails.
    """
    try:
        logger.info(f"Search request: '{query.query}' (top_k={query.top_k}), User: {user_id}")

        embedding_provider = get_embedding_provider()
        results = await chat_service.search(
            query=query.query,
            embedding_provider=embedding_provider,
            user_id=user_id,
            top_k=query.top_k,
            document_ids=query.document_ids
        )

        logger.info(f"Search completed: {len(results)} results")
        return results

    except ValueError as e:
        logger.warning(f"Search validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Search failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Search failed")


@router.post("/query", response_model=RAGResponse)
async def query_with_rag(
    query: RAGQuery,
    user_id: str = Depends(get_user_id),
    chat_service: ChatService = Depends(get_chat_service),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository)
) -> RAGResponse:
    """
    RAG query with LLM response generation.
    
    Retrieves relevant documents and uses LLM to generate an answer.
    Only retrieves documents owned by the user.

    Args:
        query (RAGQuery): Query parameters including conversation context.
        user_id (str): Injected user ID (authenticated or anonymous).
        chat_service (ChatService): Injected chat service.
        conversation_repo (ConversationRepository): Injected conversation repository.

    Returns:
        RAGResponse: Generated answer with source documents.

    Raises:
        HTTPException: If query fails or conversation not found/unauthorized.
    """
    try:
        logger.info(f"RAG query: '{query.query}', User: {user_id}")

        embedding_provider = get_embedding_provider()

        # Generate RAG response
        rag_response = await chat_service.query_with_rag(
            query=query.query,
            embedding_provider=embedding_provider,
            user_id=user_id,
            top_k=query.top_k,
            document_ids=query.document_ids
        )

        # If conversation_id provided, append to conversation history
        if query.conversation_id:
            try:
                # Add user message
                await conversation_repo.add_message(
                    conversation_id=query.conversation_id,
                    user_id=user_id,
                    role="user",
                    content=query.query
                )

                # Add assistant response with sources
                source_dicts = [
                    {
                        "document_id": s.document_id,
                        "chunk_text": s.chunk_text,
                        "similarity_score": s.similarity_score,
                        "filename": s.filename
                    }
                    for s in rag_response.sources
                ]

                await conversation_repo.add_message(
                    conversation_id=query.conversation_id,
                    user_id=user_id,
                    role="assistant",
                    content=rag_response.answer,
                    sources=source_dicts
                )

                rag_response.conversation_id = query.conversation_id
                logger.info(f"Added messages to conversation {query.conversation_id}")

            except ValueError as e:
                logger.warning(f"Conversation not found or unauthorized: {str(e)}")
                # Still return RAG response even if conversation append fails

        logger.info(f"RAG query completed: {len(rag_response.sources)} sources")
        return rag_response

    except ValueError as e:
        logger.warning(f"Query validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"RAG query failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Query failed")


# ==================== Conversation Management Endpoints ====================


@router.post("/conversations", response_model=ConversationMetadata)
async def create_conversation(
    document_ids: List[str] = Query(...),
    title: Optional[str] = None,
    user_id: str = Depends(get_user_id),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository)
) -> ConversationMetadata:
    """
    Create a new conversation.

    Args:
        document_ids (List[str]): Document IDs to query (must belong to user).
        title (Optional[str]): Optional conversation title.
        user_id (str): Injected user ID (authenticated or anonymous).
        conversation_repo (ConversationRepository): Injected repo.

    Returns:
        ConversationMetadata: Created conversation metadata.

    Raises:
        HTTPException: If creation fails or unauthorized.
    """
    try:
        logger.info(f"Creating conversation for user {user_id}")

        conversation = await conversation_repo.create(
            user_id=user_id,
            document_ids=document_ids,
            title=title
        )

        logger.info(f"Created conversation {conversation.conversation_id}")
        return conversation

    except Exception as e:
        logger.error(f"Failed to create conversation: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to create conversation")


@router.get("/conversations/{conversation_id}", response_model=ConversationMetadata)
async def get_conversation(
    conversation_id: str,
    user_id: str = Depends(get_user_id),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository)
) -> ConversationMetadata:
    """
    Retrieve a conversation by ID.
    
    Only allows access to conversations owned by the user.

    Args:
        conversation_id (str): Conversation ID.
        user_id (str): Injected user ID (authenticated or anonymous).
        conversation_repo (ConversationRepository): Injected repo.

    Returns:
        ConversationMetadata: Conversation metadata.

    Raises:
        HTTPException: If conversation not found or unauthorized.
    """
    try:
        conversation = await conversation_repo.get_by_id(conversation_id)

        if not conversation:
            logger.warning(f"Conversation not found: {conversation_id}")
            raise HTTPException(status_code=404, detail="Conversation not found")

        # Verify user ownership
        if conversation.user_id != user_id:
            logger.warning(f"Unauthorized access to conversation {conversation_id} by user {user_id}")
            raise HTTPException(status_code=403, detail="Unauthorized")

        logger.info(f"Retrieved conversation {conversation_id}")
        return conversation

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to retrieve conversation: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to retrieve conversation")


@router.get("/conversations", response_model=List[ConversationMetadata])
async def list_conversations(
    user_id: str = Depends(get_user_id),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository)
) -> List[ConversationMetadata]:
    """
    List conversations for the authenticated/anonymous user.

    Args:
        user_id (str): Injected user ID (authenticated or anonymous).
        conversation_repo (ConversationRepository): Injected repo.

    Returns:
        List[ConversationMetadata]: User's conversations.

    Raises:
        HTTPException: If list fails.
    """
    try:
        logger.info(f"Listing conversations for user {user_id}")

        conversations = await conversation_repo.list_by_user(user_id)

        logger.info(f"Retrieved {len(conversations)} conversations for user {user_id}")
        return conversations

    except Exception as e:
        logger.error(f"Failed to list conversations: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to list conversations")


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    user_id: str = Depends(get_user_id),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository)
):
    """
    Delete a conversation.
    
    Only allows deletion of conversations owned by the user.

    Args:
        conversation_id (str): Conversation ID.
        user_id (str): Injected user ID (authenticated or anonymous).
        conversation_repo (ConversationRepository): Injected repo.

    Returns:
        dict: Deletion status.

    Raises:
        HTTPException: If deletion fails or unauthorized.
    """
    try:
        logger.info(f"Deleting conversation {conversation_id} for user {user_id}")

        # Get conversation to verify ownership
        conversation = await conversation_repo.get_by_id(conversation_id)
        if conversation and conversation.user_id != user_id:
            logger.warning(f"Unauthorized deletion attempt for conversation {conversation_id}")
            raise HTTPException(status_code=403, detail="Unauthorized")

        deleted = await conversation_repo.delete(conversation_id)

        if not deleted:
            logger.warning(f"Conversation not found: {conversation_id}")
            raise HTTPException(status_code=404, detail="Conversation not found")

        logger.info(f"Deleted conversation {conversation_id}")
        return {"status": "deleted", "conversation_id": conversation_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete conversation: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to delete conversation")


@router.put("/conversations/{conversation_id}/title")
async def update_conversation_title(
    conversation_id: str,
    title: str,
    user_id: str = Depends(get_user_id),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository)
) -> ConversationMetadata:
    """
    Update conversation title.
    
    Only allows updates to conversations owned by the user.

    Args:
        conversation_id (str): Conversation ID.
        title (str): New title.
        user_id (str): Injected user ID (authenticated or anonymous).
        conversation_repo (ConversationRepository): Injected repo.

    Returns:
        ConversationMetadata: Updated conversation.

    Raises:
        HTTPException: If update fails or unauthorized.
    """
    try:
        logger.info(f"Updating title for conversation {conversation_id} by user {user_id}")

        # Get conversation to verify ownership
        conversation = await conversation_repo.get_by_id(conversation_id)
        if conversation and conversation.user_id != user_id:
            logger.warning(f"Unauthorized update attempt for conversation {conversation_id}")
            raise HTTPException(status_code=403, detail="Unauthorized")

        conversation = await conversation_repo.update_title(
            conversation_id=conversation_id,
            title=title
        )

        if not conversation:
            logger.warning(f"Conversation not found: {conversation_id}")
            raise HTTPException(status_code=404, detail="Conversation not found")

        logger.info(f"Updated conversation {conversation_id} title to: {title}")
        return conversation

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update conversation title: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to update conversation")
