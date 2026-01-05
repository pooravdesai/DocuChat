from datetime import datetime
from pydantic import BaseModel
from typing import List, Optional

from constants import DocumentStatus

class DocumentMetadata(BaseModel):
    """
    Represents metadata about a document stored in MongoDB.
    """
    document_id: str
    filename: str
    user_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    file_size: int
    status: str = DocumentStatus.CREATED  # Default status is "created"

class SearchResult(BaseModel):
    """
    Represents a search result from a semantic search query.
    """
    document_id: str
    chunk_text: str
    similarity_score: float
    chunk_index: int = 0
    filename: Optional[str] = None


class RAGMessage(BaseModel):
    """
    A single message in a RAG conversation.
    """
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime
    sources: Optional[List[SearchResult]] = None  # For assistant messages


class ConversationMetadata(BaseModel):
    """
    Metadata for a conversation stored in MongoDB.
    """
    conversation_id: str
    user_id: str
    document_ids: List[str]  # Specific documents this conversation is about
    messages: List[RAGMessage]
    created_at: datetime
    updated_at: datetime
    title: Optional[str] = None  # Auto-generated from first message


class RAGResponse(BaseModel):
    """
    Response from a RAG query endpoint.
    """
    answer: str
    sources: List[SearchResult]
    conversation_id: Optional[str] = None


class SearchQuery(BaseModel):
    """
    Request model for semantic search.
    """
    query: str
    top_k: int = 5
    document_ids: Optional[List[str]] = None  # Filter to specific documents
    # Note: user_id is injected via dependency, not from request


class RAGQuery(BaseModel):
    """
    Request model for RAG query with LLM response.
    
    Supports optional conversation history for context-aware queries.
    If conversation_id is provided but conversation_history is empty,
    backend will fetch recent messages from database.
    """
    query: str
    conversation_id: Optional[str] = None  # Continue existing conversation
    document_ids: Optional[List[str]] = None
    top_k: int = 5
    conversation_history: Optional[List[RAGMessage]] = []  # Context for LLM
    # Note: user_id is injected via dependency, not from request


class StreamingChunk(BaseModel):
    """
    Represents a chunk in streaming response.
    Used for SSE (Server-Sent Events) streaming format.
    """
    type: str  # "content" | "sources" | "error" | "done"
    content: Optional[str] = None  # For content chunks
    sources: Optional[List[SearchResult]] = None  # For final sources
    error: Optional[str] = None  # For error chunks


class StreamingRAGResponse(BaseModel):
    """
    Complete RAG response from streaming endpoint.
    Contains all chunks received during stream.
    Used by frontend to reconstruct full response.
    """
    answer: str  # Complete assembled answer
    sources: List[SearchResult]
    conversation_id: Optional[str] = None