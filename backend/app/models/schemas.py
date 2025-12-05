from datetime import datetime
from pydantic import BaseModel
from typing import List, Optional

from constants import DocumentStatus

class ChatMessage(BaseModel):
    user_id: str
    message: str
    timestamp: str

class DocumentUpload(BaseModel):
    user_id: str
    document_name: str
    document_content: str

class DocumentResponse(BaseModel):
    document_id: str
    user_id: str
    document_name: str
    upload_timestamp: str

class ChatHistoryResponse(BaseModel):
    messages: List[ChatMessage]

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