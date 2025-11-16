from pydantic import BaseModel
from typing import List, Optional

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