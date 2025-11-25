from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List

router = APIRouter()

class ChatMessage(BaseModel):
    user_id: str
    message: str

chat_history = []

@router.post("/send", response_model=ChatMessage)
async def send_message(chat_message: ChatMessage):
    chat_history.append(chat_message)
    return chat_message

@router.get("/history", response_model=List[ChatMessage])
async def get_chat_history():
    return chat_history

@router.delete("/clear")
async def clear_chat():
    chat_history.clear()
    return {"message": "Chat history cleared."}