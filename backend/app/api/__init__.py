# backend/app/api/__init__.py

from fastapi import APIRouter

router = APIRouter()

from . import chat, documents

router.include_router(chat.router, prefix="/chat", tags=["chat"])
router.include_router(documents.router, prefix="/documents", tags=["documents"])