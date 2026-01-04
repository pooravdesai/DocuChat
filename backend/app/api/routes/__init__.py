"""
API routes module - consolidates all HTTP endpoint routers.
"""
from fastapi import APIRouter

from . import auth as auth_routes
from . import chat as chat_routes
from . import documents as documents_routes
from . import users as users_routes

router = APIRouter()

# Register all route modules with their prefixes and tags
router.include_router(auth_routes.router, prefix="/auth", tags=["auth"])
router.include_router(chat_routes.router, prefix="/chat", tags=["chat"])
router.include_router(documents_routes.router, prefix="/documents", tags=["documents"])
router.include_router(users_routes.router, prefix="/users", tags=["users"])

__all__ = ["router"]
