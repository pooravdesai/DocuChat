"""
User profile API endpoints.
Get and update authenticated user information.
"""

import logging
from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.dependencies import get_current_user
from app.repositories.user_metadata_repository import UserMetadataRepository
from app.database.connection import get_database_factory

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/me")
async def get_current_user_profile(user_id: str = Depends(get_current_user)) -> dict:
    """
    Get current authenticated user's profile.
    
    Args:
        user_id (str): Current user ID from JWT token.
    
    Returns:
        dict: User profile information.
    
    Raises:
        HTTPException: If user not found (shouldn't happen if token is valid).
    """
    try:
        factory = get_database_factory()
        mongo_db = factory.get_mongo_db()
        user_metadata_repo = UserMetadataRepository(mongo_db)
        
        user = await user_metadata_repo.get_user(user_id)
        
        if not user:
            logger.warning(f"User not found: {user_id}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        # Return public user info
        return {
            "user_id": user["user_id"],
            "email": user.get("email"),
            "name": user.get("name"),
            "picture": user.get("picture"),
            "created_at": user.get("created_at"),
            "last_login_at": user.get("last_login_at"),
            "login_count": user.get("login_count", 0)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get user profile: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get user profile"
        )


@router.get("/{user_id}")
async def get_user_profile(user_id: str) -> dict:
    """
    Get public user profile information.
    Available to anyone (no authentication required).
    
    Args:
        user_id (str): User ID to fetch.
    
    Returns:
        dict: Public user profile information.
    
    Raises:
        HTTPException: If user not found.
    """
    try:
        factory = get_database_factory()
        mongo_db = factory.get_mongo_db()
        user_metadata_repo = UserMetadataRepository(mongo_db)
        
        user = await user_metadata_repo.get_user(user_id)
        
        if not user:
            logger.warning(f"User not found: {user_id}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        # Return only public information
        return {
            "user_id": user["user_id"],
            "name": user.get("name"),
            "picture": user.get("picture"),
            "created_at": user.get("created_at")
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get user profile: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get user profile"
        )
