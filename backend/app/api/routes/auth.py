"""
Authentication API endpoints.
Handles OAuth2 (Gmail) login/callback, token refresh, and logout.
"""

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, status, Response, Request
from fastapi.responses import JSONResponse
from uuid import uuid4

from app.auth.config import auth_settings
from app.auth.providers.google import GoogleOAuth2Provider
from app.auth.jwt_utils import TokenManager
from app.auth.constants import TOKEN_TYPE_REFRESH, PROVIDER_GOOGLE
from app.auth.exceptions import GoogleAuthError
from app.repositories.user_metadata_repository import UserMetadataRepository
from app.database.connection import get_database_factory

logger = logging.getLogger(__name__)

router = APIRouter()


def get_token_manager() -> TokenManager:
    """Get token manager instance."""
    return TokenManager(
        secret_key=auth_settings.JWT_SECRET_KEY,
        algorithm=auth_settings.JWT_ALGORITHM,
        access_token_expire_minutes=auth_settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        refresh_token_expire_days=auth_settings.REFRESH_TOKEN_EXPIRE_DAYS
    )


@router.get("/google/authorize")
async def authorize() -> dict:
    """
    Step 1: Get Google OAuth2 authorization URL.
    
    Frontend calls this to get the URL to redirect user to Google consent screen.
    
    Returns:
        dict: Contains authorization_url and state token.
    """
    try:
        # Generate CSRF protection state
        state = str(uuid4())
        
        # Initialize Google provider
        google_provider = GoogleOAuth2Provider(
            client_id=auth_settings.GOOGLE_CLIENT_ID,
            client_secret=auth_settings.GOOGLE_CLIENT_SECRET,
            redirect_uri=auth_settings.GOOGLE_REDIRECT_URI
        )
        
        # Get authorization URL
        auth_url = google_provider.get_authorization_url(state=state)
        
        logger.info(f"Generated authorization URL with state: {state}")
        
        return {
            "authorization_url": auth_url,
            "state": state
        }
    except Exception as e:
        logger.error(f"Failed to generate authorization URL: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate authorization URL"
        )


@router.post("/google/callback")
async def google_callback(
    code: str,
    state: Optional[str] = None
) -> JSONResponse:
    """
    Step 2: Handle Google OAuth2 callback.
    
    Exchange authorization code for tokens, create/fetch user,
    and return JWT access token + refresh token cookie.
    
    Args:
        code (str): Authorization code from Google.
        state (Optional[str]): CSRF state token (verification optional for now).
    
    Returns:
        JSONResponse: Contains access_token, token_type, and user info.
                     Sets refresh_token in httpOnly cookie.
    
    Raises:
        HTTPException: If callback fails.
    """
    try:
        logger.info(f"Processing OAuth callback with code: {code[:10]}...")
        
        # Initialize Google provider
        google_provider = GoogleOAuth2Provider(
            client_id=auth_settings.GOOGLE_CLIENT_ID,
            client_secret=auth_settings.GOOGLE_CLIENT_SECRET,
            redirect_uri=auth_settings.GOOGLE_REDIRECT_URI
        )
        
        # Exchange code for tokens
        google_tokens = await google_provider.exchange_code_for_token(code)
        logger.info("Successfully exchanged code for Google tokens")
        
        # Get user info from Google
        user_info = await google_provider.get_user_info(google_tokens["access_token"])
        logger.info(f"Retrieved Google user info: {user_info.email}")
        
        # Get or create user in database
        factory = get_database_factory()
        mongo_db = factory.get_mongo_db()
        user_metadata_repo = UserMetadataRepository(mongo_db)
        
        # Check if user already exists
        existing_user = await user_metadata_repo.get_by_provider_id(
            provider=PROVIDER_GOOGLE,
            provider_id=user_info.sub
        )
        
        if existing_user:
            # Update login info
            user = await user_metadata_repo.update_last_login(existing_user["user_id"])
            user_id = existing_user["user_id"]
            logger.info(f"Existing user logged in: {user_id}")
        else:
            # Create new user
            user_id = f"{PROVIDER_GOOGLE}_{user_info.sub}"
            user = await user_metadata_repo.create_user(
                user_id=user_id,
                is_anonymous=False,
                email=user_info.email,
                name=user_info.name,
                picture=user_info.picture,
                provider=PROVIDER_GOOGLE,
                provider_id=user_info.sub
            )
            logger.info(f"New user created: {user_id}")
        
        # Generate JWT tokens
        token_manager = get_token_manager()
        access_token = token_manager.create_access_token(user_id)
        refresh_token = token_manager.create_refresh_token(user_id)
        
        logger.info(f"Generated JWT tokens for user {user_id}")
        
        # Prepare response
        response = JSONResponse({
            "access_token": access_token,
            "token_type": "bearer",
            "user_id": user_id,
            "email": user.get("email"),
            "name": user.get("name"),
            "picture": user.get("picture")
        })
        
        # Set refresh token in httpOnly cookie
        response.set_cookie(
            key="refresh_token",
            value=refresh_token,
            max_age=auth_settings.REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60,
            httponly=True,  # Inaccessible to JavaScript (XSS protection)
            secure=True,    # HTTPS only
            samesite="strict"  # CSRF protection
        )
        
        logger.info(f"OAuth callback successful for user {user_id}")
        return response
        
    except GoogleAuthError as e:
        logger.error(f"Google authentication error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google authentication failed"
        )
    except Exception as e:
        logger.error(f"OAuth callback failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OAuth callback failed"
        )


@router.post("/refresh")
async def refresh_token(request: Request) -> JSONResponse:
    """
    Refresh access token using refresh token from httpOnly cookie.
    
    Called when access_token expires. Browser includes refresh_token cookie automatically.
    
    Returns:
        JSONResponse: Contains new access_token.
    
    Raises:
        HTTPException: If refresh fails.
    """
    try:
        # Extract refresh token from httpOnly cookie
        refresh_token_value = request.cookies.get("refresh_token")
        
        if not refresh_token_value:
            logger.warning("Refresh token missing from request")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh token missing"
            )
        
        # Validate refresh token
        token_manager = get_token_manager()
        
        try:
            payload = token_manager.verify_token(refresh_token_value, token_type=TOKEN_TYPE_REFRESH)
            user_id = payload.get("sub")
            
            if not user_id:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid refresh token claims"
                )
        except Exception as e:
            logger.warning(f"Refresh token validation failed: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired refresh token. Please login again."
            )
        
        # Generate new access token
        new_access_token = token_manager.create_access_token(user_id)
        logger.info(f"Refreshed access token for user {user_id}")
        
        return JSONResponse({
            "access_token": new_access_token,
            "token_type": "bearer"
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Token refresh failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Token refresh failed"
        )


@router.post("/logout")
async def logout(response: Response) -> dict:
    """
    Logout user by clearing refresh token cookie.
    
    Access token is cleared by frontend from localStorage/memory.
    
    Returns:
        dict: Success message.
    """
    try:
        # Clear refresh token cookie
        response.delete_cookie(
            key="refresh_token",
            httponly=True,
            secure=True,
            samesite="strict"
        )
        
        logger.info("User logged out successfully")
        
        return {"message": "Logged out successfully"}
        
    except Exception as e:
        logger.error(f"Logout failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Logout failed"
        )
