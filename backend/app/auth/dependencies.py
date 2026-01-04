"""
FastAPI dependency injection for authentication.
Provides authenticated user ID for protected routes.
"""

import logging
from typing import Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthenticationCredentials
from fastapi import Request

from app.auth.jwt_utils import TokenManager
from app.auth.config import auth_settings
from app.auth.constants import SESSION_TOKEN_HEADER, ANONYMOUS_USER_PREFIX
from app.auth.exceptions import InvalidTokenError, TokenExpiredError

logger = logging.getLogger(__name__)

# HTTP Bearer scheme for automatic Swagger UI support
oauth2_scheme = HTTPBearer(auto_error=False)

# Token manager singleton
_token_manager = None


def get_token_manager() -> TokenManager:
    """Get or create token manager singleton."""
    global _token_manager
    if _token_manager is None:
        _token_manager = TokenManager(
            secret_key=auth_settings.JWT_SECRET_KEY,
            algorithm=auth_settings.JWT_ALGORITHM,
            access_token_expire_minutes=auth_settings.ACCESS_TOKEN_EXPIRE_MINUTES,
            refresh_token_expire_days=auth_settings.REFRESH_TOKEN_EXPIRE_DAYS
        )
    return _token_manager


async def get_current_user(
    credentials: Optional[HTTPAuthenticationCredentials] = Depends(oauth2_scheme)
) -> str:
    """
    Extract and validate user from JWT access token.
    Raises 401 if token is missing, invalid, or expired.

    Args:
        credentials (Optional[HTTPAuthenticationCredentials]): Bearer token from Authorization header.

    Returns:
        str: Authenticated user ID.

    Raises:
        HTTPException: If token is invalid or expired (401).
    """
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"}
        )

    token = credentials.credentials
    token_manager = get_token_manager()

    try:
        payload = token_manager.verify_token(token, token_type="access")
        user_id = payload.get("sub")

        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token claims",
                headers={"WWW-Authenticate": "Bearer"}
            )

        logger.debug(f"Authenticated user: {user_id}")
        return user_id

    except TokenExpiredError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token expired",
            headers={"WWW-Authenticate": "Bearer"}
        )
    except InvalidTokenError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"}
        )


async def get_user_or_anonymous(request: Request) -> str:
    """
    Extract user ID from JWT token or fall back to anonymous session token.
    Always returns a user ID (authenticated or anonymous tab-scoped session).

    Flow:
    1. Try to extract JWT from Authorization header
    2. Fall back to X-Session-Token header (anonymous)
    3. Generate new anonymous session if neither found

    Args:
        request (Request): FastAPI request object.

    Returns:
        str: User ID (either authenticated or anonymous).
    """
    # Try JWT first
    auth_header = request.headers.get("Authorization", "")

    if auth_header.startswith("Bearer "):
        token = auth_header[7:]  # Remove "Bearer " prefix
        token_manager = get_token_manager()

        try:
            payload = token_manager.verify_token(token, token_type="access")
            user_id = payload.get("sub")

            if user_id:
                logger.debug(f"Authenticated user: {user_id}")
                return user_id
        except (TokenExpiredError, InvalidTokenError) as e:
            logger.debug(f"JWT validation failed: {str(e)}")
            # Fall through to anonymous

    # Fall back to anonymous session token
    session_token = request.headers.get(SESSION_TOKEN_HEADER)

    if session_token and session_token.startswith(ANONYMOUS_USER_PREFIX):
        logger.debug(f"Anonymous user: {session_token}")
        return session_token

    # Generate new anonymous session ID
    from uuid import uuid4
    new_anon_id = f"{ANONYMOUS_USER_PREFIX}{uuid4()}"
    logger.info(f"Created new anonymous session: {new_anon_id}")
    return new_anon_id


async def get_current_user_optional(request: Request) -> Optional[str]:
    """
    Try to extract authenticated user from JWT.
    Returns None if no valid token found (doesn't require authentication).

    Args:
        request (Request): FastAPI request object.

    Returns:
        Optional[str]: User ID if authenticated, None otherwise.
    """
    auth_header = request.headers.get("Authorization", "")

    if not auth_header.startswith("Bearer "):
        return None

    token = auth_header[7:]
    token_manager = get_token_manager()

    try:
        payload = token_manager.verify_token(token, token_type="access")
        user_id = payload.get("sub")
        logger.debug(f"Optional authenticated user: {user_id}")
        return user_id
    except (TokenExpiredError, InvalidTokenError):
        return None
