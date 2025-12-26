"""
Session Manager
Handles anonymous and authenticated user session management.
Generates session tokens, manages session expiration, and user ID creation.
"""

import logging
from datetime import datetime, timedelta
from uuid import uuid4
from typing import Optional, Tuple
from fastapi import Request

logger = logging.getLogger(__name__)

# Session token header name
SESSION_TOKEN_HEADER = "X-Session-Token"
AUTHENTICATED_USER_HEADER = "X-User-ID"  # For authenticated users

# Anonymous user ID prefix
ANONYMOUS_USER_PREFIX = "anon_"

# Session inactivity timeout (12 hours)
INACTIVITY_TIMEOUT_SECONDS = 12 * 60 * 60


def generate_anonymous_user_id() -> str:
    """
    Generate a unique anonymous user ID for browser-based sessions.
    Format: anon_<uuid>
    
    Returns:
        str: Generated anonymous user ID.
    """
    user_id = f"{ANONYMOUS_USER_PREFIX}{uuid4()}"
    logger.debug(f"Generated anonymous user ID: {user_id}")
    return user_id


def calculate_session_expiry(inactivity_timeout: int = INACTIVITY_TIMEOUT_SECONDS) -> datetime:
    """
    Calculate session expiration time based on inactivity timeout.
    
    Args:
        inactivity_timeout (int): Inactivity timeout in seconds (default: 12 hours).
    
    Returns:
        datetime: UTC timestamp when session expires.
    """
    expiry = datetime.utcnow() + timedelta(seconds=inactivity_timeout)
    logger.debug(f"Session expires at: {expiry}")
    return expiry


def extract_session_token(request: Request) -> Optional[str]:
    """
    Extract session token from request headers.
    Checks for X-Session-Token header.
    
    Args:
        request (Request): FastAPI request object.
    
    Returns:
        Optional[str]: Session token if present, None otherwise.
    """
    token = request.headers.get(SESSION_TOKEN_HEADER)
    if token:
        logger.debug(f"Extracted session token from request")
    return token


def extract_authenticated_user_id(request: Request) -> Optional[str]:
    """
    Extract authenticated user ID from request headers.
    Checks for X-User-ID header (from authentication middleware).
    
    Args:
        request (Request): FastAPI request object.
    
    Returns:
        Optional[str]: Authenticated user ID if present, None otherwise.
    """
    user_id = request.headers.get(AUTHENTICATED_USER_HEADER)
    if user_id:
        logger.debug(f"Extracted authenticated user ID from request")
    return user_id


def is_anonymous_user(user_id: str) -> bool:
    """
    Check if a user ID represents an anonymous user.
    Anonymous users have IDs starting with 'anon_'.
    
    Args:
        user_id (str): User identifier.
    
    Returns:
        bool: True if user is anonymous, False otherwise.
    """
    return user_id.startswith(ANONYMOUS_USER_PREFIX)


def get_or_create_session_context(request: Request) -> Tuple[str, bool, Optional[datetime]]:
    """
    Extract or create a session context for the request.
    
    Handles both authenticated and anonymous users:
    - Authenticated users: Extracted from X-User-ID header
    - Anonymous users: Extract existing session token or generate new one
    
    Args:
        request (Request): FastAPI request object.
    
    Returns:
        Tuple[str, bool, Optional[datetime]]: 
            - user_id (str): The user identifier
            - is_anonymous (bool): Whether user is anonymous
            - session_expires_at (Optional[datetime]): Expiration for anonymous sessions
    """
    # Try to get authenticated user first
    authenticated_user = extract_authenticated_user_id(request)
    if authenticated_user:
        logger.debug(f"Using authenticated user: {authenticated_user}")
        return authenticated_user, False, None
    
    # No authenticated user, handle anonymous session
    session_token = extract_session_token(request)
    
    if session_token:
        # Existing anonymous session
        logger.debug(f"Using existing anonymous session: {session_token}")
        return session_token, True, calculate_session_expiry()
    
    # New anonymous session - generate session token
    new_user_id = generate_anonymous_user_id()
    logger.info(f"Creating new anonymous session: {new_user_id}")
    
    return new_user_id, True, calculate_session_expiry()
