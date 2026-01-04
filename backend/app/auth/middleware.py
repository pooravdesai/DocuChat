"""
Authentication middleware.
Optionally extracts and validates JWT tokens from requests.
Can be used for logging or automatic token validation.
"""

import logging
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

logger = logging.getLogger(__name__)


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Optional middleware for authentication logging.
    Extracts user ID from JWT and adds to request state for logging.
    Does not enforce authentication (that's done via dependencies).
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Process request and optionally extract user ID.

        Args:
            request (Request): Incoming request.
            call_next: Next middleware/handler.

        Returns:
            Response: Response from handler.
        """
        # Extract bearer token if present
        auth_header = request.headers.get("Authorization", "")

        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            # Store token in request state for logging or other purposes
            request.state.token = token

            # Optionally decode token (without validation) for user_id
            from app.auth.jwt_utils import TokenManager
            from app.auth.config import auth_settings

            token_manager = TokenManager(
                secret_key=auth_settings.JWT_SECRET_KEY,
                algorithm=auth_settings.JWT_ALGORITHM
            )

            user_id = token_manager.get_user_id_from_token(token)
            if user_id:
                request.state.user_id = user_id
                logger.debug(f"Request from authenticated user: {user_id}")

        # Also extract anonymous session token
        session_token = request.headers.get("X-Session-Token")
        if session_token:
            request.state.session_token = session_token

        # Call next middleware/handler
        response = await call_next(request)

        return response
