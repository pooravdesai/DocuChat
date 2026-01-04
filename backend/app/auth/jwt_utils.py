"""
JWT token utilities.
Handles creation, validation, and decoding of JWT access and refresh tokens.
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Optional
import jwt

from app.auth.constants import TOKEN_TYPE_ACCESS, TOKEN_TYPE_REFRESH
from app.auth.exceptions import InvalidTokenError, TokenExpiredError

logger = logging.getLogger(__name__)


class TokenManager:
    """
    Manages JWT token creation and validation.
    Supports both access tokens (short-lived) and refresh tokens (long-lived).
    """

    def __init__(
        self,
        secret_key: str,
        algorithm: str = "HS256",
        access_token_expire_minutes: int = 30,
        refresh_token_expire_days: int = 7
    ):
        """
        Initialize token manager.

        Args:
            secret_key (str): Secret key for signing tokens.
            algorithm (str): JWT algorithm (default: HS256).
            access_token_expire_minutes (int): Access token expiration in minutes.
            refresh_token_expire_days (int): Refresh token expiration in days.
        """
        self.secret_key = secret_key
        self.algorithm = algorithm
        self.access_token_expire_minutes = access_token_expire_minutes
        self.refresh_token_expire_days = refresh_token_expire_days

    def create_access_token(self, user_id: str) -> str:
        """
        Create short-lived access token (30 minutes by default).
        Used for API requests.

        Args:
            user_id (str): User identifier.

        Returns:
            str: Encoded JWT token.
        """
        expire = datetime.utcnow() + timedelta(minutes=self.access_token_expire_minutes)
        payload = {
            "sub": user_id,  # Subject (user ID)
            "exp": expire,  # Expiration
            "iat": datetime.utcnow(),  # Issued at
            "type": TOKEN_TYPE_ACCESS  # Token type
        }
        token = jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
        logger.debug(f"Created access token for user {user_id}")
        return token

    def create_refresh_token(self, user_id: str) -> str:
        """
        Create long-lived refresh token (7 days by default).
        Used to obtain new access tokens.

        Args:
            user_id (str): User identifier.

        Returns:
            str: Encoded JWT token.
        """
        expire = datetime.utcnow() + timedelta(days=self.refresh_token_expire_days)
        payload = {
            "sub": user_id,
            "exp": expire,
            "iat": datetime.utcnow(),
            "type": TOKEN_TYPE_REFRESH  # Mark as refresh token
        }
        token = jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
        logger.debug(f"Created refresh token for user {user_id}")
        return token

    def verify_token(self, token: str, token_type: str = TOKEN_TYPE_ACCESS) -> Dict:
        """
        Verify and decode token.

        Args:
            token (str): JWT token string.
            token_type (str): Expected token type ("access" or "refresh").

        Returns:
            Dict: Decoded payload if valid.

        Raises:
            TokenExpiredError: Token has expired.
            InvalidTokenError: Token is invalid.
        """
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])

            # Verify token type
            if payload.get("type") != token_type:
                raise InvalidTokenError(f"Expected {token_type} token, got {payload.get('type')}")

            logger.debug(f"Token verified for user {payload['sub']}")
            return payload

        except jwt.ExpiredSignatureError:
            logger.warning("Token has expired")
            raise TokenExpiredError("Token has expired")
        except jwt.InvalidTokenError as e:
            logger.warning(f"Invalid token: {str(e)}")
            raise InvalidTokenError(f"Invalid token: {str(e)}")

    def get_user_id_from_token(self, token: str) -> Optional[str]:
        """
        Extract user_id from token without validation.
        Use only when you can't verify token but need to extract user info.

        Args:
            token (str): JWT token string.

        Returns:
            Optional[str]: User ID if found, None otherwise.
        """
        try:
            payload = jwt.decode(token, options={"verify_signature": False})
            return payload.get("sub")
        except Exception as e:
            logger.warning(f"Failed to extract user ID from token: {str(e)}")
            return None
