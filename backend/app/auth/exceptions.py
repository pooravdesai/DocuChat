"""
Custom authentication exceptions.
"""


class AuthException(Exception):
    """Base authentication exception."""
    pass


class InvalidTokenError(AuthException):
    """Token signature or format is invalid."""
    pass


class TokenExpiredError(AuthException):
    """Token has expired."""
    pass


class InvalidAuthStateError(AuthException):
    """OAuth state validation failed (CSRF protection)."""
    pass


class GoogleAuthError(AuthException):
    """Google OAuth2 operation failed."""
    pass


class UserNotFoundError(AuthException):
    """User not found in database."""
    pass
