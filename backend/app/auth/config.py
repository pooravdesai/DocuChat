"""
Authentication configuration.
OAuth2 and JWT settings from environment variables.
"""

from pydantic_settings import BaseSettings


class AuthSettings(BaseSettings):
    """Authentication configuration."""

    # Google OAuth2
    GOOGLE_CLIENT_ID: str
    GOOGLE_CLIENT_SECRET: str
    GOOGLE_REDIRECT_URI: str

    # JWT
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Anonymous session
    ANONYMOUS_SESSION_TIMEOUT_HOURS: int = 12

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Create singleton instance
auth_settings = AuthSettings()
