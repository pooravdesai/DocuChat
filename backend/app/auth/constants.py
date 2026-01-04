"""
Authentication constants and configuration values.
"""

# Session token header
SESSION_TOKEN_HEADER = "X-Session-Token"

# Anonymous user prefix
ANONYMOUS_USER_PREFIX = "anon_"

# Authenticated user header (for bearer token)
AUTHENTICATED_USER_HEADER = "Authorization"

# OAuth state cache expiration
OAUTH_STATE_CACHE_EXPIRE_SECONDS = 300  # 5 minutes

# Token types
TOKEN_TYPE_ACCESS = "access"
TOKEN_TYPE_REFRESH = "refresh"

# Provider names
PROVIDER_GOOGLE = "google"
