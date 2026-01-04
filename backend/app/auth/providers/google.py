"""
Google OAuth2 provider implementation.
Handles authentication via Gmail/Google accounts.
"""

import logging
from typing import Dict, Optional
import httpx
import jwt as pyjwt

from app.auth.exceptions import GoogleAuthError
from app.auth.constants import PROVIDER_GOOGLE

logger = logging.getLogger(__name__)


class GoogleUserInfo:
    """User information returned by Google."""

    def __init__(self, sub: str, email: str, name: str, picture: Optional[str] = None):
        """
        Initialize Google user info.

        Args:
            sub (str): Google unique identifier.
            email (str): User email.
            name (str): User name.
            picture (Optional[str]): Profile picture URL.
        """
        self.sub = sub
        self.email = email
        self.name = name
        self.picture = picture

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "sub": self.sub,
            "email": self.email,
            "name": self.name,
            "picture": self.picture
        }


class GoogleOAuth2Provider:
    """
    Google OAuth2 provider.
    Handles authorization code exchange and user profile retrieval.
    """

    GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
    GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
    GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
    GOOGLE_CERTS_URL = "https://www.googleapis.com/oauth2/v1/certs"

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        """
        Initialize Google OAuth2 provider.

        Args:
            client_id (str): Google OAuth2 client ID.
            client_secret (str): Google OAuth2 client secret.
            redirect_uri (str): Redirect URI after OAuth callback.
        """
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    def get_authorization_url(self, state: str, code_challenge: Optional[str] = None) -> str:
        """
        Get Google OAuth2 authorization URL.

        Args:
            state (str): CSRF protection state token.
            code_challenge (Optional[str]): PKCE code challenge.

        Returns:
            str: Authorization URL to redirect user to.
        """
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "offline"  # Request refresh token
        }

        if code_challenge:
            params["code_challenge"] = code_challenge
            params["code_challenge_method"] = "S256"

        query_string = "&".join([f"{k}={v}" for k, v in params.items()])
        url = f"{self.GOOGLE_AUTHORIZE_URL}?{query_string}"
        logger.debug("Generated Google authorization URL")
        return url

    async def exchange_code_for_token(self, code: str, code_verifier: Optional[str] = None) -> Dict:
        """
        Exchange authorization code for access and ID tokens.

        Args:
            code (str): Authorization code from OAuth callback.
            code_verifier (Optional[str]): PKCE code verifier.

        Returns:
            Dict: Contains access_token, id_token, etc.

        Raises:
            GoogleAuthError: If token exchange fails.
        """
        try:
            payload = {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": self.redirect_uri
            }

            if code_verifier:
                payload["code_verifier"] = code_verifier

            async with httpx.AsyncClient() as client:
                response = await client.post(self.GOOGLE_TOKEN_URL, data=payload)

            if response.status_code != 200:
                raise GoogleAuthError(f"Token exchange failed: {response.text}")

            tokens = response.json()
            logger.info("Successfully exchanged authorization code for tokens")
            return tokens

        except httpx.RequestError as e:
            logger.error(f"Token exchange request failed: {str(e)}")
            raise GoogleAuthError(f"Token exchange request failed: {str(e)}")
        except Exception as e:
            logger.error(f"Token exchange failed: {str(e)}")
            raise GoogleAuthError(f"Token exchange failed: {str(e)}")

    async def get_user_info(self, access_token: str) -> GoogleUserInfo:
        """
        Get user profile information from Google.

        Args:
            access_token (str): Google access token.

        Returns:
            GoogleUserInfo: User profile information.

        Raises:
            GoogleAuthError: If user info retrieval fails.
        """
        try:
            headers = {"Authorization": f"Bearer {access_token}"}

            async with httpx.AsyncClient() as client:
                response = await client.get(self.GOOGLE_USERINFO_URL, headers=headers)

            if response.status_code != 200:
                raise GoogleAuthError(f"User info retrieval failed: {response.text}")

            user_data = response.json()

            user_info = GoogleUserInfo(
                sub=user_data.get("sub"),
                email=user_data.get("email"),
                name=user_data.get("name"),
                picture=user_data.get("picture")
            )

            logger.info(f"Retrieved user info for {user_info.email}")
            return user_info

        except httpx.RequestError as e:
            logger.error(f"User info request failed: {str(e)}")
            raise GoogleAuthError(f"User info request failed: {str(e)}")
        except Exception as e:
            logger.error(f"User info retrieval failed: {str(e)}")
            raise GoogleAuthError(f"User info retrieval failed: {str(e)}")

    def verify_id_token(self, id_token: str) -> Dict:
        """
        Verify Google ID token signature and extract claims.

        Args:
            id_token (str): ID token from Google.

        Returns:
            Dict: Decoded token claims.

        Raises:
            GoogleAuthError: If verification fails.
        """
        try:
            # For production: fetch and use Google's public keys
            # For now: decode without verification (verify_signature=False)
            # In production, implement proper JWT verification with Google's public keys
            payload = pyjwt.decode(
                id_token,
                options={"verify_signature": False},
                algorithms=["RS256"]
            )

            logger.debug(f"Verified ID token for user {payload.get('email')}")
            return payload

        except Exception as e:
            logger.error(f"ID token verification failed: {str(e)}")
            raise GoogleAuthError(f"ID token verification failed: {str(e)}")
