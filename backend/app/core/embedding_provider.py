"""
Embedding provider factory using LangChain.

Supports multiple embedding providers:
- OpenAI (default)
- Ollama (local open-source models)
- Google Gemini
- Cohere
- HuggingFace
- And more via LangChain
"""

from typing import Optional
from langchain.embeddings.base import Embeddings
from langchain.embeddings import OpenAIEmbeddings, OllamaEmbeddings
from app.config.config import backend_settings


def get_embedding_provider() -> Embeddings:
    """
    Factory function to create embedding provider based on config.
    
    Returns the appropriate LangChain Embeddings implementation
    based on EMBEDDING_PROVIDER setting.
    
    Returns:
        Embeddings: LangChain embeddings provider instance.
        
    Raises:
        ValueError: If provider is not supported or required credentials are missing.
    """
    provider = backend_settings.EMBEDDING_PROVIDER.lower().strip()
    
    if provider == "openai":
        return _create_openai_provider()
    
    elif provider == "ollama":
        return _create_ollama_provider()
    
    elif provider == "gemini":
        return _create_gemini_provider()
    
    elif provider == "cohere":
        return _create_cohere_provider()
    
    elif provider == "huggingface":
        return _create_huggingface_provider()
    
    else:
        raise ValueError(
            f"Unsupported embedding provider: {provider}. "
            f"Supported providers: openai, ollama, gemini, cohere, huggingface"
        )


def _create_openai_provider() -> OpenAIEmbeddings:
    """Create OpenAI embeddings provider."""
    if not backend_settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for OpenAI provider")
    
    return OpenAIEmbeddings(
        model=backend_settings.OPENAI_EMBEDDING_MODEL,
        api_key=backend_settings.OPENAI_API_KEY
    )


def _create_ollama_provider() -> OllamaEmbeddings:
    """Create Ollama embeddings provider (local open-source models)."""
    return OllamaEmbeddings(
        base_url=backend_settings.OLLAMA_BASE_URL,
        model=backend_settings.OLLAMA_MODEL
    )


def _create_gemini_provider() -> Embeddings:
    """Create Google Gemini embeddings provider."""
    try:
        from langchain.embeddings import GoogleGenerativeAIEmbeddings
    except ImportError:
        raise ImportError(
            "google-generativeai is not installed. "
            "Install it with: pip install google-generativeai"
        )
    
    if not backend_settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required for Gemini provider")
    
    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=backend_settings.GEMINI_API_KEY
    )


def _create_cohere_provider() -> Embeddings:
    """Create Cohere embeddings provider."""
    try:
        from langchain.embeddings import CohereEmbeddings
    except ImportError:
        raise ImportError(
            "cohere is not installed. "
            "Install it with: pip install cohere"
        )
    
    if not backend_settings.COHERE_API_KEY:
        raise ValueError("COHERE_API_KEY is required for Cohere provider")
    
    return CohereEmbeddings(api_key=backend_settings.COHERE_API_KEY)


def _create_huggingface_provider() -> Embeddings:
    """Create HuggingFace embeddings provider."""
    try:
        from langchain.embeddings import HuggingFaceEmbeddings
    except ImportError:
        raise ImportError(
            "sentence-transformers is not installed. "
            "Install it with: pip install sentence-transformers"
        )
    
    return HuggingFaceEmbeddings()
