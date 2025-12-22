"""
LLM Provider Factory
Abstracts multiple LLM providers (OpenAI, Ollama, Gemini, Cohere, HuggingFace)
using LangChain's language model interfaces.
"""

import logging
from langchain.base_language import BaseLanguageModel
from langchain.chat_models import ChatOpenAI, ChatOllama
from app.config.config import backend_settings

logger = logging.getLogger(__name__)


def get_llm_provider() -> BaseLanguageModel:
    """
    Factory function to get the configured LLM provider.
    
    Returns:
        BaseLanguageModel: An instance of the configured LLM provider.
        
    Raises:
        ValueError: If the configured LLM_PROVIDER is not supported or 
                   required API keys are missing.
    """
    provider = backend_settings.LLM_PROVIDER.lower()
    
    logger.info(f"Initializing LLM provider: {provider}")
    
    if provider == "openai":
        return _create_openai_llm()
    elif provider == "ollama":
        return _create_ollama_llm()
    elif provider == "gemini":
        return _create_gemini_llm()
    elif provider == "cohere":
        return _create_cohere_llm()
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {provider}. "
            f"Supported providers: openai, ollama, gemini, cohere"
        )


def _create_openai_llm() -> ChatOpenAI:
    """
    Create OpenAI chat model.
    
    Requires:
        - OPENAI_API_KEY environment variable
        
    Returns:
        ChatOpenAI: Configured OpenAI chat model instance.
    """
    if not backend_settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for OpenAI LLM provider")
    
    logger.debug("Creating OpenAI LLM provider")
    return ChatOpenAI(
        api_key=backend_settings.OPENAI_API_KEY,
        model="gpt-3.5-turbo",
        temperature=0.7,
        streaming=True  # Enable streaming for real-time responses
    )


def _create_ollama_llm() -> ChatOllama:
    """
    Create Ollama chat model.
    
    Requires:
        - OLLAMA_LLM_URL environment variable
        - OLLAMA_LLM_MODEL environment variable
        
    Returns:
        ChatOllama: Configured Ollama chat model instance.
    """
    if not backend_settings.OLLAMA_LLM_URL:
        raise ValueError("OLLAMA_LLM_URL is required for Ollama LLM provider")
    if not backend_settings.OLLAMA_LLM_MODEL:
        raise ValueError("OLLAMA_LLM_MODEL is required for Ollama LLM provider")
    
    logger.debug(
        f"Creating Ollama LLM provider: {backend_settings.OLLAMA_LLM_MODEL} "
        f"at {backend_settings.OLLAMA_LLM_URL}"
    )
    return ChatOllama(
        base_url=backend_settings.OLLAMA_LLM_URL,
        model=backend_settings.OLLAMA_LLM_MODEL,
        temperature=0.7
    )


def _create_gemini_llm():
    """
    Create Google Gemini chat model.
    
    Requires:
        - GEMINI_LLM_API_KEY environment variable
        
    Returns:
        ChatGoogleGenerativeAI: Configured Gemini chat model instance.
    """
    try:
        from langchain.chat_models import ChatGoogleGenerativeAI
    except ImportError:
        raise ImportError(
            "langchain-google-genai is required for Gemini LLM provider. "
            "Install with: pip install langchain-google-genai"
        )
    
    if not backend_settings.GEMINI_LLM_API_KEY:
        raise ValueError("GEMINI_LLM_API_KEY is required for Gemini LLM provider")
    
    logger.debug("Creating Google Gemini LLM provider")
    return ChatGoogleGenerativeAI(
        api_key=backend_settings.GEMINI_LLM_API_KEY,
        model="gemini-pro",
        temperature=0.7
    )


def _create_cohere_llm():
    """
    Create Cohere chat model.
    
    Requires:
        - COHERE_LLM_API_KEY environment variable
        
    Returns:
        ChatCohere: Configured Cohere chat model instance.
    """
    try:
        from langchain.chat_models import ChatCohere
    except ImportError:
        raise ImportError(
            "langchain-cohere is required for Cohere LLM provider. "
            "Install with: pip install langchain-cohere"
        )
    
    if not backend_settings.COHERE_LLM_API_KEY:
        raise ValueError("COHERE_LLM_API_KEY is required for Cohere LLM provider")
    
    logger.debug("Creating Cohere LLM provider")
    return ChatCohere(
        cohere_api_key=backend_settings.COHERE_LLM_API_KEY,
        temperature=0.7
    )
