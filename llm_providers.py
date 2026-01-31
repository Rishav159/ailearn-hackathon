"""LLM provider abstraction layer for extensibility."""
from abc import ABC, abstractmethod
from typing import List, Optional
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from config import settings


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def get_chat_model(self) -> BaseChatModel:
        """Get the chat model instance."""
        pass
    
    @abstractmethod
    def invoke(self, messages: List[BaseMessage]) -> str:
        """Invoke the LLM with messages and return response."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider implementation."""
    
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.openai_api_key
        self._chat_model: Optional[BaseChatModel] = None
    
    def get_chat_model(self) -> BaseChatModel:
        """Get OpenAI chat model instance."""
        if self._chat_model is None:
            if not self.api_key:
                raise ValueError("OpenAI API key is required")
            self._chat_model = ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                temperature=0.7
            )
        return self._chat_model
    
    def invoke(self, messages: List[BaseMessage]) -> str:
        """Invoke OpenAI model with messages."""
        chat_model = self.get_chat_model()
        response = chat_model.invoke(messages)
        return response.content


def get_llm_provider(provider_name: Optional[str] = None) -> LLMProvider:
    """
    Factory function to get the appropriate LLM provider.
    
    Args:
        provider_name: Name of the provider (defaults to config setting)
    
    Returns:
        LLMProvider instance
    """
    provider = provider_name or settings.llm_provider.lower()
    
    if provider == "openai":
        return OpenAIProvider()
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

