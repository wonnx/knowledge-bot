"""Multi-provider LLM client supporting Anthropic Claude and OpenAI.

Provides a unified interface for generating responses using either
Anthropic's Claude or OpenAI's GPT models.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

from app.core.config import settings

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4o",
}


@dataclass
class ChatMessage:
    """A single message in a chat conversation.

    Attributes:
        role: The role of the message sender ("user", "assistant", or "system").
        content: The text content of the message.
    """

    role: str
    content: str


@dataclass
class LLMResponse:
    """Response from the LLM service.

    Attributes:
        content: The generated text content.
        model: The model identifier that generated the response.
        usage: Token usage information (prompt_tokens, completion_tokens).
    """

    content: str
    model: str
    usage: dict[str, int]


class LLMService:
    """Multi-provider LLM client.

    Supports Anthropic Claude and OpenAI GPT models with a unified interface.

    Attributes:
        provider: LLM provider ("anthropic" or "openai").
        model: Model identifier.
        max_tokens: Maximum tokens in the response.
        temperature: Sampling temperature for response generation.
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        api_key: str | None = None,
    ) -> None:
        """Initialize the LLM service.

        Args:
            provider: LLM provider ("anthropic" or "openai"). Defaults to settings.
            model: Model identifier. Auto-detected from provider if not set.
            max_tokens: Maximum tokens in the response.
            temperature: Sampling temperature.
            api_key: API key override. Defaults to settings based on provider.

        Raises:
            ValueError: If no API key is configured for the provider.
        """
        self.provider = provider or settings.llm_provider
        self.model = (
            model or settings.llm_model or DEFAULT_MODELS.get(self.provider, "")
        )
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.temperature = (
            temperature if temperature is not None else settings.llm_temperature
        )

        if api_key:
            self._api_key = api_key
        elif self.provider == "openai":
            self._api_key = settings.openai_api_key
        else:
            self._api_key = settings.anthropic_api_key

        if not self._api_key:
            raise ValueError(
                f"API key for {self.provider} is not configured. "
                f"Set the {'OPENAI_API_KEY' if self.provider == 'openai' else 'ANTHROPIC_API_KEY'} "
                f"environment variable."
            )

        self._client: Any = None
        self._init_client()

    def _init_client(self) -> None:
        """Initialize the real API client based on provider."""
        if self.provider == "anthropic":
            import anthropic

            self._client = anthropic.AsyncAnthropic(api_key=self._api_key)
        elif self.provider == "openai":
            import openai

            self._client = openai.AsyncOpenAI(api_key=self._api_key)

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: bool = False,
        system_prompt: str | None = None,
    ) -> LLMResponse | AsyncGenerator[str, None]:
        """Generate a chat response from the LLM.

        Args:
            messages: List of ChatMessage objects forming the conversation.
            stream: If True, return an async generator yielding string chunks.
            system_prompt: Optional system prompt to prepend.

        Returns:
            LLMResponse if stream=False, or async generator of string chunks.
        """
        if stream:
            return self.chat_stream(messages, system_prompt=system_prompt)

        if self.provider == "anthropic":
            return await self._anthropic_chat(
                messages, system_prompt=system_prompt
            )
        elif self.provider == "openai":
            return await self._openai_chat(
                messages, system_prompt=system_prompt
            )

        raise ValueError(f"Unsupported provider: {self.provider}")

    async def chat_stream(
        self,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Generate a streaming chat response from the LLM.

        Args:
            messages: List of ChatMessage objects forming the conversation.
            system_prompt: Optional system prompt to prepend.

        Yields:
            String chunks of the generated response.
        """
        if self.provider == "anthropic":
            async for chunk in self._anthropic_chat_stream(
                messages, system_prompt=system_prompt
            ):
                yield chunk
        elif self.provider == "openai":
            async for chunk in self._openai_chat_stream(
                messages, system_prompt=system_prompt
            ):
                yield chunk
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    async def generate(self, prompt: str, context: str = "") -> str:
        """Generate a response from the LLM (simple interface).

        Args:
            prompt: User's question or prompt.
            context: Retrieved document context for RAG.

        Returns:
            Generated text response.
        """
        messages = [ChatMessage(role="user", content=prompt)]
        system_prompt = None
        if context:
            system_prompt = (
                f"Use the following context to answer the user's question:"
                f"\n\n{context}"
            )
        response = await self.chat(messages, system_prompt=system_prompt)
        if isinstance(response, LLMResponse):
            return response.content
        return ""

    # =========================================================================
    # Anthropic (Claude) implementation
    # =========================================================================

    async def _anthropic_chat(
        self,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Call Anthropic Claude API."""
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt or "",
            messages=[
                {"role": m.role, "content": m.content} for m in messages
            ],
        )
        return LLMResponse(
            content=response.content[0].text,
            model=response.model,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
            },
        )

    async def _anthropic_chat_stream(
        self,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream from Anthropic Claude API."""
        async with self._client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt or "",
            messages=[
                {"role": m.role, "content": m.content} for m in messages
            ],
        ) as stream:
            async for text in stream.text_stream:
                yield text

    # =========================================================================
    # OpenAI (GPT) implementation
    # =========================================================================

    async def _openai_chat(
        self,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Call OpenAI Chat Completions API."""
        openai_messages = self._to_openai_messages(messages, system_prompt)
        response = await self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=openai_messages,
        )
        choice = response.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            usage={
                "prompt_tokens": (
                    response.usage.prompt_tokens if response.usage else 0
                ),
                "completion_tokens": (
                    response.usage.completion_tokens if response.usage else 0
                ),
            },
        )

    async def _openai_chat_stream(
        self,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream from OpenAI Chat Completions API."""
        openai_messages = self._to_openai_messages(messages, system_prompt)
        stream = await self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=openai_messages,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def _to_openai_messages(
        self,
        messages: list[ChatMessage],
        system_prompt: str | None = None,
    ) -> list[dict[str, str]]:
        """Convert ChatMessages to OpenAI format with optional system prompt."""
        openai_messages: list[dict[str, str]] = []
        if system_prompt:
            openai_messages.append(
                {"role": "system", "content": system_prompt}
            )
        openai_messages.extend(
            {"role": m.role, "content": m.content} for m in messages
        )
        return openai_messages
