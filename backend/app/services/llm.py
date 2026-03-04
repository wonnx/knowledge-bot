"""Claude API (Anthropic) LLM client.

Provides an interface for generating responses using
Anthropic's Claude language model.
"""


class LLMService:
    """Client for interacting with Anthropic's Claude API.

    Handles prompt construction and response generation,
    including streaming support.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 4096,
    ) -> None:
        """Initialize the LLM service.

        Args:
            model: Claude model identifier.
            max_tokens: Maximum tokens in the response.
        """
        self.model = model
        self.max_tokens = max_tokens
        # TODO: Initialize anthropic.AsyncAnthropic client

    async def generate(self, prompt: str, context: str = "") -> str:
        """Generate a response from the LLM.

        Args:
            prompt: User's question or prompt.
            context: Retrieved document context for RAG.

        Returns:
            Generated text response.
        """
        # TODO: Implement Claude API call
        return ""
