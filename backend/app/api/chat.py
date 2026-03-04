"""Chat API endpoints for question/answer interactions.

Handles real-time Q&A with streaming SSE responses
and conversation history management.
"""

from fastapi import APIRouter

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("")
async def create_chat() -> dict:
    """Send a question and receive an AI-generated answer.

    Returns:
        Placeholder response indicating the endpoint is not yet implemented.
    """
    return {"message": "Chat endpoint - not yet implemented"}


@router.get("/history")
async def get_chat_history() -> dict:
    """Retrieve list of past conversations.

    Returns:
        Placeholder response indicating the endpoint is not yet implemented.
    """
    return {"message": "Chat history endpoint - not yet implemented"}


@router.get("/history/{conversation_id}")
async def get_conversation(conversation_id: str) -> dict:
    """Retrieve a specific conversation by ID.

    Args:
        conversation_id: Unique identifier of the conversation.

    Returns:
        Placeholder response indicating the endpoint is not yet implemented.
    """
    return {"message": f"Conversation {conversation_id} endpoint - not yet implemented"}
