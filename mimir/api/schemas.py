"""
Pydantic schemas for Mimir REST and streaming API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single turn in the chat trajectory."""

    role: str = Field(..., description="Role: 'system', 'user', or 'assistant'")
    content: str = Field(..., description="Message text content")


class MediaAttachment(BaseModel):
    """Uploaded media attachment (image, video, document)."""

    name: str = Field(..., description="Filename with extension")
    media_type: str = Field("document", description="'image', 'video', 'audio', or 'document'")
    data_base64: Optional[str] = Field(None, description="Base64 encoded file contents or Data URL")
    size: Optional[int] = Field(None, description="Size in bytes")


class ChatRequest(BaseModel):
    """Request payload for /api/chat."""

    messages: List[ChatMessage] = Field(..., description="Conversation history")
    attachments: Optional[List[MediaAttachment]] = Field(default_factory=list, description="Media attachments (videos, images)")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    top_k: int = Field(50, ge=0)
    max_tokens: int = Field(512, ge=1, le=4096)
    stream: bool = Field(True, description="Whether to stream response via SSE")
    use_tools: bool = Field(True, description="Enable autonomous tool use")
    use_rag: bool = Field(True, description="Enable knowledge base retrieval")
    user_name: Optional[str] = Field(None, description="User's preferred name (e.g. Shafayat)")
    system_prompt: Optional[str] = Field(None, description="Custom system instructions for Mimir")
    mode: str = Field("standard", description="Chat mode: 'standard' or 'deep_reasoning'")


class ChatResponse(BaseModel):
    """Response payload for non-streaming /api/chat."""

    message: ChatMessage
    finish_reason: str
    tokens_generated: int


class SandboxExecuteRequest(BaseModel):
    """Request payload for code execution sandbox."""

    code: str = Field(..., description="Python source code to execute")
    language: str = Field("python", description="Programming language (default: python)")
    timeout: int = Field(10, description="Max execution time in seconds")


class SandboxExecuteResponse(BaseModel):
    """Response payload for code execution sandbox."""

    stdout: str
    stderr: str
    exit_code: int
    duration_ms: float
    error: Optional[str] = None


class SearchRequest(BaseModel):
    """Request payload for /api/search."""

    query: str
    limit: int = 5


class SearchResponse(BaseModel):
    """Response payload for /api/search."""

    query: str
    result: str


class IngestRequest(BaseModel):
    """Request payload for /api/rag/ingest."""

    text: str = Field(..., description="Raw text to chunk and index")
    source_id: str = Field("custom_doc", description="Identifier for this document")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    """Response payload for /api/rag/ingest."""

    chunks_indexed: int
    source_id: str
    status: str = "success"


class PluginInfo(BaseModel):
    """Metadata describing an installed plugin."""

    name: str
    description: str
    version: str
    tools: List[str]


class ModelStatusResponse(BaseModel):
    """Information about loaded Mimir model."""

    model_name: str = "Mimir"
    version: str = "0.1.0"
    params_million: float
    d_model: int
    n_layers: int
    n_heads: int
    vocab_size: int
    device: str

