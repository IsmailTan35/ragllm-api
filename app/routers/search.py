"""Arama (LLM olmadan): hata ayıklama, arama sayfası ve değerlendirme için."""

from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..llm import ollama
from ..rag import pipeline, retrieval
from ..rag.retrieval import SearchMode

router = APIRouter(prefix="/api", tags=["arama"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    mode: SearchMode = "hybrid"
    candidates: int = Field(default=retrieval.CANDIDATES, ge=1, le=500)
    document_ids: list[UUID] | None = None


@router.post("/search")
async def search(body: SearchRequest):
    options = pipeline.RagOptions(
        mode=body.mode, top_k=body.top_k, candidates=body.candidates, document_ids=body.document_ids
    )
    try:
        ctx = await pipeline.search(body.query, options)
    except ollama.OllamaError as exc:
        raise HTTPException(503, str(exc)) from exc
    return ctx.hits
