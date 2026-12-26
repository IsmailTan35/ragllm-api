"""İzleme (trace) kayıtları: her sohbet isteğinin aşama süreleri ve bulunan parçalar."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from ..rag import tracing

router = APIRouter(prefix="/api/traces", tags=["izleme"])


@router.get("")
async def list_traces(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    conversation_id: UUID | None = None,
):
    """Yeniden eskiye bir sayfa. Liste öğelerinde parçalar yoktur (`hit_count` vardır); ayrıntı tekil uçtadır."""
    items, total = await tracing.list_traces(limit, offset, conversation_id)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{trace_id}")
async def get_trace(trace_id: UUID):
    trace = await tracing.get_trace(trace_id)
    if trace is None:
        raise HTTPException(404, "İz bulunamadı")
    return trace
