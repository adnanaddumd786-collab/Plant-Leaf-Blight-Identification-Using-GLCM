"""FastAPI routes for reading and clearing SQLite prediction history."""

from typing import Optional

from fastapi import APIRouter, Query

from app.config import settings
from app.database.history_db import clear_history, get_history
from app.schemas.models import HistoryItem, HistoryResponse


router = APIRouter(tags=["History"])


@router.get("/history", response_model=HistoryResponse)
def read_history(
    predicted_class: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
) -> HistoryResponse:
    """Return persisted screening prediction logs."""
    rows = get_history(predicted_class=predicted_class, search=search)
    items = [HistoryItem(**row) for row in rows]
    return HistoryResponse(enabled=settings.enable_history, total=len(items), items=items)


@router.delete("/history")
def delete_history() -> dict:
    """Clear all stored prediction history records."""
    deleted_count = clear_history()
    return {"deleted": deleted_count, "message": "Prediction history cleared."}
