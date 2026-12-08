from fastapi import APIRouter

from app.core.utils import utc_now_iso

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": utc_now_iso(),
    }
