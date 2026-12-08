from fastapi import APIRouter, Depends
from langchain_chroma import Chroma

from app.api.deps import get_chroma_store
from app.rag import chroma_store

router = APIRouter(tags=["episodes"])


@router.get("/episodes")
def list_episodes(store: Chroma = Depends(get_chroma_store)):
    """List the indexed episodes with their chunk counts."""
    return chroma_store.list_episodes(store)
