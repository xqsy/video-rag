from __future__ import annotations

from functools import lru_cache

from video_rag.pipeline import VideoRAGPipeline
from video_rag.services import VideoLibraryService


@lru_cache(maxsize=1)
def get_library_service() -> VideoLibraryService:
    return VideoLibraryService()


@lru_cache(maxsize=1)
def get_pipeline() -> VideoRAGPipeline:
    return VideoRAGPipeline(library=get_library_service())
