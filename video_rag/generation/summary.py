from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from video_rag.config import settings
from video_rag.generation.prompts import format_timestamp
from video_rag.generation.summary_prompts import (
    build_reduce_summary_messages,
    build_summary_messages,
    normalize_summary_structure,
    render_chunk_context,
)

if TYPE_CHECKING:
    from video_rag.generation.llm import OpenRouterLLM
    from video_rag.retrieval.dense import DenseRetriever
    from video_rag.schemas import Chunk, KeyFrame
    from video_rag.storage.sqlite import VideoLibraryRepository


def generate_summary(
    video_id: str,
    retriever: DenseRetriever,
    llm: OpenRouterLLM,
    repository: VideoLibraryRepository | None,
) -> str:
    chunks = _collect_chunks(retriever, video_id)
    if not chunks:
        return normalize_summary_structure("")

    groups = _group_chunks(chunks, group_size=settings.summary_group_size)
    frames = repository.list_frames(video_id) if repository else []
    partial_summaries = [_summarize_chunk_group(llm, group, frames) for group in groups]
    if len(partial_summaries) == 1:
        return normalize_summary_structure(partial_summaries[0])
    reduce_messages = build_reduce_summary_messages(partial_summaries)
    reduced = llm.generate(
        messages=reduce_messages,
        temperature=0.2,
        max_tokens=settings.summary_reduce_max_tokens,
        reasoning_effort="high",
    )
    return normalize_summary_structure(reduced)


def _collect_chunks(retriever: DenseRetriever, video_id: str) -> list[Chunk]:
    store = getattr(retriever, "store", None)
    if store is None or not hasattr(store, "list_chunks"):
        raise RuntimeError(
            "Retriever store does not support listing chunks for summary generation."
        )
    return list(store.list_chunks(video_id))


def _summarize_chunk_group(
    llm: OpenRouterLLM, chunks: Sequence[Chunk], frames: Sequence[KeyFrame]
) -> str:
    context = render_chunk_context(chunks)
    chunk_ids = {chunk.chunk_id for chunk in chunks}
    visual_moments = "\n".join(
        f"[{format_timestamp(frame.seconds)}] {frame.description or frame.excerpt}"
        for frame in frames
        if frame.chunk_id in chunk_ids
    )
    if visual_moments:
        context += f"\n\nЭпизоды с иллюстрациями для таймлайна:\n{visual_moments}"
    messages = build_summary_messages(context=context)
    return normalize_summary_structure(
        llm.generate(
            messages=messages,
            temperature=0.2,
            max_tokens=settings.summary_chunk_max_tokens,
            reasoning_effort="low",
        )
    )


def _group_chunks(chunks: Sequence[Chunk], group_size: int) -> list[list[Chunk]]:
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    return [list(chunks[index : index + group_size]) for index in range(0, len(chunks), group_size)]
