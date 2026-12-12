from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from loguru import logger
from openai import APIError

from video_rag.config import settings
from video_rag.generation.citations import extract_citations
from video_rag.generation.llm import (
    EmptyModelResponse,
    IncompleteModelResponse,
    OpenRouterRateLimitError,
)
from video_rag.generation.prompts import format_timestamp
from video_rag.generation.summary_prompts import (
    build_reduce_summary_messages,
    build_summary_messages,
    has_complete_summary,
    normalize_summary_structure,
    render_chunk_context,
)

if TYPE_CHECKING:
    from video_rag.generation.llm import OpenRouterLLM
    from video_rag.retrieval.dense import DenseRetriever
    from video_rag.schemas import Chunk, KeyFrame
    from video_rag.storage.sqlite import VideoLibraryRepository


SUMMARY_MERGE_BATCH_SIZE = 6


def generate_summary(
    video_id: str,
    retriever: DenseRetriever,
    llm: OpenRouterLLM,
    repository: VideoLibraryRepository | None,
) -> str:
    chunks = _collect_chunks(retriever, video_id)
    if not chunks:
        raise ValueError("В индексе нет фрагментов расшифровки для конспекта.")

    groups = _group_chunks(chunks, group_size=settings.summary_group_size)
    video = repository.get_video(video_id) if repository else None
    frames = repository.list_frames(video_id) if repository else []
    logger.info(
        "Summary for {}: {} indexed chunks in {} groups", video_id, len(chunks), len(groups)
    )
    partial_summaries = []
    for number, group in enumerate(groups, 1):
        stage = f"group {number}/{len(groups)}"
        partial_summaries.append(
            _summarize_chunk_group(
                llm, group, frames, video_id=video_id, stage=stage,
                title=video.title if video else "",
            )
        )
    batches = [
        partial_summaries[start : start + SUMMARY_MERGE_BATCH_SIZE]
        for start in range(0, len(partial_summaries), SUMMARY_MERGE_BATCH_SIZE)
    ]
    chapter_summaries = [
        _merge_summaries(
            llm,
            batch,
            video_id=video_id,
            stage=f"merge {number}/{len(batches)}",
            preserve_coverage=len(batches) > 1,
        )
        for number, batch in enumerate(batches, 1)
    ]
    if len(chapter_summaries) == 1:
        return chapter_summaries[0]
    return normalize_summary_structure("\n\n".join(chapter_summaries))


def _collect_chunks(retriever: DenseRetriever, video_id: str) -> list[Chunk]:
    store = getattr(retriever, "store", None)
    if store is None or not hasattr(store, "list_chunks"):
        raise RuntimeError(
            "Retriever store does not support listing chunks for summary generation."
        )
    return list(store.list_chunks(video_id))


def _summarize_chunk_group(
    llm: OpenRouterLLM,
    chunks: Sequence[Chunk],
    frames: Sequence[KeyFrame],
    *,
    video_id: str,
    stage: str,
    title: str,
) -> str:
    context = render_chunk_context(chunks)
    if title:
        context = f"Название видео: {title}\n\n{context}"
    chunk_ids = {chunk.chunk_id for chunk in chunks}
    visual_moments = "\n".join(
        f"[{format_timestamp(frame.seconds)}] {frame.description or frame.excerpt}"
        for frame in frames
        if frame.chunk_id in chunk_ids
    )
    if visual_moments:
        context += f"\n\nЭпизоды с иллюстрациями для таймлайна:\n{visual_moments}"
    messages = build_summary_messages(context=context)
    retry_message = {
        "role": "user",
        "content": messages[-1]["content"]
        + "\nПредыдущий конспект неполный. Сократи до четырёх коротких тезисов. "
        "Заверши все разделы, включи таймлайн с исходными таймкодами.",
    }
    for attempt, prompt in enumerate((messages, [messages[0], retry_message]), 1):
        try:
            raw = llm.generate(
                messages=prompt,
                temperature=0.2,
                max_tokens=settings.summary_chunk_max_tokens,
                reasoning_effort="none",
                require_complete=True,
            )
        except (EmptyModelResponse, IncompleteModelResponse) as exc:
            logger.warning("Summary for {}: {} failed ({})", video_id, stage, type(exc).__name__)
            continue
        summary = normalize_summary_structure(raw)
        if _log_summary_stage(video_id, f"{stage}, attempt {attempt}", raw, summary):
            return summary
    raise RuntimeError("Не удалось получить полный конспект с тезисами и таймлайном.")


def _merge_summaries(
    llm: OpenRouterLLM,
    partials: Sequence[str],
    *,
    video_id: str,
    stage: str,
    preserve_coverage: bool,
) -> str:
    if len(partials) == 1:
        return partials[0]
    messages = build_reduce_summary_messages(partials)
    if preserve_coverage:
        messages[-1]["content"] += (
            "\nЭто последовательный раздел длинного видео. Объедини тезисы по порядку. "
            "Оставь хотя бы один исходный таймкод из каждого промежуточного конспекта, "
            "в котором есть таймкоды."
        )
    try:
        reduced = llm.generate(
            messages=messages,
            temperature=0.2,
            max_tokens=settings.summary_reduce_max_tokens,
            reasoning_effort="low",
            require_complete=True,
        )
    except (APIError, OpenRouterRateLimitError, EmptyModelResponse, IncompleteModelResponse) as exc:
        logger.warning("Summary for {}: {} failed ({})", video_id, stage, type(exc).__name__)
    else:
        summary = normalize_summary_structure(reduced)
        if _log_summary_stage(video_id, stage, reduced, summary):
            if not preserve_coverage:
                return summary
            merged_times = set(extract_citations(summary))
            partial_times = [extract_citations(partial) for partial in partials]
            if all(not times or merged_times.intersection(times) for times in partial_times):
                return summary
            logger.warning("Summary for {}: {} omitted timeline coverage", video_id, stage)
    logger.warning("Summary for {}: using intermediate summaries for {}", video_id, stage)
    return normalize_summary_structure("\n\n".join(partials))


def _log_summary_stage(video_id: str, stage: str, raw: str, summary: str) -> bool:
    has_content = has_complete_summary(summary)
    logger.info(
        "Summary for {}: {} returned {} characters, complete: {}",
        video_id, stage, len(raw), has_content,
    )
    return has_content


def _group_chunks(chunks: Sequence[Chunk], group_size: int) -> list[list[Chunk]]:
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    return [list(chunks[index : index + group_size]) for index in range(0, len(chunks), group_size)]
