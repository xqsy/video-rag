from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from video_rag.config import settings
from video_rag.generation.citations import attach_fallback_citations, extract_citations, parse_timecode, verify_citations
from video_rag.generation.llm import OpenRouterLLM
from video_rag.generation.prompts import (
    build_retrieval_query,
    build_answer_messages,
    build_reduce_summary_messages,
    build_summary_messages,
    limit_history,
    normalize_answer_text,
    normalize_summary_structure,
    render_chunk_context,
    render_retrieval_context,
    format_timestamp,
)
from video_rag.generation.vision import VISUAL_ROUTING, describe_frame_results, parse_visual_request, visual_answer_messages
from video_rag.ingest.frames import sample_chat_frames
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import Answer, Chunk, FrameReference, FrameResult, RetrievalResult, VideoMeta, VideoSource
from video_rag.services import VideoLibraryService


class VideoRAGPipeline:
    def __init__(
        self, retriever: DenseRetriever | None = None, llm: OpenRouterLLM | None = None,
        library: VideoLibraryService | None = None,
    ) -> None:
        self._attach_fallback_citations = attach_fallback_citations
        self._build_answer_messages = build_answer_messages
        self._build_reduce_summary_messages = build_reduce_summary_messages
        self._build_summary_messages = build_summary_messages
        self._render_chunk_context = render_chunk_context
        self._render_retrieval_context = render_retrieval_context
        self.retriever = retriever or (library.retriever if library else DenseRetriever())
        self.llm = llm or OpenRouterLLM()
        self.library = library

    def answer(
        self,
        question: str,
        video_id: str,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Answer:
        limited_history = limit_history(history, settings.history_max_turns)
        retrieval_query = build_retrieval_query(
            question=question,
            history=limited_history,
            max_turns=settings.retrieval_history_turns,
        )
        results = self.retriever.retrieve(question=retrieval_query, video_id=video_id)
        frame_hits = (
            self.retriever.retrieve_frames(question, video_id, top_k=3) if self.library else []
        )
        frame_hits = [item for item in frame_hits if item.score >= settings.citation_score_threshold]
        if not results and not frame_hits:
            return Answer(
                video_id=video_id,
                question=question,
                answer_text="По этому видео не найдено релевантных фрагментов для ответа.",
                citations=[],
            )

        context = self._render_retrieval_context(results)
        if frame_hits:
            context += f"\n\nТекстовые описания кадров:\n{describe_frame_results(frame_hits)}"
        messages = self._build_answer_messages(
            question=question, context=context, history=limited_history, response_language="русском",
        )
        routing_messages = messages
        if self.library:
            routing_messages = [
                {"role": "system", "content": messages[0]["content"] + VISUAL_ROUTING}, messages[-1],
            ]
        raw_answer = self.llm.generate(
            messages=routing_messages,
            temperature=0.2,
            max_tokens=settings.answer_max_tokens,
        )
        visual_request = parse_visual_request(raw_answer) if self.library else None
        if visual_request:
            return self._answer_with_images(
                video_id, question, messages, results, frame_hits, visual_request, limited_history,
            )
        normalized_answer = normalize_answer_text(raw_answer, question, response_language="русском")
        answer_text, citations = self._attach_fallback_citations(normalized_answer, results)
        frame_times = {format_timestamp(item.frame.seconds) for item in frame_hits}
        citations = list(dict.fromkeys([*citations, *[
            time for time in extract_citations(normalized_answer) if time in frame_times
        ]]))
        return Answer(
            video_id=video_id,
            question=question,
            answer_text=answer_text,
            citations=citations,
        )

    def search_library(self, question: str, videos: Sequence[VideoMeta]) -> list[VideoSource]:
        ready = {video.video_id: video for video in videos if video.status == "indexed"}
        speech, frames = self.retriever.retrieve_scope(question, list(ready))
        ranked = [
            (item.score, self._speech_source(item, ready[item.chunk.video_id])) for item in speech
        ] + [
            (item.score, self._frame_source(item, ready[item.frame.video_id])) for item in frames
        ]
        return [
            source for score, source in sorted(ranked, key=lambda item: item[0], reverse=True)[:10]
            if score >= settings.citation_score_threshold
        ]

    @staticmethod
    def _speech_source(item: RetrievalResult, video: VideoMeta) -> VideoSource:
        return VideoSource(video_id=video.video_id, title=video.title, seconds=item.chunk.start, text=item.chunk.text)

    @staticmethod
    def _frame_source(item: FrameResult, video: VideoMeta) -> VideoSource:
        return VideoSource(
            video_id=video.video_id, title=video.title, seconds=item.frame.seconds,
            text=item.frame.description, frame_id=item.frame.frame_id,
        )

    def _answer_with_images(
        self, video_id: str, question: str, messages, results: Sequence[RetrievalResult],
        frame_hits: Sequence[FrameResult], request: tuple[bool, float | None, str],
        history: Sequence[tuple[str, str]],
    ) -> Answer:
        sequence, requested_time, partial = request
        model = settings.openrouter_vision_model
        video = self.library.get_video(video_id)
        if not model or video is None or video.status != "indexed":
            return self._visual_unavailable(video_id, question, partial, results)

        anchors = extract_citations(history[-1][1]) if history else []
        previous_time = parse_timecode(anchors[0]) if anchors else None
        use_previous = sequence and previous_time is not None and (
            requested_time is None or abs(requested_time - previous_time) <= 2
            or any(phrase in question.casefold() for phrase in ("после этого", "затем", "дальше", "потом", "after that"))
        )
        matched_frames = self.library.repository.list_frames(video_id)
        chosen = None
        if not sequence:
            if requested_time is not None:
                nearby = [item for item in matched_frames if abs(item.seconds - requested_time) <= 2]
                chosen = min(nearby, key=lambda item: abs(item.seconds - requested_time), default=None)
            elif frame_hits:
                chosen = frame_hits[0].frame
            elif results:
                chosen = next((item for item in matched_frames if item.chunk_id == results[0].chunk.chunk_id), None)

        images = []
        if chosen and Path(chosen.path).is_file():
            images.append((FrameReference(**chosen.model_dump()), Path(chosen.path)))
        else:
            grounded_time = requested_time if requested_time is not None and any(
                item.chunk.start - 1 <= requested_time <= item.chunk.end + 1 for item in results
            ) else None
            anchor = next(
                (value for value in (
                    previous_time if use_previous else None,
                    grounded_time,
                    frame_hits[0].frame.seconds if frame_hits else None,
                    results[0].chunk.start if results else None,
                ) if value is not None),
                None,
            )
            if anchor is not None:
                images = sample_chat_frames(video, anchor, sequence, prefer_after=use_previous)
        if not images:
            return self._visual_unavailable(video_id, question, partial, results)

        transcript = self.library.load_transcript(video_id)
        first, last = images[0][0].seconds, images[-1][0].seconds
        excerpts = "\n".join(
            f"[{format_timestamp(item.start)}] {item.text}"
            for item in (transcript.segments if transcript else [])
            if item.start <= last + 2 and item.end >= first - 2
        )
        try:
            content = self.llm.generate(
                messages=visual_answer_messages(messages, images, excerpts),
                model=model, max_tokens=settings.answer_max_tokens,
            )
        except Exception:
            logger.exception("Could not analyze video frames for {}", video_id)
            return self._visual_unavailable(video_id, question, partial, results)
        text = normalize_answer_text(content, question, response_language="русском")
        frames = [frame for frame, _ in images]
        frame_times = {format_timestamp(frame.seconds) for frame in frames}
        verified_speech = set(verify_citations(text, results))
        citations = [item for item in extract_citations(text) if item in frame_times or item in verified_speech]
        if not citations:
            citations = list(dict.fromkeys(format_timestamp(frame.seconds) for frame in frames))
            text = f"{text}\n\nКадры {' '.join(f'[{item}]' for item in citations)}"
        return Answer(video_id=video_id, question=question, answer_text=text, citations=citations, frames=frames)

    def _visual_unavailable(
        self, video_id: str, question: str, partial: str, results: Sequence[RetrievalResult],
    ) -> Answer:
        message = "В доступных материалах недостаточно сведений, чтобы подтвердить визуальную деталь."
        text = f"{partial}\n\n{message}" if partial else message
        return Answer(
            video_id=video_id, question=question, answer_text=text,
            citations=verify_citations(partial, results),
        )

    def summarize(self, video_id: str) -> str:
        chunks = self._collect_chunks_for_summary(video_id=video_id)
        if not chunks:
            return normalize_summary_structure("")

        groups = self._group_chunks(chunks, group_size=settings.summary_group_size)
        partial_summaries = [self._summarize_chunk_group(group) for group in groups]
        if len(partial_summaries) == 1:
            return normalize_summary_structure(partial_summaries[0])
        reduce_messages = self._build_reduce_summary_messages(partial_summaries)
        reduced = self.llm.generate(
            messages=reduce_messages,
            temperature=0.2,
            max_tokens=settings.summary_reduce_max_tokens,
        )
        return normalize_summary_structure(reduced)

    def _collect_chunks_for_summary(self, video_id: str) -> list[Chunk]:
        store = getattr(self.retriever, "store", None)
        if store is None or not hasattr(store, "list_chunks"):
            raise RuntimeError("Retriever store does not support listing chunks for summary generation.")
        return list(store.list_chunks(video_id))

    def _summarize_chunk_group(self, chunks: Sequence[Chunk]) -> str:
        context = self._render_chunk_context(chunks)
        messages = self._build_summary_messages(context=context)
        return normalize_summary_structure(
            self.llm.generate(
                messages=messages,
                temperature=0.2,
                max_tokens=settings.summary_chunk_max_tokens,
            )
        )

    def _group_chunks(self, chunks: Sequence[Chunk], group_size: int) -> list[list[Chunk]]:
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        return [list(chunks[index : index + group_size]) for index in range(0, len(chunks), group_size)]
