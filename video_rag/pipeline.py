from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from video_rag.config import settings
from video_rag.generation.chat_effort import chat_reasoning_effort
from video_rag.generation.citations import extract_citations, verify_citations
from video_rag.generation.llm import OpenRouterLLM
from video_rag.generation.prompts import (
    build_answer_messages,
    build_retrieval_query,
    format_timestamp,
    limit_history,
    normalize_answer_text,
    render_retrieval_context,
)
from video_rag.generation.scoped_answers import ScopedAnswers
from video_rag.generation.summary import generate_summary
from video_rag.generation.vision import (
    VIDEO_END,
    VISUAL_ROUTING,
    describe_frame_results,
    direct_visual_request,
    parse_visual_request,
)
from video_rag.generation.visual_answers import VisualAnswers
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import Answer, FrameReference, VideoMeta, VideoSource

if TYPE_CHECKING:
    from video_rag.services import VideoLibraryService


class VideoRAGPipeline:
    def __init__(
        self,
        retriever: DenseRetriever | None = None,
        llm: OpenRouterLLM | None = None,
        library: VideoLibraryService | None = None,
    ) -> None:
        self.retriever = retriever or (library.retriever if library else DenseRetriever())
        self.llm = llm or OpenRouterLLM()
        self.library = library
        self.visual_answers = VisualAnswers(library, self.llm)
        self._scoped_answers = ScopedAnswers(self.retriever, self.llm, self.visual_answers)

    def answer(
        self,
        question: str,
        video_id: str,
        history: Sequence[tuple[str, str]] | None = None,
        *,
        previous_frames: Sequence[FrameReference] = (),
    ) -> Answer:
        limited_history = limit_history(history, settings.history_max_turns)
        direct_request = (
            direct_visual_request(question, limited_history[-1][0] if limited_history else "")
            if self.library
            else None
        )
        retrieval_query = build_retrieval_query(
            question=question,
            history=limited_history,
            max_turns=settings.retrieval_history_turns,
        )
        if self.library:
            results, frame_hits = self.retriever.retrieve_scope(
                retrieval_query, [video_id], top_k=5
            )
        else:
            results = self.retriever.retrieve(question=retrieval_query, video_id=video_id)
            frame_hits = []
        frame_hits = [
            item for item in frame_hits if item.score >= settings.citation_score_threshold
        ]
        if not results and not frame_hits and direct_request is None:
            return Answer(
                video_id=video_id,
                question=question,
                answer_text="По этому видео не найдено релевантных фрагментов для ответа.",
                citations=[],
            )

        context = render_retrieval_context(results)
        if frame_hits:
            context += f"\n\nТекстовые описания кадров:\n{describe_frame_results(frame_hits)}"
        messages = build_answer_messages(
            question=question,
            context=context,
            history=limited_history,
            response_language="русском",
        )
        if direct_request is not None:
            requested_time, from_end = direct_request
            return self.visual_answers.answer_video(
                video_id,
                question,
                messages,
                results,
                frame_hits,
                (True, requested_time, ""),
                limited_history,
                from_end=from_end,
                user_time=requested_time is not None,
                scan_chunk=requested_time is None,
                previous_frames=previous_frames,
            )
        routing_messages = messages
        if self.library:
            routing_messages = [
                {"role": "system", "content": messages[0]["content"] + VISUAL_ROUTING},
                messages[-1],
            ]
        raw_answer = self.llm.generate(
            messages=routing_messages,
            temperature=0.2,
            max_tokens=settings.answer_max_tokens,
            reasoning_effort=chat_reasoning_effort(question),
        )
        visual_request = parse_visual_request(raw_answer) if self.library else None
        if visual_request:
            return self.visual_answers.answer_video(
                video_id,
                question,
                messages,
                results,
                frame_hits,
                visual_request,
                limited_history,
                from_end=bool(VIDEO_END.search(question)),
            )
        normalized_answer = normalize_answer_text(raw_answer, question, response_language="русском")
        citations = verify_citations(normalized_answer, results)
        frame_times = {format_timestamp(item.frame.seconds) for item in frame_hits}
        citations = list(
            dict.fromkeys(
                [
                    *citations,
                    *[time for time in extract_citations(normalized_answer) if time in frame_times],
                ]
            )
        )
        return Answer(
            video_id=video_id,
            question=question,
            answer_text=normalized_answer,
            citations=citations,
        )

    def search_library(
        self,
        question: str,
        videos: Sequence[VideoMeta],
        *,
        limit: int = 10,
    ) -> list[VideoSource]:
        return self._scoped_answers.search_library(question, videos, limit=limit)

    def answer_scope(
        self,
        question: str,
        videos: Sequence[VideoMeta],
        history: Sequence[tuple[str, str]] | None = None,
        *,
        library_search: bool = False,
        search_query: str | None = None,
        previous_moments: dict[str, float] | None = None,
        previous_frames: Sequence[FrameReference] = (),
    ) -> Answer:
        return self._scoped_answers.answer_scope(
            question,
            videos,
            history,
            library_search=library_search,
            search_query=search_query,
            previous_moments=previous_moments,
            previous_frames=previous_frames,
        )

    def summarize(self, video_id: str) -> str:
        repository = self.library.repository if self.library else None
        return generate_summary(video_id, self.retriever, self.llm, repository)
