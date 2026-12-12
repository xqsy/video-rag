from __future__ import annotations

import re
from collections.abc import Sequence

from video_rag.config import settings
from video_rag.generation.chat_effort import chat_reasoning_effort
from video_rag.generation.citations import SOURCE_MARKER
from video_rag.generation.llm import OpenRouterLLM
from video_rag.generation.prompts import (
    build_answer_messages,
    build_retrieval_query,
    format_timestamp,
    limit_history,
    normalize_answer_text,
)
from video_rag.generation.vision import (
    AFTER_PHRASES,
    SCOPED_VISUAL_REQUEST,
    SCOPED_VISUAL_ROUTING,
    VIDEO_END,
    direct_visual_request,
)
from video_rag.generation.visual_answers import VisualAnswers
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import (
    Answer,
    FrameReference,
    FrameResult,
    RetrievalResult,
    VideoMeta,
    VideoSource,
)


class ScopedAnswers:
    def __init__(
        self, retriever: DenseRetriever, llm: OpenRouterLLM, visual_answers: VisualAnswers
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.visual_answers = visual_answers

    def search_library(
        self,
        question: str,
        videos: Sequence[VideoMeta],
        *,
        limit: int = 10,
    ) -> list[VideoSource]:
        ready = {video.video_id: video for video in videos if video.status == "indexed"}
        speech, frames = self.retriever.retrieve_scope(question, list(ready), top_k=limit)
        ranked = [
            (item.score, self._speech_source(item, ready[item.chunk.video_id])) for item in speech
        ] + [(item.score, self._frame_source(item, ready[item.frame.video_id])) for item in frames]
        return [
            source
            for score, source in sorted(ranked, key=lambda item: item[0], reverse=True)[:limit]
            if score >= settings.citation_score_threshold
        ]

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
        history = limit_history(
            history,
            settings.library_chat_history_turns if library_search else settings.history_max_turns,
        )
        direct_request = direct_visual_request(question, history[-1][0] if history else "")
        requested_time, from_end = direct_request or (None, bool(VIDEO_END.search(question)))
        query = search_query or build_retrieval_query(
            question, history, settings.retrieval_history_turns
        )
        ready = {video.video_id: video for video in videos if video.status == "indexed"}
        history_images = self.visual_answers.history_images(previous_frames, ready)
        effort = chat_reasoning_effort(question)
        per_video = not library_search or len(ready) <= 5
        top_k = 3 if per_video else (24 if effort == "high" else 12)
        speech, frames = [], []
        if not history_images:
            speech, frames = self.retriever.retrieve_scope(
                query, list(ready), per_video=per_video, top_k=top_k
            )
        if not per_video and not history_images:
            matched = {item.chunk.video_id for item in speech} | {
                item.frame.video_id for item in frames
            }
            videos = [video for video in videos if video.video_id in matched]
        sources = {}
        blocks = []
        for video in videos:
            candidates = [
                self._speech_source(item, video)
                for item in speech
                if item.chunk.video_id == video.video_id
                and item.score >= settings.citation_score_threshold
            ] + [
                self._frame_source(item, video)
                for item in frames
                if item.frame.video_id == video.video_id
                and item.score >= settings.citation_score_threshold
            ]
            lines = [f"Видео «{video.title}»"]
            if not candidates:
                lines.append("Подтверждающих фрагментов не найдено.")
            for source in candidates:
                label = f"S{len(sources) + 1}"
                sources[label] = source
                kind = "Описание кадра" if source.frame_id else "Реплика"
                lines.append(
                    f"[{label}] {format_timestamp(source.seconds)}. {kind}. {source.text[:1500]}"
                )
            blocks.append("\n".join(lines))
        can_start_without_sources = (
            self.visual_answers.library
            and (len(ready) == 1 or (direct_request and from_end and len(ready) == 2))
        )
        if not sources and not history_images and not can_start_without_sources:
            if library_search:
                return Answer(
                    video_id="",
                    question=question,
                    answer_text=(
                        "В выбранных видео не нашёл фрагментов, которые отвечают на этот вопрос."
                    ),
                )
            titles = ", ".join(f"«{video.title}»" for video in videos)
            return Answer(
                video_id="",
                question=question,
                answer_text=f"В области диалога ({titles}) не найдено подтверждающих фрагментов.",
            )

        messages = build_answer_messages(
            question,
            "\n\n".join(blocks),
            history,
            response_language="русском",
            labeled_sources=True,
        )
        system = messages[0]["content"] + SCOPED_VISUAL_ROUTING
        if library_search:
            system += (
                " Используй предыдущие сообщения как контекст разговора."
                " Отвечай на текущий вопрос и называй видео для каждого цитируемого момента."
            )
        routing = [{"role": "system", "content": system}, messages[-1]]
        max_tokens = (
            max(settings.answer_max_tokens, settings.library_chat_answer_max_tokens)
            if library_search and effort == "high"
            else settings.answer_max_tokens
        )
        raw = ""
        if not history_images:
            raw = self.llm.generate(
                routing,
                temperature=0.2,
                max_tokens=max_tokens,
                reasoning_effort=effort,
            ).strip()
        marker = SCOPED_VISUAL_REQUEST.search(raw)
        images = []
        if history_images or marker or (self.visual_answers.library and direct_request):
            requested = marker[2].upper().split() if marker and marker[2] else []
            if direct_request:
                requested = [label for label in requested if label in sources]
                if sources and (from_end or not requested):
                    labels_by_video = {}
                    for label, source in sources.items():
                        labels_by_video.setdefault(source.video_id, label)
                    ranked = [(item.score, item.chunk.video_id) for item in speech]
                    ranked.extend((item.score, item.frame.video_id) for item in frames)
                    ranked.sort(key=lambda hit: hit[0], reverse=True)
                    ranked_videos = dict.fromkeys(
                        video_id for _, video_id in ranked if video_id in labels_by_video
                    )
                    requested.extend(labels_by_video[video_id] for video_id in ranked_videos)
            partial = (
                (raw[: marker.start()] + raw[marker.end() :]).strip()
                if marker and not direct_request
                else ""
            )
            after = (
                previous_moments
                if any(phrase in question.casefold() for phrase in AFTER_PHRASES)
                else None
            )
            raw, images = self.visual_answers.answer_scope(
                bool(direct_request or (marker and marker[1].upper() == "СЕРИЯ")),
                requested,
                partial,
                messages,
                sources,
                ready,
                requested_time=requested_time,
                from_end=from_end,
                after=after,
                search_chunks=[item.chunk for item in speech]
                if direct_request and requested_time is None
                else (),
                history_images=history_images,
            )
        cited_labels = list(
            dict.fromkeys(
                label.upper() for label in SOURCE_MARKER.findall(raw) if label.upper() in sources
            )
        )
        source_numbers = {label: index for index, label in enumerate(cited_labels, start=1)}
        cited_text = SOURCE_MARKER.sub(
            lambda match: f"[[S{number}]]"
            if (number := source_numbers.get(match[1].upper()))
            else "",
            raw,
        )
        text = re.sub(r" +([,.!?])", r"\1", SOURCE_MARKER.sub("", raw))
        return Answer(
            video_id="",
            question=question,
            answer_text=normalize_answer_text(text, question, response_language="русском"),
            sources=[sources[label] for label in cited_labels],
            frames=images,
            cited_text=normalize_answer_text(cited_text, question, response_language="русском"),
        )

    @staticmethod
    def _speech_source(item: RetrievalResult, video: VideoMeta) -> VideoSource:
        return VideoSource(
            video_id=video.video_id,
            title=video.title,
            seconds=item.chunk.start,
            text=item.chunk.text,
        )

    @staticmethod
    def _frame_source(item: FrameResult, video: VideoMeta) -> VideoSource:
        return VideoSource(
            video_id=video.video_id,
            title=video.title,
            seconds=item.frame.seconds,
            text=item.frame.description,
            frame_id=item.frame.frame_id,
        )
