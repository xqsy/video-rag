from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import TYPE_CHECKING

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
from video_rag.generation.vision import (
    SCOPED_VISUAL_REQUEST,
    SCOPED_VISUAL_ROUTING,
    VISUAL_ROUTING,
    describe_frame_results,
    parse_visual_request,
    visual_answer_messages,
)
from video_rag.ingest.frames import sample_chat_frames
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import Answer, Chunk, FrameReference, FrameResult, KeyFrame, RetrievalResult, VideoMeta, VideoSource

if TYPE_CHECKING:
    from video_rag.services import VideoLibraryService


SOURCE_MARKER = re.compile(r"\[\[?(S\d+)\]\]?", re.IGNORECASE)
VISUAL_UNAVAILABLE = "В доступных материалах недостаточно сведений, чтобы подтвердить визуальную деталь."
ANALYTICAL_QUESTION = re.compile(
    r"\b(?:почему|зачем|объясни(?:те|ть)?|сравни(?:те|ть)?|сопостав\w*|проанализиру\w*|"
    r"обосну\w*|сделай(?:те)?\s+вывод|чем\s+(?:\w+\s+){0,3}(?:отлича\w*|похож\w*)|"
    r"что\s+(?:(?:у|в)\s+них\s+)?общего|в\s+чем\s+(?:разниц\w*|различ\w*|связ\w*|сходств\w*)|"
    r"как\s+(?:\w+\s+){0,3}(?:связан\w*|влия\w*|повлия\w*|работа\w*|устроен\w*)|"
    r"why|explain|compare|contrast|justify|analy[sz]e|infer|"
    r"what\s+(?:is\s+)?the\s+(?:difference|relationship))\b"
)


def _chat_reasoning_effort(question: str) -> str:
    normalized = question.casefold().replace("ё", "е")
    return "high" if ANALYTICAL_QUESTION.search(normalized) else "low"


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
        if self.library:
            results, frame_hits = self.retriever.retrieve_scope(retrieval_query, [video_id], top_k=5)
        else:
            results = self.retriever.retrieve(question=retrieval_query, video_id=video_id)
            frame_hits = []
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
            reasoning_effort=_chat_reasoning_effort(question),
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

    def search_library(
        self, question: str, videos: Sequence[VideoMeta], *, limit: int = 10,
    ) -> list[VideoSource]:
        ready = {video.video_id: video for video in videos if video.status == "indexed"}
        speech, frames = self.retriever.retrieve_scope(question, list(ready), top_k=limit)
        ranked = [
            (item.score, self._speech_source(item, ready[item.chunk.video_id])) for item in speech
        ] + [
            (item.score, self._frame_source(item, ready[item.frame.video_id])) for item in frames
        ]
        return [
            source for score, source in sorted(ranked, key=lambda item: item[0], reverse=True)[:limit]
            if score >= settings.citation_score_threshold
        ]

    def answer_scope(
        self, question: str, videos: Sequence[VideoMeta],
        history: Sequence[tuple[str, str]] | None = None, *,
        library_search: bool = False, search_query: str | None = None,
    ) -> Answer:
        history = limit_history(
            history, settings.library_chat_history_turns if library_search else settings.history_max_turns,
        )
        query = search_query or build_retrieval_query(question, history, settings.retrieval_history_turns)
        ready = {video.video_id: video for video in videos if video.status == "indexed"}
        effort = _chat_reasoning_effort(question)
        per_video = not library_search or len(ready) <= 5
        top_k = 3 if per_video else (24 if effort == "high" else 12)
        speech, frames = self.retriever.retrieve_scope(query, list(ready), per_video=per_video, top_k=top_k)
        if not per_video:
            matched = {item.chunk.video_id for item in speech} | {item.frame.video_id for item in frames}
            videos = [video for video in videos if video.video_id in matched]
        sources = {}
        blocks = []
        for video in videos:
            candidates = [
                self._speech_source(item, video) for item in speech
                if item.chunk.video_id == video.video_id and item.score >= settings.citation_score_threshold
            ] + [
                self._frame_source(item, video) for item in frames
                if item.frame.video_id == video.video_id and item.score >= settings.citation_score_threshold
            ]
            lines = [f"Видео «{video.title}»"]
            if not candidates:
                lines.append("Подтверждающих фрагментов не найдено.")
            for source in candidates:
                label = f"S{len(sources) + 1}"
                sources[label] = source
                kind = "Описание кадра" if source.frame_id else "Реплика"
                lines.append(f"[{label}] {format_timestamp(source.seconds)}. {kind}. {source.text[:1500]}")
            blocks.append("\n".join(lines))
        if not sources:
            if library_search:
                return Answer(
                    video_id="", question=question,
                    answer_text="В выбранных видео не нашёл фрагментов, которые отвечают на этот вопрос.",
                )
            titles = ", ".join(f"«{video.title}»" for video in videos)
            return Answer(
                video_id="", question=question,
                answer_text=f"В области диалога ({titles}) не найдено подтверждающих фрагментов.",
            )

        messages = self._build_answer_messages(
            question, "\n\n".join(blocks), history, response_language="русском", labeled_sources=True,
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
            if library_search and effort == "high" else settings.answer_max_tokens
        )
        raw = self.llm.generate(
            routing, temperature=0.2, max_tokens=max_tokens, reasoning_effort=effort,
        ).strip()
        marker = SCOPED_VISUAL_REQUEST.match(raw)
        images = []
        if marker:
            raw, images = self._scoped_visual_answer(
                marker[1].upper() == "СЕРИЯ", marker[2].upper().split(), raw[marker.end():].strip(),
                messages, sources, ready,
            )
        cited_labels = list(dict.fromkeys(
            label.upper() for label in SOURCE_MARKER.findall(raw) if label.upper() in sources
        ))
        source_numbers = {label: index for index, label in enumerate(cited_labels, start=1)}
        cited_text = SOURCE_MARKER.sub(
            lambda match: f"[[S{number}]]" if (number := source_numbers.get(match[1].upper())) else "",
            raw,
        )
        text = re.sub(r" +([,.!?])", r"\1", SOURCE_MARKER.sub("", raw))
        return Answer(
            video_id="", question=question,
            answer_text=normalize_answer_text(text, question, response_language="русском"),
            sources=[sources[label] for label in cited_labels], frames=images,
            cited_text=normalize_answer_text(cited_text, question, response_language="русском"),
        )

    def _scoped_visual_answer(
        self, sequence: bool, requested: list[str], partial: str, messages,
        sources: dict[str, VideoSource], videos: dict[str, VideoMeta],
    ) -> tuple[str, list[FrameReference]]:
        model = settings.openrouter_vision_model
        if not model or not self.library:
            return f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip(), []
        images = []
        labels = []
        excerpts = []
        used = set()
        for label in requested:
            source = sources.get(label)
            if source is None or source.video_id in used:
                continue
            video = videos[source.video_id]
            frames, nearby = self._visual_evidence(
                video, source.seconds, sequence, preferred_frame_id=source.frame_id,
            )
            if frames:
                excerpts.append(f"Видео «{video.title}»\n{nearby}")
            for frame, path in frames:
                new_label = f"S{len(sources) + 1}"
                sources[new_label] = VideoSource(
                    video_id=video.video_id, title=video.title, seconds=frame.seconds,
                    text=nearby, frame_id=frame.frame_id,
                )
                labels.append(new_label)
                images.append((frame, path))
            used.add(source.video_id)
            if sequence or len(used) >= 2:
                break
        if not images:
            return f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip(), []
        try:
            content = self.llm.generate(
                messages=visual_answer_messages(messages, images, "\n\n".join(excerpts), labels),
                model=model, max_tokens=settings.answer_max_tokens,
            )
        except Exception:
            logger.exception("Could not analyze frames in the selected videos")
            return f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip(), []
        return content, [frame for frame, _ in images]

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
        grounded_time = requested_time if requested_time is not None and any(
            item.chunk.start - 1 <= requested_time <= item.chunk.end + 1 for item in results
        ) else None
        anchor = next(
            (value for value in (
                previous_time if use_previous else None, grounded_time,
                frame_hits[0].frame.seconds if frame_hits else None,
                results[0].chunk.start if results else None,
            ) if value is not None),
            None,
        )
        if anchor is None:
            return self._visual_unavailable(video_id, question, partial, results)
        images, excerpts = self._visual_evidence(
            video, anchor, sequence, prefer_after=use_previous,
            preferred_chunk_id=results[0].chunk.chunk_id if results and requested_time is None else None,
        )
        if not images:
            return self._visual_unavailable(video_id, question, partial, results)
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

    def _visual_evidence(
        self, video: VideoMeta, anchor: float, sequence: bool, *,
        prefer_after: bool = False, preferred_frame_id: str | None = None,
        preferred_chunk_id: str | None = None,
    ) -> tuple[list[tuple[FrameReference, Path]], str]:
        images = []
        if not sequence:
            frames = [
                item for item in self.library.repository.list_frames(video.video_id)
                if Path(item.path).is_file() and (
                    abs(item.seconds - anchor) <= 2 or item.frame_id == preferred_frame_id
                    or item.chunk_id == preferred_chunk_id
                )
            ]
            chosen = min(
                frames, key=lambda item: (item.frame_id != preferred_frame_id, abs(item.seconds - anchor)),
                default=None,
            )
            if chosen:
                images = [(FrameReference(**chosen.model_dump()), Path(chosen.path))]
        if not images:
            images = sample_chat_frames(video, anchor, sequence, prefer_after)
        if not images:
            return [], ""
        transcript = self.library.load_transcript(video.video_id)
        first, last = images[0][0].seconds, images[-1][0].seconds
        excerpts = "\n".join(
            f"[{format_timestamp(item.start)}] {item.text}"
            for item in (transcript.segments if transcript else [])
            if item.start <= last + 2 and item.end >= first - 2
        )
        return images, excerpts

    def _visual_unavailable(
        self, video_id: str, question: str, partial: str, results: Sequence[RetrievalResult],
    ) -> Answer:
        text = f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip()
        return Answer(
            video_id=video_id, question=question, answer_text=text,
            citations=verify_citations(partial, results),
        )

    def summarize(self, video_id: str) -> str:
        chunks = self._collect_chunks_for_summary(video_id=video_id)
        if not chunks:
            return normalize_summary_structure("")

        groups = self._group_chunks(chunks, group_size=settings.summary_group_size)
        frames = self.library.repository.list_frames(video_id) if self.library else []
        partial_summaries = [
            self._summarize_chunk_group(group, frames)
            for group in groups
        ]
        if len(partial_summaries) == 1:
            return normalize_summary_structure(partial_summaries[0])
        reduce_messages = self._build_reduce_summary_messages(partial_summaries)
        reduced = self.llm.generate(
            messages=reduce_messages,
            temperature=0.2,
            max_tokens=settings.summary_reduce_max_tokens,
            reasoning_effort="high",
        )
        return normalize_summary_structure(reduced)

    def _collect_chunks_for_summary(self, video_id: str) -> list[Chunk]:
        store = getattr(self.retriever, "store", None)
        if store is None or not hasattr(store, "list_chunks"):
            raise RuntimeError("Retriever store does not support listing chunks for summary generation.")
        return list(store.list_chunks(video_id))

    def _summarize_chunk_group(self, chunks: Sequence[Chunk], frames: Sequence[KeyFrame]) -> str:
        context = self._render_chunk_context(chunks)
        chunk_ids = {chunk.chunk_id for chunk in chunks}
        visual_moments = "\n".join(
            f"[{format_timestamp(frame.seconds)}] {frame.description or frame.excerpt}"
            for frame in frames if frame.chunk_id in chunk_ids
        )
        if visual_moments:
            context += f"\n\nЭпизоды с иллюстрациями для таймлайна:\n{visual_moments}"
        messages = self._build_summary_messages(context=context)
        return normalize_summary_structure(
            self.llm.generate(
                messages=messages,
                temperature=0.2,
                max_tokens=settings.summary_chunk_max_tokens,
                reasoning_effort="low",
            )
        )

    def _group_chunks(self, chunks: Sequence[Chunk], group_size: int) -> list[list[Chunk]]:
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        return [list(chunks[index : index + group_size]) for index in range(0, len(chunks), group_size)]
