from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import TYPE_CHECKING

from loguru import logger

from video_rag.config import settings
from video_rag.generation.citations import extract_citations, parse_timecode, verify_citations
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
    VIDEO_END,
    VISUAL_ROUTING,
    describe_frame_results,
    direct_visual_request,
    parse_visual_request,
    parse_visual_search,
    render_visual_timeline,
    visual_answer_messages,
)
from video_rag.ingest.frames import sample_chat_frames, sample_frames_at
from video_rag.retrieval.dense import DenseRetriever
from video_rag.schemas import Answer, Chunk, FrameReference, FrameResult, KeyFrame, RetrievalResult, VideoMeta, VideoSource

if TYPE_CHECKING:
    from video_rag.services import VideoLibraryService


SOURCE_MARKER = re.compile(r"\[\[?(S\d+)\]\]?", re.IGNORECASE)
VISUAL_UNAVAILABLE = "В доступных материалах недостаточно сведений, чтобы подтвердить визуальную деталь."
YOUTUBE_FRAMES_UNAVAILABLE = (
    "Не удалось получить кадры с YouTube. Можно прикрепить видео через «Добавить исходный файл»."
)
VISUAL_SEARCH_ROUNDS = 2
AFTER_PHRASES = ("после этого", "затем", "дальше", "потом", "after that")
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
        direct_request = (
            direct_visual_request(question, limited_history[-1][0] if limited_history else "")
            if self.library else None
        )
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
        if not results and not frame_hits and direct_request is None:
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
        if direct_request is not None:
            requested_time, from_end = direct_request
            return self._answer_with_images(
                video_id, question, messages, results, frame_hits, (True, requested_time, ""),
                limited_history, from_end=from_end, user_time=requested_time is not None,
                scan_chunk=requested_time is None,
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
                from_end=bool(VIDEO_END.search(question)),
            )
        normalized_answer = normalize_answer_text(raw_answer, question, response_language="русском")
        citations = verify_citations(normalized_answer, results)
        frame_times = {format_timestamp(item.frame.seconds) for item in frame_hits}
        citations = list(dict.fromkeys([*citations, *[
            time for time in extract_citations(normalized_answer) if time in frame_times
        ]]))
        return Answer(
            video_id=video_id,
            question=question,
            answer_text=normalized_answer,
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
        previous_moments: dict[str, float] | None = None,
    ) -> Answer:
        history = limit_history(
            history, settings.library_chat_history_turns if library_search else settings.history_max_turns,
        )
        direct_request = direct_visual_request(question, history[-1][0] if history else "")
        requested_time, from_end = direct_request or (None, bool(VIDEO_END.search(question)))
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
        can_start_without_sources = self.library and direct_request and 0 < len(ready) <= (2 if from_end else 1)
        if not sources and not can_start_without_sources:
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
        marker = SCOPED_VISUAL_REQUEST.search(raw)
        images = []
        if marker or (self.library and direct_request):
            requested = marker[2].upper().split() if marker else []
            if direct_request:
                requested = [label for label in requested if label in sources]
                if sources and (from_end or not requested):
                    labels_by_video = {}
                    for label, source in sources.items():
                        labels_by_video.setdefault(source.video_id, label)
                    ranked = [(item.score, item.chunk.video_id) for item in speech]
                    ranked.extend((item.score, item.frame.video_id) for item in frames)
                    ranked.sort(key=lambda hit: hit[0], reverse=True)
                    ranked_videos = dict.fromkeys(video_id for _, video_id in ranked if video_id in labels_by_video)
                    requested.extend(labels_by_video[video_id] for video_id in ranked_videos)
            partial = (raw[:marker.start()] + raw[marker.end():]).strip() if marker else ""
            after = previous_moments if any(phrase in question.casefold() for phrase in AFTER_PHRASES) else None
            raw, images = self._scoped_visual_answer(
                bool(direct_request or (marker and marker[1].upper() == "СЕРИЯ")),
                requested, partial, messages, sources, ready,
                requested_time=requested_time, from_end=from_end, after=after,
                search_chunks=[item.chunk for item in speech] if direct_request and requested_time is None else (),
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
        *, requested_time: float | None = None, from_end: bool = False,
        after: dict[str, float] | None = None,
        search_chunks: Sequence[Chunk] = (),
    ) -> tuple[str, list[FrameReference]]:
        if not self.library:
            return f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip(), []
        images = []
        selected = {}
        for label in requested:
            if source := sources.get(label):
                selected.setdefault(source.video_id, source)
        if not selected and not requested and 0 < len(videos) <= (2 if from_end else 1):
            selected = dict.fromkeys(videos)
        unavailable = []
        for video_id, source in list(selected.items())[:1 if sequence and not from_end else 2]:
            video = videos[video_id]
            if requested_time is not None and video.duration_seconds and requested_time >= video.duration_seconds:
                return "Этот таймкод за пределами видео.", []
            at_end = from_end and bool(video.duration_seconds and video.duration_seconds > 0)
            previous_time = (after or {}).get(video_id) if sequence and not at_end else None
            anchor = (video.duration_seconds if at_end else requested_time)
            if anchor is None:
                anchor = previous_time if previous_time is not None else (source.seconds if source else 0)
            frames = self._visual_evidence(
                video, anchor, sequence or at_end, from_end=at_end,
                prefer_after=previous_time is not None and requested_time is None,
                preferred_frame_id=source.frame_id if source and requested_time is None else None,
                search_chunks=search_chunks,
            )
            if not frames and video.youtube_id and not video.source_path:
                unavailable.append(video)
            images.extend(frames)
        if not images:
            detail = self._youtube_frame_error(unavailable) if unavailable else VISUAL_UNAVAILABLE
            return f"{partial}\n\n{detail}".strip(), []
        analysis = self._analyze_visual_timeline(
            messages, images, videos, sources=sources, fixed_time=requested_time is not None,
            from_end=from_end, after=after,
        )
        if analysis is None:
            return f"{partial}\n\n{VISUAL_UNAVAILABLE}".strip(), []
        content, frames = analysis
        checked = {frame.video_id for frame, _ in images}
        unavailable = [video for video in unavailable if video.video_id not in checked]
        if unavailable:
            content = f"{content}\n\n{self._youtube_frame_error(unavailable)}"
        return content, frames

    @staticmethod
    def _youtube_frame_error(videos: Sequence[VideoMeta]) -> str:
        titles = ", ".join(f"«{video.title}»" for video in videos)
        return f"Не удалось получить кадры с YouTube для {titles}. Можно прикрепить видео через «Добавить исходный файл»."

    @staticmethod
    def _speech_source(item: RetrievalResult, video: VideoMeta) -> VideoSource:
        return VideoSource(video_id=video.video_id, title=video.title, seconds=item.chunk.start, text=item.chunk.text)

    @staticmethod
    def _frame_source(item: FrameResult, video: VideoMeta) -> VideoSource:
        return VideoSource(
            video_id=video.video_id, title=video.title, seconds=item.frame.seconds,
            text=item.frame.description, frame_id=item.frame.frame_id,
        )

    def _analyze_visual_timeline(
        self, messages, images: list[tuple[FrameReference, Path]], videos: dict[str, VideoMeta],
        *, sources: dict[str, VideoSource] | None = None, fixed_time: bool = False,
        from_end: bool = False, after: dict[str, float] | None = None,
    ) -> tuple[str, list[FrameReference]] | None:
        catalog = {f"V{number}": video for number, video in enumerate(videos.values(), 1)}
        catalog_text = "\n".join(
            f"[{label}] «{video.title}»"
            + (f" · длительность {format_timestamp(video.duration_seconds)}" if video.duration_seconds else "")
            + (f" · искать после {format_timestamp(after[video.video_id])}" if after and video.video_id in after else "")
            for label, video in catalog.items()
        )
        video_labels = {video.video_id: label for label, video in catalog.items()}
        transcripts = {}
        labels: list[str] = []
        last_batch = images.copy()
        remaining = 0 if fixed_time else VISUAL_SEARCH_ROUNDS
        searched = False
        note = ""
        partial = ""
        while True:
            excerpts = {}
            timelines = []
            for video_id in dict.fromkeys(frame.video_id for frame, _ in images):
                if video_id not in transcripts:
                    transcripts[video_id] = self.library.load_transcript(video_id)
                transcript = transcripts[video_id]
                segments = transcript.segments if transcript else []
                times = [frame.seconds for frame, _ in images if frame.video_id == video_id]
                nearby = "\n".join(
                    f"[{format_timestamp(item.start)}] {item.text}"
                    for item in segments
                    if any(item.start <= seconds + 2 and item.end >= seconds - 2 for seconds in times)
                )
                excerpts[video_id] = nearby
                if segments and not fixed_time:
                    timelines.append(f"[{video_labels[video_id]}]\n{render_visual_timeline(segments)}")
            if sources is not None:
                for frame, _ in images[len(labels):]:
                    label = f"S{len(sources) + 1}"
                    sources[label] = VideoSource(
                        **frame.model_dump(), title=videos[frame.video_id].title,
                        text=excerpts[frame.video_id],
                    )
                    labels.append(label)
            excerpt_text = "\n\n".join(
                f"[{video_labels[video_id]}] «{videos[video_id].title}»\n{nearby}"
                for video_id, nearby in excerpts.items() if nearby
            )
            try:
                raw = self.llm.generate(
                    messages=visual_answer_messages(
                        messages, images, excerpt_text, labels or None,
                        timeline="\n\n".join([catalog_text, *timelines, note]) if not fixed_time else "",
                        search_remaining=remaining,
                    ),
                    model=settings.openrouter_vision_model, max_tokens=settings.answer_max_tokens,
                )
            except Exception:
                logger.exception("Could not analyze video frames")
                return (partial or VISUAL_UNAVAILABLE, [frame for frame, _ in last_batch]) if searched else None
            request = parse_visual_search(raw)
            if request is None:
                if not searched:
                    return raw, [frame for frame, _ in images]
                if labels:
                    cited = {label.upper() for label in SOURCE_MARKER.findall(raw)}
                    selected = [frame for (frame, _), label in zip(images, labels, strict=True) if label in cited]
                else:
                    cited = set(extract_citations(raw))
                    selected = [frame for frame, _ in images if format_timestamp(frame.seconds) in cited]
                return raw, selected or [frame for frame, _ in last_batch]

            label, times, partial = request
            if not remaining:
                return partial or VISUAL_UNAVAILABLE, [frame for frame, _ in last_batch]
            remaining -= 1
            searched = True
            video = catalog.get(label)
            fresh = []
            if video:
                if video.video_id not in transcripts:
                    transcripts[video.video_id] = self.library.load_transcript(video.video_id)
                transcript = transcripts[video.video_id]
                duration = video.duration_seconds or (transcript.duration_seconds if transcript else 0)
                earliest = max((after or {}).get(video.video_id, 0), duration - 40 if from_end else 0)
                checked = {int(frame.seconds) for frame, _ in images if frame.video_id == video.video_id}
                timestamps = [time for time in times if earliest <= time < duration and int(time) not in checked]
                fresh = sample_frames_at(video, timestamps, youtube=self.library.youtube) if timestamps else []
            if fresh:
                images.extend(fresh)
                last_batch = fresh
            note = "" if fresh else "Запрошенные отметки уже проверены, недоступны или вне области поиска."

    def _answer_with_images(
        self, video_id: str, question: str, messages, results: Sequence[RetrievalResult],
        frame_hits: Sequence[FrameResult], request: tuple[bool, float | None, str],
        history: Sequence[tuple[str, str]], *, from_end: bool = False, user_time: bool = False,
        scan_chunk: bool = False,
    ) -> Answer:
        sequence, requested_time, partial = request
        video = self.library.get_video(video_id)
        if video is None or video.status != "indexed":
            return self._visual_unavailable(video_id, question, partial, results)

        anchors = extract_citations(history[-1][1]) if history else []
        previous_time = parse_timecode(anchors[0]) if anchors else None
        from_end = from_end and bool(video.duration_seconds and video.duration_seconds > 0)
        use_previous = sequence and not from_end and not user_time and previous_time is not None and (
            requested_time is None or abs(requested_time - previous_time) <= 2
            or any(phrase in question.casefold() for phrase in AFTER_PHRASES)
        )
        if user_time and requested_time is not None:
            if video.duration_seconds and requested_time >= video.duration_seconds:
                return self._visual_unavailable(
                    video_id, question, partial, results, detail="Этот таймкод за пределами видео.",
                )
            grounded_time = requested_time
        else:
            grounded_time = requested_time if requested_time is not None and any(
                item.chunk.start - 1 <= requested_time <= item.chunk.end + 1 for item in results
            ) else None
        anchor = next(
            (value for value in (
                video.duration_seconds if from_end else None,
                previous_time if use_previous else None, grounded_time,
                frame_hits[0].frame.seconds if frame_hits else None,
                results[0].chunk.start if results else None,
            ) if value is not None),
            None,
        )
        if anchor is None:
            return self._visual_unavailable(video_id, question, partial, results)
        images = self._visual_evidence(
            video, anchor, sequence or from_end, prefer_after=use_previous, from_end=from_end,
            preferred_chunk_id=results[0].chunk.chunk_id if results and requested_time is None else None,
            search_chunks=[item.chunk for item in results] if scan_chunk else (),
        )
        if not images:
            detail = (
                YOUTUBE_FRAMES_UNAVAILABLE
                if video.youtube_id and not video.source_path else VISUAL_UNAVAILABLE
            )
            return self._visual_unavailable(video_id, question, partial, results, detail=detail)
        analysis = self._analyze_visual_timeline(
            messages, images, {video_id: video}, fixed_time=user_time, from_end=from_end,
            after={video_id: previous_time} if use_previous else None,
        )
        if analysis is None:
            return self._visual_unavailable(video_id, question, partial, results)
        content, frames = analysis
        text = normalize_answer_text(content, question, response_language="русском")
        frame_times = {format_timestamp(frame.seconds) for frame in frames}
        verified_speech = set(verify_citations(text, results))
        citations = [item for item in extract_citations(text) if item in frame_times or item in verified_speech]
        return Answer(video_id=video_id, question=question, answer_text=text, citations=citations, frames=frames)

    def _visual_evidence(
        self, video: VideoMeta, anchor: float, sequence: bool, *,
        prefer_after: bool = False, preferred_frame_id: str | None = None,
        preferred_chunk_id: str | None = None, from_end: bool = False,
        search_chunks: Sequence[Chunk] = (),
    ) -> list[tuple[FrameReference, Path]]:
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
            chunk = None
            if sequence and not (prefer_after or from_end):
                chunk = next((
                    item for item in search_chunks if item.video_id == video.video_id
                    and item.start <= anchor < item.end and item.end - item.start >= 12
                ), None)
            if chunk is not None:
                duration = chunk.end - chunk.start
                images = sample_frames_at(
                    video, [chunk.start + 0.5, chunk.start + duration / 2, chunk.start + duration * 0.75],
                    youtube=self.library.youtube,
                )
            else:
                images = sample_chat_frames(
                    video, anchor, sequence, prefer_after, from_end=from_end, youtube=self.library.youtube,
                )
        return images

    def _visual_unavailable(
        self, video_id: str, question: str, partial: str, results: Sequence[RetrievalResult],
        *, detail: str = VISUAL_UNAVAILABLE,
    ) -> Answer:
        text = f"{partial}\n\n{detail}".strip()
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
