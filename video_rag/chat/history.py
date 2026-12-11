from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from video_rag.generation.citations import parse_timecode
from video_rag.generation.prompts import attached_frame_times, render_history, video_chat_history
from video_rag.generation.vision import (
    AFTER_PHRASES,
    FRAME_WORD,
    PREVIOUS_FRAME_REFERENCE,
    QUESTION_TIMECODE,
)
from video_rag.schemas import ChatTurn, FrameReference, LibraryChatTurn, VideoMeta

if TYPE_CHECKING:
    from video_rag.storage.sqlite import VideoLibraryRepository


History = Sequence[tuple[str, str]]


def referenced_frames(question: str, turns: Sequence[ChatTurn]) -> list[FrameReference]:
    if not FRAME_WORD.search(question) or any(
        phrase in question.casefold() for phrase in AFTER_PHRASES
    ):
        return []
    times = {parse_timecode(time) for time in QUESTION_TIMECODE.findall(question)}
    if not times and not PREVIOUS_FRAME_REFERENCE.search(question):
        return []
    for turn in reversed(turns):
        frames = [frame for frame in turn.answer.frames if not times or int(frame.seconds) in times]
        if frames:
            return frames
    return []


def words_for_match(text: str) -> set[str]:
    tokens = re.findall(r"[^\W_]+[+#]*", text.casefold().replace("ё", "е"))
    return {
        token[:5] if "а" <= token[0] <= "я" else token
        for token in tokens
        if len(token) >= 3 or token.isdecimal() or token.endswith(("#", "+"))
    }


def select_history(question: str, history: History, count: int) -> list[tuple[str, str]]:
    recent_count = min(len(history), count - 2)
    boundary = len(history) - recent_count
    words = words_for_match(question)
    older = [
        (len(words & words_for_match(f"{asked} {reply}")), index)
        for index, (asked, reply) in enumerate(history[:boundary])
    ]
    relevant = sorted(index for score, index in sorted(older, reverse=True)[:2] if score)
    return [history[index] for index in relevant] + list(history[boundary:])


def thread_history(
    turns: Sequence[LibraryChatTurn],
    videos: Sequence[VideoMeta],
) -> list[tuple[str, str]]:
    history = []
    video_titles = {video.video_id: video.title for video in videos}
    for turn in turns:
        answer = turn.answer
        titles = [source.title for source in answer.sources]
        titles.extend(
            video_titles[frame.video_id]
            for frame in answer.frames
            if frame.video_id in video_titles
        )
        if answer.video_id in video_titles:
            titles.append(video_titles[answer.video_id])
        if turn.collection:
            titles.extend(
                video_titles[video_id]
                for video_id in turn.collection.video_ids
                if video_id in video_titles
            )
        titles = list(dict.fromkeys(titles))
        prefix = f"Видео: {', '.join(titles)}.\n" if titles else ""
        reply = prefix + attached_frame_times(answer.frames) + answer.answer_text
        history.append((turn.question, reply))
    return history


def video_chat_context(
    repository: VideoLibraryRepository,
    question: str,
    videos: Sequence[VideoMeta],
    profile: str | None,
) -> str:
    if profile is None:
        return ""
    blocks = []
    for video in videos:
        turns = repository.video_chats.get_video_chat_turns(video.video_id, profile, limit=20)
        history = select_history(question, video_chat_history(turns), 6)
        if history:
            blocks.append(f"Чат по видео «{video.title}»\n{render_history(history)}")
    return "\n".join(blocks)
