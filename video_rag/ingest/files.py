from collections.abc import Sequence
from pathlib import Path

from video_rag.config import settings
from video_rag.schemas import KeyFrame, VideoMeta


def remove_data_file(path: Path) -> None:
    try:
        resolved = path.expanduser().resolve()
    except FileNotFoundError:
        return
    if not resolved.is_file():
        return
    if settings.data_dir.resolve() not in resolved.parents:
        return
    resolved.unlink(missing_ok=True)


def remove_chat_frames(video_id: str) -> None:
    for path in (settings.frames_dir / video_id).glob("chat-*.jpg"):
        remove_data_file(path)


def unique_video_path(stem: str, suffix: str) -> Path:
    candidate = settings.videos_dir / f"{stem}{suffix}"
    counter = 2
    while candidate.exists():
        candidate = settings.videos_dir / f"{stem}-{counter}{suffix}"
        counter += 1
    return candidate


def transcript_paths(video_id: str) -> list[Path]:
    return list(settings.transcripts_dir.glob(f"{video_id}__*__*.json"))


def remove_video_files(video: VideoMeta, frames: Sequence[KeyFrame]) -> None:
    video_id = video.video_id
    for frame in frames:
        remove_data_file(Path(frame.path))
    remove_chat_frames(video_id)
    for path in (settings.frames_dir / video_id).glob("preview-*.jpg"):
        remove_data_file(path)
    if video.source_path:
        remove_data_file(Path(video.source_path))
    remove_data_file(settings.audio_dir / f"{video_id}.wav")
    for transcript_path in transcript_paths(video_id):
        remove_data_file(transcript_path)
