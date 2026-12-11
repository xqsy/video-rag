from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

from video_rag.config import settings
from video_rag.schemas import KeyFrame, SummaryStatus, VideoMeta
from video_rag.storage.collections import CollectionRepository, save_collection
from video_rag.storage.library_chats import LibraryChatRepository
from video_rag.storage.sqlite_connection import connect
from video_rag.storage.sqlite_schema import initialize_schema
from video_rag.storage.video_chats import VideoChatRepository
from video_rag.utils import ensure_parent_dir


class VideoLibraryRepository:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else settings.sqlite_path
        ensure_parent_dir(self.db_path)
        with connect(self.db_path) as connection:
            initialize_schema(connection)
        self.collections = CollectionRepository(self.db_path)
        self.library_chats = LibraryChatRepository(self.db_path)
        self.video_chats = VideoChatRepository(self.db_path)

    def upsert_video(self, video: VideoMeta) -> None:
        with connect(self.db_path) as connection:
            self._write_video(connection, video)

    def _write_video(self, connection: sqlite3.Connection, video: VideoMeta) -> None:
        values = video.model_dump()
        columns = ", ".join(values)
        parameters = ", ".join(f":{column}" for column in values)
        updates = ", ".join(
            f"{column}=excluded.{column}" for column in values if column != "video_id"
        )
        connection.execute(
            f"""
            INSERT INTO videos ({columns}) VALUES ({parameters})
            ON CONFLICT(video_id) DO UPDATE SET {updates}, updated_at=CURRENT_TIMESTAMP
            """,
            values,
        )

    def register_batch(self, videos: Sequence[VideoMeta], collection_title: str | None) -> None:
        with connect(self.db_path) as connection:
            for video in videos:
                self._write_video(connection, video)
            if collection_title:
                save_collection(connection, collection_title, [video.video_id for video in videos])

    def next_job(self) -> VideoMeta | None:
        with connect(self.db_path) as connection:
            row = connection.execute(
                """
                UPDATE videos SET status = 'processing', updated_at = CURRENT_TIMESTAMP,
                    processing_revision = processing_revision + 1, summary_status = 'idle'
                WHERE video_id = (SELECT video_id FROM videos WHERE status = 'new' ORDER BY rowid LIMIT 1)
                RETURNING *
                """
            ).fetchone()
        return self._row_to_video(row) if row else None

    def interrupt_jobs(self) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                "UPDATE videos SET status = 'failed', error = ? WHERE status = 'processing'",
                ("Обработка прервана. Запустите её повторно.",),
            )

    def queue_retry(
        self,
        video_id: str,
        profile: str,
        allow_audio_download: bool | None = None,
    ) -> VideoMeta | None:
        with connect(self.db_path) as connection:
            row = connection.execute(
                """
                UPDATE videos SET status = 'new', profile = ?, error = NULL,
                    allow_audio_download = CASE WHEN youtube_id IS NOT NULL
                        THEN coalesce(?, allow_audio_download) ELSE allow_audio_download END
                WHERE video_id = ? AND status NOT IN ('new', 'processing') RETURNING *
                """,
                (profile, allow_audio_download, video_id),
            ).fetchone()
        return self._row_to_video(row) if row else None

    def get_video(self, video_id: str) -> VideoMeta | None:
        with connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT * FROM videos WHERE video_id = ?",
                (video_id,),
            ).fetchone()
        return self._row_to_video(row) if row else None

    def list_videos(self) -> list[VideoMeta]:
        with connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT * FROM videos ORDER BY updated_at DESC, rowid DESC"
            ).fetchall()
        return [self._row_to_video(row) for row in rows]

    def save_summary(self, video_id: str, content: str) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO summaries (video_id, focus, content)
                VALUES (?, ?, ?)
                ON CONFLICT(video_id, focus) DO UPDATE SET
                    content=excluded.content,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (video_id, "", content),
            )
            connection.execute(
                "UPDATE videos SET summary_status = 'ready' WHERE video_id = ?", (video_id,)
            )

    def set_summary_status(self, video_id: str, status: SummaryStatus) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                "UPDATE videos SET summary_status = ? WHERE video_id = ?", (status, video_id)
            )

    def pending_summary(self) -> VideoMeta | None:
        with connect(self.db_path) as connection:
            row = connection.execute(
                """
                SELECT * FROM videos WHERE status = 'indexed' AND summary_status = 'pending'
                ORDER BY updated_at, rowid LIMIT 1
                """
            ).fetchone()
        return self._row_to_video(row) if row else None

    def list_frames(self, video_id: str) -> list[KeyFrame]:
        with connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT payload FROM frames WHERE video_id = ? ORDER BY seconds, frame_id",
                (video_id,),
            ).fetchall()
        return [KeyFrame.model_validate_json(row["payload"]) for row in rows]

    def get_frame(self, video_id: str, frame_id: str) -> KeyFrame | None:
        with connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT payload FROM frames WHERE video_id = ? AND frame_id = ?",
                (video_id, frame_id),
            ).fetchone()
        return KeyFrame.model_validate_json(row["payload"]) if row else None

    def replace_frames(self, video_id: str, frames: Sequence[KeyFrame]) -> None:
        with connect(self.db_path) as connection:
            connection.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
            connection.executemany(
                "INSERT INTO frames (video_id, frame_id, seconds, payload) VALUES (?, ?, ?, ?)",
                [
                    (video_id, frame.frame_id, frame.seconds, frame.model_dump_json())
                    for frame in frames
                ],
            )

    def clear_summary(self, video_id: str) -> None:
        with connect(self.db_path) as connection:
            connection.execute("DELETE FROM summaries WHERE video_id = ?", (video_id,))
            connection.execute(
                "UPDATE videos SET summary_status = 'idle' WHERE video_id = ?", (video_id,)
            )

    def get_summary(self, video_id: str) -> str | None:
        with connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT content FROM summaries WHERE video_id = ? AND focus = ?",
                (video_id, ""),
            ).fetchone()
        return str(row["content"]) if row else None

    def delete_video(self, video_id: str) -> None:
        with connect(self.db_path) as connection:
            connection.execute("DELETE FROM summaries WHERE video_id = ?", (video_id,))
            connection.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))

    def _row_to_video(self, row: sqlite3.Row) -> VideoMeta:
        return VideoMeta.model_validate(dict(row))
