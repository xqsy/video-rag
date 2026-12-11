from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

from video_rag.schemas import ChatTurn
from video_rag.storage.sqlite_connection import connect


class VideoChatRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @staticmethod
    def _open_video_chat(
        connection: sqlite3.Connection, video_id: str, profile: str
    ) -> sqlite3.Row:
        connection.execute(
            "INSERT INTO video_chats (video_id, profile) VALUES (?, ?) "
            "ON CONFLICT(video_id, profile) DO NOTHING",
            (video_id, profile),
        )
        return connection.execute(
            "SELECT chat_id, revision FROM video_chats WHERE video_id = ? AND profile = ?",
            (video_id, profile),
        ).fetchone()

    def open_video_chat(self, video_id: str, profile: str) -> tuple[int, int]:
        with connect(self.db_path) as connection:
            row = self._open_video_chat(connection, video_id, profile)
        return row["chat_id"], row["revision"]

    def get_video_chat_turns(
        self,
        video_id: str,
        profile: str,
        limit: int = -1,
    ) -> list[ChatTurn]:
        with connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT payload FROM video_chat_turns
                WHERE chat_id = (SELECT chat_id FROM video_chats WHERE video_id = ? AND profile = ?)
                ORDER BY imported, turn_id DESC LIMIT ?
                """,
                (video_id, profile, limit),
            ).fetchall()
        return [ChatTurn.model_validate_json(row["payload"]) for row in reversed(rows)]

    def get_video_chat_turn(self, chat_id: int, request_id: str) -> ChatTurn | None:
        with connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT payload FROM video_chat_turns WHERE chat_id = ? AND request_id = ?",
                (chat_id, request_id),
            ).fetchone()
        return ChatTurn.model_validate_json(row["payload"]) if row else None

    def append_video_chat_turn(
        self,
        chat_id: int,
        revision: int,
        request_id: str,
        turn: ChatTurn,
    ) -> ChatTurn:
        with connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO video_chat_turns (chat_id, request_id, payload)
                SELECT chat_id, ?, ? FROM video_chats WHERE chat_id = ? AND revision = ?
                ON CONFLICT(chat_id, request_id) DO NOTHING
                """,
                (request_id, turn.model_dump_json(), chat_id, revision),
            )
            row = connection.execute(
                """
                SELECT payload FROM video_chat_turns JOIN video_chats USING (chat_id)
                WHERE chat_id = ? AND revision = ? AND request_id = ?
                """,
                (chat_id, revision, request_id),
            ).fetchone()
            if row is None:
                raise LookupError("Переписка изменилась во время ответа. Повторите вопрос.")
        return ChatTurn.model_validate_json(row["payload"])

    def import_video_chat(self, video_id: str, profile: str, turns: Sequence[ChatTurn]) -> None:
        with connect(self.db_path) as connection:
            chat = self._open_video_chat(connection, video_id, profile)
            changed = connection.execute(
                "UPDATE video_chats SET imported = 1 WHERE chat_id = ? AND imported = 0",
                (chat["chat_id"],),
            )
            if changed.rowcount:
                connection.executemany(
                    """
                    INSERT INTO video_chat_turns (chat_id, request_id, payload, imported)
                    VALUES (?, ?, ?, 1)
                    """,
                    [
                        (chat["chat_id"], f"import-{index}", turn.model_dump_json())
                        for index, turn in enumerate(turns)
                    ],
                )

    def clear_video_chat(self, video_id: str, profile: str) -> None:
        with connect(self.db_path) as connection:
            chat = self._open_video_chat(connection, video_id, profile)
            connection.execute(
                "UPDATE video_chats SET revision = revision + 1, imported = 1 WHERE chat_id = ?",
                (chat["chat_id"],),
            )
            connection.execute("DELETE FROM video_chat_turns WHERE chat_id = ?", (chat["chat_id"],))
