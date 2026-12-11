from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

from video_rag.schemas import LibraryChat, LibraryChatDetail, LibraryChatScope, LibraryChatTurn
from video_rag.storage.collections import save_collection
from video_rag.storage.sqlite_connection import connect


class LibraryChatRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def list_library_chats(self) -> list[LibraryChat]:
        with connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT * FROM library_chats WHERE deleted = 0 ORDER BY updated_at DESC, chat_id DESC"
            ).fetchall()
        return [self._row_to_library_chat(row) for row in rows]

    def get_library_chat(self, chat_id: int) -> LibraryChatDetail:
        with connect(self.db_path) as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT * FROM library_chats WHERE chat_id = ? AND deleted = 0",
                (chat_id,),
            ).fetchone()
            if row is None:
                raise LookupError("Чат не найден.")
            turns = connection.execute(
                "SELECT payload FROM library_chat_turns WHERE chat_id = ? ORDER BY turn_id",
                (chat_id,),
            ).fetchall()
        return LibraryChatDetail(
            chat=self._row_to_library_chat(row),
            turns=[LibraryChatTurn.model_validate_json(turn["payload"]) for turn in turns],
        )

    def create_library_chat(
        self,
        title: str,
        scope: LibraryChatScope,
        *,
        import_key: str | None = None,
        turns: Sequence[LibraryChatTurn] = (),
    ) -> LibraryChat:
        with connect(self.db_path) as connection:
            row = connection.execute(
                """
                INSERT INTO library_chats (title, scope, import_key) VALUES (?, ?, ?)
                ON CONFLICT(import_key) DO NOTHING RETURNING *
                """,
                (title, scope.model_dump_json(), import_key),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    "SELECT * FROM library_chats WHERE import_key = ?",
                    (import_key,),
                ).fetchone()
                if row["deleted"]:
                    raise LookupError("Импортированный чат был удалён.")
            else:
                connection.executemany(
                    "INSERT INTO library_chat_turns (chat_id, request_id, payload) VALUES (?, ?, ?)",
                    [
                        (row["chat_id"], f"import-{index}", turn.model_dump_json())
                        for index, turn in enumerate(turns)
                    ],
                )
        return self._row_to_library_chat(row)

    def update_library_chat(
        self,
        chat_id: int,
        title: str | None,
        scope: LibraryChatScope | None,
    ) -> LibraryChat:
        with connect(self.db_path) as connection:
            row = connection.execute(
                """
                UPDATE library_chats SET title = COALESCE(?, title), scope = COALESCE(?, scope),
                    updated_at = CURRENT_TIMESTAMP
                WHERE chat_id = ? AND deleted = 0 RETURNING *
                """,
                (title, scope.model_dump_json() if scope else None, chat_id),
            ).fetchone()
            if row is None:
                raise LookupError("Чат не найден.")
        return self._row_to_library_chat(row)

    def delete_library_chat(self, chat_id: int) -> None:
        with connect(self.db_path) as connection:
            deleted = connection.execute(
                "UPDATE library_chats SET deleted = 1, title = '', scope = '{}' "
                "WHERE chat_id = ? AND deleted = 0",
                (chat_id,),
            )
            if not deleted.rowcount:
                raise LookupError("Чат не найден.")
            connection.execute("DELETE FROM library_chat_turns WHERE chat_id = ?", (chat_id,))

    def get_library_chat_turn(self, chat_id: int, request_id: str) -> LibraryChatTurn | None:
        with connect(self.db_path) as connection:
            return self._find_library_chat_turn(connection, chat_id, request_id)

    def append_library_chat_turn(
        self,
        chat_id: int,
        request_id: str,
        turn: LibraryChatTurn,
        collection_title: str | None = None,
        video_ids: Sequence[str] = (),
    ) -> LibraryChatTurn:
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            chat = connection.execute(
                "SELECT 1 FROM library_chats WHERE chat_id = ? AND deleted = 0",
                (chat_id,),
            ).fetchone()
            if chat is None:
                raise LookupError("Чат не найден.")
            existing = self._find_library_chat_turn(connection, chat_id, request_id)
            if existing is not None:
                return existing
            if collection_title:
                turn.collection = save_collection(
                    connection,
                    collection_title,
                    list(dict.fromkeys(video_ids)),
                )
                turn.answer.answer_text = f"Создал подборку «{turn.collection.title}»."
            connection.execute(
                "INSERT INTO library_chat_turns (chat_id, request_id, payload) VALUES (?, ?, ?)",
                (chat_id, request_id, turn.model_dump_json()),
            )
            connection.execute(
                """
                UPDATE library_chats SET updated_at = CURRENT_TIMESTAMP,
                    title = CASE WHEN title = 'Новый чат' AND
                        (SELECT COUNT(*) FROM library_chat_turns WHERE chat_id = ?) = 1
                        THEN ? ELSE title END
                WHERE chat_id = ?
                """,
                (chat_id, " ".join(turn.question.split())[:72], chat_id),
            )
            return turn

    @staticmethod
    def _find_library_chat_turn(
        connection: sqlite3.Connection,
        chat_id: int,
        request_id: str,
    ) -> LibraryChatTurn | None:
        row = connection.execute(
            "SELECT payload FROM library_chat_turns WHERE chat_id = ? AND request_id = ?",
            (chat_id, request_id),
        ).fetchone()
        return LibraryChatTurn.model_validate_json(row["payload"]) if row else None

    @staticmethod
    def _row_to_library_chat(row: sqlite3.Row) -> LibraryChat:
        return LibraryChat(
            chat_id=row["chat_id"],
            title=row["title"],
            scope=LibraryChatScope.model_validate_json(row["scope"]),
        )
