from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
import sqlite3

from video_rag.config import settings
from video_rag.generation.topics import normalize_topic_title, topic_from_video_title
from video_rag.schemas import (
    ChatTurn, KeyFrame, LibraryChat, LibraryChatDetail, LibraryChatScope, LibraryChatTurn,
    SummaryStatus, VideoCollection, VideoMeta,
)
from video_rag.utils import ensure_parent_dir


class VideoLibraryRepository:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else settings.sqlite_path
        ensure_parent_dir(self.db_path)
        self._initialize()

    def upsert_video(self, video: VideoMeta) -> None:
        with self._connect() as connection:
            self._write_video(connection, video)

    def _write_video(self, connection: sqlite3.Connection, video: VideoMeta) -> None:
        values = video.model_dump()
        columns = ", ".join(values)
        parameters = ", ".join(f":{column}" for column in values)
        updates = ", ".join(f"{column}=excluded.{column}" for column in values if column != "video_id")
        connection.execute(
            f"""
            INSERT INTO videos ({columns}) VALUES ({parameters})
            ON CONFLICT(video_id) DO UPDATE SET {updates}, updated_at=CURRENT_TIMESTAMP
            """,
            values,
        )

    def register_batch(self, videos: Sequence[VideoMeta], collection_title: str | None) -> None:
        with self._connect() as connection:
            for video in videos:
                self._write_video(connection, video)
            if collection_title:
                self._save_collection(connection, collection_title, [video.video_id for video in videos])

    def next_job(self) -> VideoMeta | None:
        with self._connect() as connection:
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
        with self._connect() as connection:
            connection.execute(
                "UPDATE videos SET status = 'failed', error = ? WHERE status = 'processing'",
                ("Обработка прервана. Запустите её повторно.",),
            )

    def queue_retry(
        self, video_id: str, profile: str, allow_audio_download: bool | None = None,
    ) -> VideoMeta | None:
        with self._connect() as connection:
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
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM videos WHERE video_id = ?",
                (video_id,),
            ).fetchone()
        return self._row_to_video(row) if row else None

    def list_videos(self) -> list[VideoMeta]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM videos ORDER BY updated_at DESC, rowid DESC"
            ).fetchall()
        return [self._row_to_video(row) for row in rows]

    def list_collections(self) -> list[VideoCollection]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.collection_id, c.title, c.thematic, m.video_id
                FROM collections c LEFT JOIN collection_videos m USING (collection_id)
                ORDER BY c.collection_id, m.position
                """
            ).fetchall()
        collections: dict[int, VideoCollection] = {}
        for row in rows:
            collection = collections.setdefault(
                row["collection_id"],
                VideoCollection(
                    collection_id=row["collection_id"], title=row["title"], thematic=row["thematic"],
                ),
            )
            if row["video_id"] is not None:
                collection.video_ids.append(row["video_id"])
        return list(collections.values())

    def save_collection(
        self, title: str, video_ids: Sequence[str], collection_id: int | None = None,
    ) -> VideoCollection:
        with self._connect() as connection:
            return self._save_collection(connection, title, list(dict.fromkeys(video_ids)), collection_id)

    def _save_collection(
        self, connection: sqlite3.Connection, title: str, video_ids: list[str],
        collection_id: int | None = None,
    ) -> VideoCollection:
        thematic = False
        if collection_id is None:
            collection_id = connection.execute(
                "INSERT INTO collections (title) VALUES (?)", (title,)
            ).lastrowid
        else:
            row = connection.execute(
                "UPDATE collections SET title = ? WHERE collection_id = ? RETURNING thematic",
                (title, collection_id),
            ).fetchone()
            if row is None:
                raise LookupError("Подборка не найдена.")
            thematic = bool(row["thematic"])
            if thematic and not normalize_topic_title(title):
                raise ValueError("Укажите название темы.")
            connection.execute("DELETE FROM collection_videos WHERE collection_id = ?", (collection_id,))
        connection.executemany(
            "INSERT INTO collection_videos (collection_id, video_id, position) VALUES (?, ?, ?)",
            [(collection_id, video_id, position) for position, video_id in enumerate(video_ids)],
        )
        return VideoCollection(
            collection_id=collection_id, title=title, video_ids=video_ids,
            thematic=thematic,
        )

    def list_library_chats(self) -> list[LibraryChat]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM library_chats WHERE deleted = 0 ORDER BY updated_at DESC, chat_id DESC"
            ).fetchall()
        return [self._row_to_library_chat(row) for row in rows]

    def get_library_chat(self, chat_id: int) -> LibraryChatDetail:
        with self._connect() as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT * FROM library_chats WHERE chat_id = ? AND deleted = 0", (chat_id,),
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
        self, title: str, scope: LibraryChatScope, *,
        import_key: str | None = None, turns: Sequence[LibraryChatTurn] = (),
    ) -> LibraryChat:
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO library_chats (title, scope, import_key) VALUES (?, ?, ?)
                ON CONFLICT(import_key) DO NOTHING RETURNING *
                """,
                (title, scope.model_dump_json(), import_key),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    "SELECT * FROM library_chats WHERE import_key = ?", (import_key,),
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
        self, chat_id: int, title: str | None, scope: LibraryChatScope | None,
    ) -> LibraryChat:
        with self._connect() as connection:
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
        with self._connect() as connection:
            deleted = connection.execute(
                "UPDATE library_chats SET deleted = 1, title = '', scope = '{}' "
                "WHERE chat_id = ? AND deleted = 0",
                (chat_id,),
            )
            if not deleted.rowcount:
                raise LookupError("Чат не найден.")
            connection.execute("DELETE FROM library_chat_turns WHERE chat_id = ?", (chat_id,))

    def get_library_chat_turn(self, chat_id: int, request_id: str) -> LibraryChatTurn | None:
        with self._connect() as connection:
            return self._find_library_chat_turn(connection, chat_id, request_id)

    def append_library_chat_turn(
        self, chat_id: int, request_id: str, turn: LibraryChatTurn,
        collection_title: str | None = None, video_ids: Sequence[str] = (),
    ) -> LibraryChatTurn:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            chat = connection.execute(
                "SELECT 1 FROM library_chats WHERE chat_id = ? AND deleted = 0", (chat_id,),
            ).fetchone()
            if chat is None:
                raise LookupError("Чат не найден.")
            existing = self._find_library_chat_turn(connection, chat_id, request_id)
            if existing is not None:
                return existing
            if collection_title:
                turn.collection = self._save_collection(
                    connection, collection_title, list(dict.fromkeys(video_ids)),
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
        connection: sqlite3.Connection, chat_id: int, request_id: str,
    ) -> LibraryChatTurn | None:
        row = connection.execute(
            "SELECT payload FROM library_chat_turns WHERE chat_id = ? AND request_id = ?",
            (chat_id, request_id),
        ).fetchone()
        return LibraryChatTurn.model_validate_json(row["payload"]) if row else None

    @staticmethod
    def _row_to_library_chat(row: sqlite3.Row) -> LibraryChat:
        return LibraryChat(
            chat_id=row["chat_id"], title=row["title"],
            scope=LibraryChatScope.model_validate_json(row["scope"]),
        )

    @staticmethod
    def _open_video_chat(connection: sqlite3.Connection, video_id: str, profile: str) -> sqlite3.Row:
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
        with self._connect() as connection:
            row = self._open_video_chat(connection, video_id, profile)
        return row["chat_id"], row["revision"]

    def get_video_chat_turns(
        self, video_id: str, profile: str, limit: int = -1,
    ) -> list[ChatTurn]:
        with self._connect() as connection:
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
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM video_chat_turns WHERE chat_id = ? AND request_id = ?",
                (chat_id, request_id),
            ).fetchone()
        return ChatTurn.model_validate_json(row["payload"]) if row else None

    def append_video_chat_turn(
        self, chat_id: int, revision: int, request_id: str, turn: ChatTurn,
    ) -> ChatTurn:
        with self._connect() as connection:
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
        with self._connect() as connection:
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
        with self._connect() as connection:
            chat = self._open_video_chat(connection, video_id, profile)
            connection.execute(
                "UPDATE video_chats SET revision = revision + 1, imported = 1 WHERE chat_id = ?",
                (chat["chat_id"],),
            )
            connection.execute("DELETE FROM video_chat_turns WHERE chat_id = ?", (chat["chat_id"],))

    def assign_topic(
        self, video_id: str, title: str, replace: Sequence[int] = (),
    ) -> VideoCollection:
        title = normalize_topic_title(title)
        if not title:
            raise ValueError("Укажите название темы.")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            return self._assign_topic(connection, video_id, title, replace)

    def repair_invalid_topics(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT c.collection_id, c.title, v.video_id, v.title AS video_title
                FROM collections c LEFT JOIN collection_videos m USING (collection_id)
                LEFT JOIN videos v USING (video_id) WHERE c.thematic = 1
                """
            ).fetchall()
            invalid = [row for row in rows if not normalize_topic_title(row["title"])]
            for row in invalid:
                if row["video_id"]:
                    self._assign_topic(connection, row["video_id"], topic_from_video_title(row["video_title"]))
            connection.executemany(
                "DELETE FROM collections WHERE collection_id = ?",
                [(collection_id,) for collection_id in {row["collection_id"] for row in invalid}],
            )

    def _assign_topic(
        self, connection: sqlite3.Connection, video_id: str, title: str, replace: Sequence[int] = (),
    ) -> VideoCollection:
        rows = connection.execute(
            """
            SELECT c.collection_id, c.title, m.video_id, m.position
            FROM collections c LEFT JOIN collection_videos m USING (collection_id)
            WHERE c.thematic = 1 ORDER BY c.collection_id, m.position
            """
        ).fetchall()
        valid = [
            row for row in rows
            if normalize_topic_title(row["title"]) and row["collection_id"] not in replace
        ]
        target = next((row for row in valid if row["video_id"] == video_id), None)
        if target is None:
            target = next(
                (row for row in valid if normalize_topic_title(row["title"]).casefold() == title.casefold()),
                None,
            )
        if target is None:
            renamed = next(
                (collection_id for collection_id in replace
                 if [row["video_id"] for row in rows if row["collection_id"] == collection_id] == [video_id]),
                None,
            )
            if renamed is not None:
                collection_id = renamed
                connection.execute("UPDATE collections SET title = ? WHERE collection_id = ?", (title, collection_id))
            else:
                collection_id = connection.execute(
                    "INSERT INTO collections (title, thematic) VALUES (?, 1)", (title,),
                ).lastrowid
        else:
            collection_id, title = target["collection_id"], target["title"]
        members = [row for row in rows if row["collection_id"] == collection_id and row["video_id"]]
        video_ids = [row["video_id"] for row in members]
        if video_id not in video_ids:
            position = members[-1]["position"] + 1 if members else 0
            connection.execute(
                "INSERT INTO collection_videos (collection_id, video_id, position) VALUES (?, ?, ?)",
                (collection_id, video_id, position),
            )
            video_ids.append(video_id)
        invalid_ids = {row["collection_id"] for row in rows if not normalize_topic_title(row["title"])}
        connection.executemany(
            "DELETE FROM collection_videos WHERE collection_id = ? AND video_id = ?",
            [(invalid_id, video_id) for invalid_id in invalid_ids.union(replace) if invalid_id != collection_id],
        )
        connection.executemany(
            """
            DELETE FROM collections WHERE collection_id = ? AND thematic = 1
                AND NOT EXISTS (SELECT 1 FROM collection_videos WHERE collection_id = collections.collection_id)
            """,
            [(replaced_id,) for replaced_id in replace],
        )
        return VideoCollection(collection_id=collection_id, title=title, video_ids=video_ids, thematic=True)

    def save_summary(self, video_id: str, content: str) -> None:
        with self._connect() as connection:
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
            connection.execute("UPDATE videos SET summary_status = 'ready' WHERE video_id = ?", (video_id,))

    def set_summary_status(self, video_id: str, status: SummaryStatus) -> None:
        with self._connect() as connection:
            connection.execute("UPDATE videos SET summary_status = ? WHERE video_id = ?", (status, video_id))

    def pending_summary(self) -> VideoMeta | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM videos WHERE status = 'indexed' AND summary_status = 'pending'
                ORDER BY updated_at, rowid LIMIT 1
                """
            ).fetchone()
        return self._row_to_video(row) if row else None

    def list_frames(self, video_id: str) -> list[KeyFrame]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM frames WHERE video_id = ? ORDER BY seconds, frame_id", (video_id,),
            ).fetchall()
        return [KeyFrame.model_validate_json(row["payload"]) for row in rows]

    def get_frame(self, video_id: str, frame_id: str) -> KeyFrame | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM frames WHERE video_id = ? AND frame_id = ?", (video_id, frame_id),
            ).fetchone()
        return KeyFrame.model_validate_json(row["payload"]) if row else None

    def replace_frames(self, video_id: str, frames: Sequence[KeyFrame]) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
            connection.executemany(
                "INSERT INTO frames (video_id, frame_id, seconds, payload) VALUES (?, ?, ?, ?)",
                [(video_id, frame.frame_id, frame.seconds, frame.model_dump_json()) for frame in frames],
            )

    def clear_summary(self, video_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM summaries WHERE video_id = ?", (video_id,))
            connection.execute("UPDATE videos SET summary_status = 'idle' WHERE video_id = ?", (video_id,))

    def get_summary(self, video_id: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT content FROM summaries WHERE video_id = ? AND focus = ?",
                (video_id, ""),
            ).fetchone()
        return str(row["content"]) if row else None

    def delete_video(self, video_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM summaries WHERE video_id = ?", (video_id,))
            connection.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    duration_seconds REAL,
                    language TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(videos)")}
            for name, definition in (
                ("requested_language", "TEXT"),
                ("profile", "TEXT NOT NULL DEFAULT 'draft'"),
                ("error", "TEXT"),
                ("youtube_id", "TEXT"),
                ("allow_audio_download", "INTEGER NOT NULL DEFAULT 0"),
                ("visual_error", "TEXT"),
                ("processing_revision", "INTEGER NOT NULL DEFAULT 0"),
                ("summary_status", "TEXT NOT NULL DEFAULT 'idle'"),
            ):
                if name not in columns:
                    connection.execute(f"ALTER TABLE videos ADD COLUMN {name} {definition}")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    video_id TEXT NOT NULL REFERENCES videos ON DELETE CASCADE,
                    frame_id TEXT NOT NULL,
                    seconds REAL NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (video_id, frame_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS collections (
                    collection_id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    thematic INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            collection_columns = {row["name"] for row in connection.execute("PRAGMA table_info(collections)")}
            if "thematic" not in collection_columns:
                connection.execute("ALTER TABLE collections ADD COLUMN thematic INTEGER NOT NULL DEFAULT 0")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS collection_videos (
                    collection_id INTEGER NOT NULL REFERENCES collections ON DELETE CASCADE,
                    video_id TEXT NOT NULL REFERENCES videos ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    PRIMARY KEY (collection_id, video_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    video_id TEXT NOT NULL,
                    focus TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (video_id, focus)
                )
                """
            )
            if "summary_status" not in columns:
                connection.execute(
                    """
                    UPDATE videos SET summary_status = 'ready'
                    WHERE EXISTS (SELECT 1 FROM summaries WHERE summaries.video_id = videos.video_id AND focus = '')
                    """
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS library_chats (
                    chat_id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    import_key TEXT UNIQUE,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            chat_columns = {row["name"] for row in connection.execute("PRAGMA table_info(library_chats)")}
            if "deleted" not in chat_columns:
                connection.execute(
                    "ALTER TABLE library_chats ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS library_chat_turns (
                    turn_id INTEGER PRIMARY KEY,
                    chat_id INTEGER NOT NULL REFERENCES library_chats ON DELETE CASCADE,
                    request_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    UNIQUE (chat_id, request_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS video_chats (
                    chat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL REFERENCES videos ON DELETE CASCADE,
                    profile TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 0,
                    imported INTEGER NOT NULL DEFAULT 0,
                    UNIQUE (video_id, profile)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS video_chat_turns (
                    turn_id INTEGER PRIMARY KEY,
                    chat_id INTEGER NOT NULL REFERENCES video_chats ON DELETE CASCADE,
                    request_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    imported INTEGER NOT NULL DEFAULT 0,
                    UNIQUE (chat_id, request_id)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS video_chat_turn_order "
                "ON video_chat_turns (chat_id, imported, turn_id DESC)"
            )

    def _row_to_video(self, row: sqlite3.Row) -> VideoMeta:
        return VideoMeta.model_validate(dict(row))
