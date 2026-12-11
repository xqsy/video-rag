from sqlite3 import Connection


def initialize_schema(connection: Connection) -> None:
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
    collection_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(collections)")
    }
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
            WHERE EXISTS (
                SELECT 1 FROM summaries WHERE summaries.video_id = videos.video_id AND focus = ''
            )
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
