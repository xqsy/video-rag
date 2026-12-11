from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

from video_rag.generation.topics import normalize_topic_title, topic_from_video_title
from video_rag.schemas import VideoCollection
from video_rag.storage.sqlite_connection import connect


class CollectionRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def list_collections(self) -> list[VideoCollection]:
        with connect(self.db_path) as connection:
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
                    collection_id=row["collection_id"],
                    title=row["title"],
                    thematic=row["thematic"],
                ),
            )
            if row["video_id"] is not None:
                collection.video_ids.append(row["video_id"])
        return list(collections.values())

    def save_collection(
        self,
        title: str,
        video_ids: Sequence[str],
        collection_id: int | None = None,
    ) -> VideoCollection:
        with connect(self.db_path) as connection:
            return save_collection(connection, title, list(dict.fromkeys(video_ids)), collection_id)

    def assign_topic(
        self,
        video_id: str,
        title: str,
        replace: Sequence[int] = (),
    ) -> VideoCollection:
        title = normalize_topic_title(title)
        if not title:
            raise ValueError("Укажите название темы.")
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            return self._assign_topic(connection, video_id, title, replace)

    def repair_invalid_topics(self) -> None:
        with connect(self.db_path) as connection:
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
                    self._assign_topic(
                        connection, row["video_id"], topic_from_video_title(row["video_title"])
                    )
            connection.executemany(
                "DELETE FROM collections WHERE collection_id = ?",
                [(collection_id,) for collection_id in {row["collection_id"] for row in invalid}],
            )

    def _assign_topic(
        self,
        connection: sqlite3.Connection,
        video_id: str,
        title: str,
        replace: Sequence[int] = (),
    ) -> VideoCollection:
        rows = connection.execute(
            """
            SELECT c.collection_id, c.title, m.video_id, m.position
            FROM collections c LEFT JOIN collection_videos m USING (collection_id)
            WHERE c.thematic = 1 ORDER BY c.collection_id, m.position
            """
        ).fetchall()
        valid = [
            row
            for row in rows
            if normalize_topic_title(row["title"]) and row["collection_id"] not in replace
        ]
        target = next((row for row in valid if row["video_id"] == video_id), None)
        if target is None:
            target = next(
                (
                    row
                    for row in valid
                    if normalize_topic_title(row["title"]).casefold() == title.casefold()
                ),
                None,
            )
        if target is None:
            renamed = next(
                (
                    collection_id
                    for collection_id in replace
                    if [row["video_id"] for row in rows if row["collection_id"] == collection_id]
                    == [video_id]
                ),
                None,
            )
            if renamed is not None:
                collection_id = renamed
                connection.execute(
                    "UPDATE collections SET title = ? WHERE collection_id = ?",
                    (title, collection_id),
                )
            else:
                collection_id = connection.execute(
                    "INSERT INTO collections (title, thematic) VALUES (?, 1)",
                    (title,),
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
        invalid_ids = {
            row["collection_id"] for row in rows if not normalize_topic_title(row["title"])
        }
        connection.executemany(
            "DELETE FROM collection_videos WHERE collection_id = ? AND video_id = ?",
            [
                (invalid_id, video_id)
                for invalid_id in invalid_ids.union(replace)
                if invalid_id != collection_id
            ],
        )
        connection.executemany(
            """
            DELETE FROM collections WHERE collection_id = ? AND thematic = 1
                AND NOT EXISTS (SELECT 1 FROM collection_videos WHERE collection_id = collections.collection_id)
            """,
            [(replaced_id,) for replaced_id in replace],
        )
        return VideoCollection(
            collection_id=collection_id, title=title, video_ids=video_ids, thematic=True
        )


def save_collection(
    connection: sqlite3.Connection,
    title: str,
    video_ids: list[str],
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
        connection.execute(
            "DELETE FROM collection_videos WHERE collection_id = ?", (collection_id,)
        )
    connection.executemany(
        "INSERT INTO collection_videos (collection_id, video_id, position) VALUES (?, ?, ?)",
        [(collection_id, video_id, position) for position, video_id in enumerate(video_ids)],
    )
    return VideoCollection(
        collection_id=collection_id,
        title=title,
        video_ids=video_ids,
        thematic=thematic,
    )
