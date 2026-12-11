import sqlite3
from pathlib import Path

import pytest

from video_rag.schemas import Answer, LibraryChatScope, LibraryChatTurn, VideoMeta
from video_rag.storage.sqlite import VideoLibraryRepository


def test_video_library_repository_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "library.db"
    repository = VideoLibraryRepository(db_path)
    video = VideoMeta(
        video_id="demo-video",
        source_path="data/videos/demo.mp4",
        title="Demo video",
        duration_seconds=123.4,
        language="ru",
        status="indexed",
    )

    repository.upsert_video(video)
    loaded = repository.get_video("demo-video")

    assert loaded is not None
    assert loaded.video_id == video.video_id
    assert loaded.status == "indexed"
    assert repository.list_videos()[0].title == "Demo video"


def test_video_library_repository_persists_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "library.db"
    repository = VideoLibraryRepository(db_path)
    repository.upsert_video(
        VideoMeta(
            video_id="demo-video",
            source_path="data/videos/demo.mp4",
            title="Demo video",
            status="indexed",
        )
    )

    repository.save_summary("demo-video", "## Тезисы\n- Общий конспект")

    assert repository.get_summary("demo-video") == "## Тезисы\n- Общий конспект"

    repository.delete_video("demo-video")

    assert repository.get_summary("demo-video") is None


def test_invalid_thematic_group_is_split_without_changing_manual_collections(tmp_path: Path) -> None:
    db_path = tmp_path / "library.db"
    repository = VideoLibraryRepository(db_path)
    for video_id, title in (("design", "Оригинальность в дизайне.mp4"), ("claw", "ИИ-агенты.mp4")):
        repository.upsert_video(VideoMeta(video_id=video_id, source_path=title, title=title))

    manual = repository.collections.save_collection("None", ["design", "claw"])
    invalid = repository.collections.save_collection("None", ["design", "claw"])
    empty = repository.collections.save_collection("null", [])
    assigned = repository.collections.assign_topic("claw", "ИИ и автоматизация")
    with sqlite3.connect(db_path) as connection:
        connection.executemany(
            "UPDATE collections SET thematic = 1 WHERE collection_id = ?",
            [(invalid.collection_id,), (empty.collection_id,)],
        )

    repository.collections.repair_invalid_topics()
    result = repository.collections.list_collections()
    repository.collections.repair_invalid_topics()
    assert repository.collections.list_collections() == result
    assert [group for group in result if not group.thematic] == [manual]
    assert {group.title: group.video_ids for group in result if group.thematic} == {
        "ИИ и автоматизация": ["claw"],
        "Оригинальность в дизайне": ["design"],
    }
    assert next(group for group in result if group.title == assigned.title) == assigned


def test_chat_collection_and_turn_are_saved_in_one_transaction(tmp_path: Path) -> None:
    repository = VideoLibraryRepository(tmp_path / "library.db")
    chat = repository.library_chats.create_library_chat("Маршруты", LibraryChatScope())
    question = "Собери подборку"
    turn = LibraryChatTurn(
        question=question,
        answer=Answer(video_id="", question=question, answer_text="Подготовил подборку."),
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.library_chats.append_library_chat_turn(
            chat.chat_id, "request", turn, "Подборка", ["missing"],
        )

    assert repository.collections.list_collections() == []
    assert repository.library_chats.get_library_chat(chat.chat_id).turns == []

    repository.upsert_video(VideoMeta(video_id="ready", source_path="ready.mp4", title="Маршрут"))
    saved = repository.library_chats.append_library_chat_turn(
        chat.chat_id, "request", turn, "Подборка", ["ready"],
    )
    assert repository.collections.list_collections() == [saved.collection]
    assert repository.library_chats.get_library_chat(chat.chat_id).turns == [saved]
