import sqlite3
from pathlib import Path

from video_rag.schemas import VideoMeta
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

    manual = repository.save_collection("None", ["design", "claw"])
    invalid = repository.save_collection("None", ["design", "claw"])
    empty = repository.save_collection("null", [])
    assigned = repository.assign_topic("claw", "ИИ и автоматизация")
    with sqlite3.connect(db_path) as connection:
        connection.executemany(
            "UPDATE collections SET thematic = 1 WHERE collection_id = ?",
            [(invalid.collection_id,), (empty.collection_id,)],
        )

    repository.repair_invalid_topics()
    result = repository.list_collections()
    repository.repair_invalid_topics()
    assert repository.list_collections() == result
    assert [group for group in result if not group.thematic] == [manual]
    assert {group.title: group.video_ids for group in result if group.thematic} == {
        "ИИ и автоматизация": ["claw"],
        "Оригинальность в дизайне": ["design"],
    }
    assert next(group for group in result if group.title == assigned.title) == assigned
