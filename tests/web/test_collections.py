from video_rag.config import settings
from video_rag.pipeline import VideoRAGPipeline
from video_rag.schemas import Chunk, VideoMeta
from video_rag.web import dependencies


def test_library_chat_reads_saved_collections_and_switches_subjects(library, monkeypatch):
    client, service = library
    records = [
        ("code", "Изучение C# для начинающих", "Метод позволяет читать строку."),
        ("physics", "Демонстрация падения", "Тела падают с одинаковым ускорением."),
    ]
    for video_id, name, _ in records:
        service.repository.upsert_video(
            VideoMeta(
                video_id=video_id,
                source_path="",
                title=name,
                status="new",
            )
        )
    code = service.repository.collections.save_collection("Основы C", ["code"])
    physics = service.repository.collections.save_collection("Симуляции", ["physics"])
    service.repository.collections.save_collection("Избранное", [])

    class CatalogModel:
        def generate(self, messages, **kwargs):
            system, prompt = (item["content"] for item in messages)
            if "Определи действие" in system:
                question = prompt.rsplit("Текущая реплика: ", 1)[1]
                assert "Основы C (1 видео) — Изучение C# для начинающих" in prompt
                assert "Симуляции" in prompt and "Избранное" in prompt
                if question.startswith("Есть ли"):
                    return f'{{"action":"browse_collections","collections":[{code.collection_id}]}}'
                if question.startswith("Что входит"):
                    assert "Подходящие подборки." in prompt and "**Основы C**" in prompt
                    return (
                        f'{{"action":"browse_collections","collections":[{code.collection_id}],'
                        '"follow_up":true,"include_members":true}'
                    )
                if question.startswith("Покажи все"):
                    return '{"action":"browse_collections","list_all":true}'
                if question.startswith("Теперь в подборке"):
                    return f'{{"action":"answer","collections":[{physics.collection_id}]}}'
                if question.startswith("А какой"):
                    return '{"action":"answer","videos":[1],"follow_up":true}'
                return '{"action":"answer","videos":[1]}'

            context = prompt.rsplit("Контекст:\n", 1)[1]
            assert "История диалога" in prompt
            if "теперь про C#" in context:
                assert "Демонстрация падения" in prompt
                assert "Демонстрация падения" not in context
                return "Изучение C# для начинающих [S1]."
            assert "Тела падают с одинаковым ускорением." in context
            assert "Изучение C#" not in context
            if "А какой" in context:
                assert "Говорится о падении" in prompt
            else:
                assert "Основы C" in prompt
            return "Говорится о падении [S1]."

    pipeline = VideoRAGPipeline(library=service, llm=CatalogModel())
    queries = []
    original_retrieve = pipeline.retriever.retrieve_scope

    def retrieve(query, video_ids, **options):
        queries.append((query, list(video_ids)))
        return original_retrieve(query, video_ids, **options)

    monkeypatch.setattr(pipeline.retriever, "retrieve_scope", retrieve)
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    thread = client.post(
        "/api/library/chats",
        json={
            "scope": {"collection_id": physics.collection_id},
            "title": "Симуляции",
        },
    ).json()

    def ask(index, question):
        response = client.post(
            f"/api/library/chats/{thread['chat_id']}/turns",
            json={
                "request_id": f"{index:032x}",
                "question": question,
            },
        )
        assert response.status_code == 200, response.text
        return response.json()["answer"]

    relevant = ask(1, "Есть ли у нас подборки по программированию?")
    assert "Основы C" in relevant["answer_text"] and "Симуляции" not in relevant["answer_text"]
    members = ask(2, "Что входит в эту подборку?")
    assert "Изучение C# для начинающих" in members["answer_text"]
    all_collections = ask(3, "Покажи все подборки")
    assert all(
        name in all_collections["answer_text"] for name in ("Основы C", "Симуляции", "Избранное")
    )

    for video_id, name, transcript in records:
        service.repository.upsert_video(
            VideoMeta(
                video_id=video_id,
                source_path="",
                title=name,
                status="indexed",
            )
        )
        service.retriever.index_chunks(
            [
                Chunk(
                    chunk_id=video_id,
                    video_id=video_id,
                    start=1.0,
                    end=3.0,
                    text=transcript,
                )
            ]
        )
    physics_question = "Теперь в подборке «Симуляции», где показано падение?"
    physics_answer = ask(4, physics_question)
    assert physics_answer["sources"][0]["video_id"] == "physics"
    assert queries[-1] == (physics_question, ["physics"])
    follow_up = ask(5, "А какой момент в этом видео?")
    assert follow_up["sources"][0]["video_id"] == "physics"
    assert "Говорится о падении" in queries[-1][0]
    code_question = "А теперь про C#, где показан этот метод? Я спрашиваю теперь про C#."
    code_answer = ask(6, code_question)
    assert code_answer["sources"][0]["video_id"] == "code"
    assert queries[-1] == (code_question, ["code"])


def test_thematic_group_uses_summary_and_can_assign_automatically(
    library, map_payload, monkeypatch
):
    client, service = library
    names = ("Мост.mp4", "Объезд.mp4")
    calls = []

    def determine_topic(messages, temperature, max_tokens, reasoning_effort):
        assert reasoning_effort == "none"
        calls.append(messages[-1]["content"])
        return "Маршруты" if len(calls) == 1 else "маршруты"

    monkeypatch.setattr(service.enrichment.topic_model, "generate", determine_topic)
    items = client.post(
        "/api/videos/batch", files=[("files", (name, map_payload)) for name in names]
    ).json()
    first, second = [item["video_id"] for item in items]
    assert service.process_next_job()
    assert client.post(f"/api/videos/{first}/summary").status_code == 200
    group = client.post(f"/api/videos/{first}/topic").json()
    assert "Trasa prowadzi przez most." in calls[0] and "Маршрут идёт через мост." in calls[0]
    assert group["thematic"] and group["video_ids"] == [first]
    assert client.post(f"/api/videos/{first}/topic").json() == group
    assert len(calls) == 1
    monkeypatch.setattr(settings, "auto_topic_collections", True)
    assert service.process_next_job()
    assert "Существующие темы: Маршруты" in calls[1]
    [updated] = client.get("/api/collections").json()
    assert updated["collection_id"] == group["collection_id"]
    assert updated["title"] == "Маршруты" and updated["video_ids"] == [first, second]


def test_thematic_group_replaces_a_copied_title(library, map_payload, monkeypatch):
    client, service = library
    title = "Зритель придумал необычный маршрут.mp4"
    [item] = client.post("/api/videos/batch", files=[("files", (title, map_payload))]).json()
    assert service.process_next_job()
    video_id = item["video_id"]
    copied = service.repository.collections.assign_topic(video_id, title.removesuffix(".mp4"))
    monkeypatch.setattr(
        service.enrichment.topic_model, "generate", lambda *args, **kwargs: "**None**"
    )
    assert client.post(f"/api/videos/{video_id}/topic").status_code == 400
    assert client.get("/api/collections").json() == [copied.model_dump()]
    replies = iter([title.removesuffix(".mp4"), "Городские маршруты"])
    monkeypatch.setattr(
        service.enrichment.topic_model, "generate", lambda *args, **kwargs: next(replies)
    )
    topic = client.post(f"/api/videos/{video_id}/topic").json()
    assert topic["title"] == "Городские маршруты"
    assert topic["collection_id"] == copied.collection_id
    rejected = client.put(
        f"/api/collections/{topic['collection_id']}", json={"title": "NULL", "video_ids": []}
    )
    assert rejected.status_code == 422
    assert client.get("/api/collections").json() == [topic]
