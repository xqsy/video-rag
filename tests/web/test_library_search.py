from video_rag.pipeline import VideoRAGPipeline
from video_rag.web import dependencies


def test_search_library_and_saved_scope(library, wav_payload):
    client, service = library
    videos = client.post(
        "/api/videos/batch",
        files=[
            ("files", (name, wav_payload))
            for name in ("Север.wav", "Юг.wav", "Центр.wav", "Очередь.wav")
        ],
    ).json()
    for _ in range(3):
        assert service.process_next_job()
    first, second, third, queued = [video["video_id"] for video in videos]
    query = {"question": "Где говорили о маршруте через мост?"}
    global_hits = client.post("/api/library/search", json=query).json()
    assert {hit["video_id"] for hit in global_hits} == {first, second, third}
    assert {hit["title"] for hit in global_hits} == {"Север.wav", "Юг.wav", "Центр.wav"}
    assert all(hit["seconds"] == 1 for hit in global_hits)
    collection = client.post(
        "/api/collections",
        json={
            "title": "Два маршрута",
            "video_ids": [first, second, queued],
        },
    ).json()
    selection = client.post(
        "/api/library/search",
        json={
            **query,
            "collection_id": collection["collection_id"],
        },
    ).json()
    assert {hit["video_id"] for hit in selection} == {first, second}
    assert client.post("/api/library/search", json={**query, "video_ids": []}).json() == []


def test_compare_each_selected_video_and_validate_source_labels(library, wav_payload, monkeypatch):
    client, service = library
    names = ("Мост.wav", "Тоннель.wav", "Третий.wav")
    videos = client.post(
        "/api/videos/batch", files=[("files", (name, wav_payload)) for name in names]
    ).json()
    first, second, third = [item["video_id"] for item in videos]
    for text in (
        "В первом ролике путь через мост.",
        "Во втором ролике путь через тоннель.",
        "Запасной маршрут.",
    ):
        service.transcriber.text = text
        assert service.process_next_job()

    class ComparisonLLM:
        def generate(self, messages, temperature=0.2, max_tokens=1200, *, reasoning_effort=None):
            context = messages[-1]["content"]
            assert "Третий.wav" not in context and "Запасной маршрут." not in context
            assert "Мост.wav" in context and "Тоннель.wav" in context
            assert "путь через мост" in context and "путь через тоннель" in context
            if "ограничение высоты" in context:
                assert reasoning_effort == "low"
                return (
                    "У моста есть сведения о маршруте [S1]. "
                    "Для тоннеля ограничение высоты не указано."
                )
            assert reasoning_effort == "high"
            return "Во втором ролике путь через тоннель [S2], в первом через мост [S1]. [S999]"

    pipeline = VideoRAGPipeline(llm=ComparisonLLM(), library=service)
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    ids = [first, second]
    response = client.post(
        "/api/chat/answer",
        json={
            "video_ids": ids,
            "question": "Чем отличаются способы проезда?",
        },
    )
    assert response.status_code == 200
    answer = response.json()
    assert answer["answer_text"] == "Во втором ролике путь через тоннель, в первом через мост."
    assert (
        answer["cited_text"]
        == "Во втором ролике путь через тоннель [[S1]], в первом через мост [[S2]]."
    )
    assert [item["video_id"] for item in answer["sources"]] == [second, first]
    assert [item["seconds"] for item in answer["sources"]] == [1, 1]
    collection = client.post(
        "/api/collections", json={"title": "Сравнение", "video_ids": ids}
    ).json()
    limited = client.post(
        "/api/chat/answer",
        json={
            "collection_id": collection["collection_id"],
            "question": "Указано ограничение высоты?",
        },
    ).json()
    assert "ограничение высоты не указано" in limited["answer_text"]
    assert [item["video_id"] for item in limited["sources"]] == [first]
    assert "маршруте [[S1]]" in limited["cited_text"]
    assert third not in {item["video_id"] for item in limited["sources"]}
