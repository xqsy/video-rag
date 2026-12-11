from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from video_rag.config import settings
from video_rag.library_chat import CollectionDraft, LibraryChatAssistant
from video_rag.pipeline import VideoRAGPipeline
from video_rag.schemas import Answer, Chunk, VideoMeta
from video_rag.storage.sqlite import VideoLibraryRepository
from video_rag.web import dependencies


def test_library_chat_persists_topics_sources_and_actions(library, monkeypatch):
    client, service = library
    names = {"north": "Северный маршрут", "south": "Южный маршрут"}
    for video_id, name in names.items():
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
                    text="Пешеходный маршрут через мост.",
                )
            ]
        )
    service.repository.save_summary(
        "north",
        (
            "## Тезисы\n\n- Пешеходный маршрут.\n\n## Решения\n\n- Использовать мост."
            "\n\n## Таймлайн\n\n- [00:01-00:03] Переход через мост."
        ),
    )
    calls = []
    long_reply = (
        "Обсудили дорожные знаки.\n"
        + "У моста есть указатель на пешеходный переход. " * 100
        + "\nВстречаемся у западного входа."
    )

    class ChatModel:
        def generate(self, messages, **kwargs):
            system, prompt = (item["content"] for item in messages)
            calls.append(prompt)
            if "Определи действие" in system:
                question = prompt.rsplit("Текущая реплика: ", 1)[1]
                if question.startswith("Покажи таймлайн"):
                    assert "1. Северный маршрут" in prompt
                    return '{"action":"summary","videos":[1],"sections":["timeline"]}'
                if question.startswith("Покажи тезисы"):
                    return '{"action":"summary","videos":[1],"sections":["points","decisions"]}'
                if question.startswith("Пришли полный"):
                    return '{"action":"summary","videos":[1]}'
                if question.startswith("О чём мы говорили"):
                    return '{"action":"video_chat","videos":[1]}'
                if question.startswith("Учти переписку"):
                    return (
                        '{"action":"answer","videos":[1],"use_video_chat":true,'
                        '"query":"пешеходный маршрут через мост"}'
                    )
                if question.startswith("Создай подборку"):
                    return '{"action":"create_collection","query":"пешеходный маршрут через мост","title":"Мосты"}'
                if question.startswith("Предложи подборку"):
                    return '{"action":"propose_collection","videos":[1],"title":"Черновик"}'
                return '{"action":"answer","query":"маршрут через мост"}'
            if "подбери видео для подборки" in system:
                assert "Пешеходный маршрут через мост." in prompt
                return '{"videos":[1,2,900]}'
            if (
                "предыдущем обсуждении" in system
                or "Переписка по видео, на которую ссылается пользователь" in prompt
            ):
                assert long_reply in prompt
                assert "Этот контекст из другого чата" not in prompt
                return (
                    "В чате по видео «Северный маршрут» договорились встретиться у западного входа."
                )
            assert "Северный маршрут" in prompt and "Южный маршрут" in prompt
            assert kwargs["max_tokens"] == settings.library_chat_answer_max_tokens
            label = prompt.split("Видео «Северный маршрут»\n", 1)[1].split("]", 1)[0]
            return f"В видео «Северный маршрут» показан переход через мост {label}]."

    pipeline = VideoRAGPipeline(library=service, llm=ChatModel())
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    profile = "a" * 32
    headers = {"X-Video-Chat-Profile": profile}
    for video_id, reply in (("north", long_reply), ("south", "Этот контекст из другого чата")):
        question = "Что обсудили?"
        imported = client.post(
            f"/api/videos/{video_id}/chat/import",
            headers=headers,
            json={
                "turns": [
                    {
                        "question": question,
                        "answer": {
                            "video_id": video_id,
                            "question": question,
                            "answer_text": reply,
                        },
                    }
                ],
            },
        )
        assert imported.status_code == 204, imported.text

    history_reads = []
    get_turns = service.repository.video_chats.get_video_chat_turns

    def read_history(video_id, chat_profile, limit=-1):
        history_reads.append((video_id, chat_profile, limit))
        return get_turns(video_id, chat_profile, limit)

    monkeypatch.setattr(service.repository.video_chats, "get_video_chat_turns", read_history)
    thread = client.post("/api/library/chats", json={"scope": {"video_ids": ["north"]}}).json()
    second_thread = client.post("/api/library/chats", json={"title": "Другая тема"}).json()
    url = f"/api/library/chats/{thread['chat_id']}"

    def ask(index, question):
        response = client.post(
            f"{url}/turns",
            headers=headers,
            json={
                "request_id": f"{index:032x}",
                "question": question,
            },
        )
        assert response.status_code == 200, response.text
        return response.json()

    result = ask(1, "Сравни видео про маршруты")
    assert result["answer"]["sources"][0]["seconds"] == 1
    assert result["answer"]["sources"][0]["video_id"] == "north"
    assert "[[S1]]" in result["answer"]["cited_text"]
    assert client.get(url).json()["chat"]["title"] == "Сравни видео про маршруты"
    assert history_reads == []

    assert (
        client.patch(
            url, json={"scope": {"video_ids": ["north"]}, "title": "Мои маршруты"}
        ).status_code
        == 200
    )
    summary = ask(2, "Покажи таймлайн Северного маршрута")["answer"]
    assert "## Таймлайн" in summary["answer_text"]
    assert "## Тезисы" not in summary["answer_text"]
    assert summary["cited_text"].endswith("[[S1|00:01-00:03]] Переход через мост.")
    assert summary["sources"][0]["video_id"] == "north"
    sections = ask(6, "Покажи тезисы и решения Северного маршрута")["answer"]["answer_text"]
    assert "## Тезисы" in sections and "## Решения" in sections and "## Таймлайн" not in sections
    full_summary = ask(7, "Пришли полный конспект Северного маршрута")["answer"]["answer_text"]
    assert (
        "## Тезисы" in full_summary
        and "## Решения" in full_summary
        and "## Таймлайн" in full_summary
    )
    history_question = "О чём мы говорили в чате Северного маршрута?"
    context = ask(3, history_question)["answer"]
    assert context["video_id"] == "north"
    assert "у западного входа" in context["answer_text"]

    content_question = "Учти переписку Северного маршрута и скажи, куда идти."
    content = ask(8, content_question)["answer"]
    assert "у западного входа" in content["answer_text"]
    assert history_reads == [("north", profile, 20)] * 2

    proposal = ask(4, "Предложи подборку Северного маршрута")
    assert proposal["collection"] is None
    assert client.get("/api/collections").json() == []
    assert client.patch(url, json={"scope": {}}).status_code == 200
    created = ask(5, "Создай подборку «Мосты»")
    assert set(created["collection"]["video_ids"]) == set(names)
    before_retry = len(calls)
    assert ask(5, "Создай подборку «Мосты»") == created
    assert len(calls) == before_retry
    assert client.get("/api/collections").json() == [created["collection"]]

    reopened = VideoLibraryRepository(settings.sqlite_path)
    persisted = reopened.library_chats.get_library_chat(thread["chat_id"])
    assert persisted.chat.title == "Мои маршруты"
    assert len(persisted.turns) == 8
    assert reopened.library_chats.get_library_chat(second_thread["chat_id"]).turns == []


def test_video_chat_import_save_retry_and_clear(library, monkeypatch):
    client, service = library
    video_id = "north"
    service.repository.upsert_video(
        VideoMeta(
            video_id=video_id,
            source_path="",
            title="Северный маршрут",
            status="indexed",
        )
    )
    profile = "a" * 32
    headers = {"X-Video-Chat-Profile": profile}
    url = f"/api/videos/{video_id}/chat"
    previous_question = "Где встречаемся?"
    previous_answer = "У западного входа."
    old_history = {
        "turns": [
            {
                "question": previous_question,
                "answer": {
                    "video_id": video_id,
                    "question": previous_question,
                    "answer_text": previous_answer,
                },
            }
        ]
    }
    assert client.post(f"{url}/import", headers=headers, json=old_history).status_code == 204
    assert client.post(f"{url}/import", headers=headers, json=old_history).status_code == 204
    assert client.get(url, headers=headers).json() == [
        {
            "question": previous_question,
            "answer": {
                **old_history["turns"][0]["answer"],
                "citations": [],
                "frames": [],
                "sources": [],
                "cited_text": None,
            },
        },
    ]
    assert client.get(url, headers={"X-Video-Chat-Profile": "b" * 32}).json() == []
    assert client.get(url).status_code == 422

    calls = []
    started = Event()
    release = Event()

    def answer(question, selected_video, history, *, previous_frames):
        assert selected_video == video_id
        assert not previous_frames
        calls.append(history)
        if question == "Когда?":
            started.set()
            assert release.wait(5)
        return Answer(video_id=video_id, question=question, answer_text="В полдень.")

    monkeypatch.setattr(dependencies, "get_pipeline", lambda: SimpleNamespace(answer=answer))
    payload = {"question": "Во сколько?", "request_id": "1" * 32}
    saved = client.post(f"{url}/turns", headers=headers, json=payload)
    assert saved.status_code == 200, saved.text
    assert client.post(f"{url}/turns", headers=headers, json=payload).json() == saved.json()
    assert calls == [[(previous_question, previous_answer)]]
    reopened = VideoLibraryRepository(settings.sqlite_path)
    assert (
        reopened.video_chats.get_video_chat_turns(video_id, profile)[-1].answer.answer_text
        == "В полдень."
    )

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(
            client.post,
            f"{url}/turns",
            headers=headers,
            json={"question": "Когда?", "request_id": "2" * 32},
        )
        try:
            assert started.wait(5)
            assert client.delete(url, headers=headers).status_code == 204
        finally:
            release.set()
        assert pending.result(timeout=5).status_code == 409
    assert client.post(f"{url}/import", headers=headers, json=old_history).status_code == 204
    assert client.get(url, headers=headers).json() == []


@pytest.mark.parametrize("library_chat", [True, False])
def test_chat_follow_up_resends_the_previously_attached_frame(library, monkeypatch, library_chat):
    client, service = library
    video_id = "dota"
    for key in ("decoy", video_id):
        service.repository.upsert_video(
            VideoMeta(video_id=key, source_path="", title=key, status="indexed")
        )
    frame_dir = settings.frames_dir / video_id
    frames = []
    for seconds in (882, 902):
        frame_id = f"chat-{seconds * 1000:012d}"
        path = frame_dir / f"{frame_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(str(seconds), "ascii"))
        frames.append({"video_id": video_id, "frame_id": frame_id, "seconds": seconds})

    previous_question = "Какие предметы были у Shadow Fiend в конце игры?"
    previous_answer = "Инвентарь неразборчив."
    payload = {
        "turns": [
            {
                "question": previous_question,
                "answer": {
                    "video_id": video_id,
                    "question": previous_question,
                    "answer_text": previous_answer,
                    "frames": frames,
                },
            }
        ]
    }
    headers = {"X-Video-Chat-Profile": "a" * 32}
    if library_chat:
        imported = client.post("/api/library/chats/import", json={**payload, "import_key": "old"})
        assert imported.status_code == 200, imported.text
        url = f"/api/library/chats/{imported.json()['chat_id']}"
    else:
        url = f"/api/videos/{video_id}/chat"
        imported = client.post(f"{url}/import", headers=headers, json=payload)
        assert imported.status_code == 204, imported.text

    class VisionModel:
        def generate(self, messages, **kwargs):
            content = messages[-1]["content"]
            if "Определи действие" in messages[0]["content"]:
                assert "Приложенные кадры: [14:42]" in content
                return '{"action":"answer"}'
            assert isinstance(content, list)
            assert previous_question in content[0]["text"]
            assert previous_answer in content[0]["text"]
            assert "Кадр [14:42]" in content[1]["text"]
            assert content[2:] == [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64encode(b'882').decode()}"},
                }
            ]
            return "Предмет виден на кадре."

    pipeline = VideoRAGPipeline(library=service, llm=VisionModel())
    monkeypatch.setattr(dependencies, "get_pipeline", lambda: pipeline)
    for index, question in enumerate(
        (
            "По отправленному тобой кадру с 14:42 я понимаю что там за предметы, "
            "но ты их не можешь разобрать?",
            "А что ещё видно на этом кадре?",
        ),
        1,
    ):
        response = client.post(
            f"{url}/turns",
            headers=headers,
            json={"request_id": f"{index:032x}", "question": question},
        )
        assert response.status_code == 200, response.text
        answer = response.json()["answer"]
        assert answer["frames"] == frames[:1]
        assert answer["answer_text"] == "Предмет виден на кадре."


def test_grouped_chat_import_keeps_original_turns_on_retry(library):
    client, service = library
    payload = {
        "title": "Старый чат",
        "scope": {"video_ids": ["north"]},
        "import_key": "browser:selection:north",
        "turns": [
            {
                "question": "Что было в начале?",
                "answer": {
                    "video_id": "",
                    "question": "Что было в начале?",
                    "answer_text": "Вступление.",
                },
            }
        ],
    }
    original = client.post("/api/library/chats/import", json=payload).json()
    assert client.post("/api/library/chats/import", json=payload).json() == original
    assert client.get("/api/library/chats").json() == [original]
    detail = client.get(f"/api/library/chats/{original['chat_id']}").json()
    assert [turn["answer"]["answer_text"] for turn in detail["turns"]] == ["Вступление."]

    chat_id = original["chat_id"]
    url = f"/api/library/chats/{chat_id}"
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert client.patch(url, json={"title": "Старый чат"}).status_code == 404
    assert client.get("/api/library/chats").json() == []
    assert service.repository.library_chats.get_library_chat_turn(chat_id, "import-0") is None
    assert client.post("/api/library/chats/import", json=payload).status_code == 410
    assert client.post("/api/library/chats", json={}).json()["chat_id"] > chat_id


def test_deleted_library_chat_rejects_an_answer_already_in_progress(library, monkeypatch):
    client, service = library
    service.repository.upsert_video(
        VideoMeta(
            video_id="north",
            source_path="",
            title="Северный маршрут",
            status="indexed",
        )
    )
    chat_id = client.post("/api/library/chats", json={}).json()["chat_id"]
    url = f"/api/library/chats/{chat_id}"
    started = Event()
    release = Event()

    def respond(_assistant, question, *_args, **_kwargs):
        started.set()
        assert release.wait(5)
        return (
            Answer(video_id="", question=question, answer_text="Подборка готова."),
            CollectionDraft(title="Маршруты", video_ids=["north"]),
        )

    monkeypatch.setattr(LibraryChatAssistant, "respond", respond)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(
            client.post,
            f"{url}/turns",
            json={
                "request_id": "1" * 32,
                "question": "Создай подборку маршрутов.",
            },
        )
        try:
            assert started.wait(5)
            assert client.delete(url).status_code == 204
        finally:
            release.set()
        assert pending.result(5).status_code == 404
    assert client.get("/api/collections").json() == []
