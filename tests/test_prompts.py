from video_rag.generation.prompts import (
    build_answer_messages,
    build_retrieval_query,
    infer_response_language,
    limit_history,
    normalize_answer_text,
)


def test_limit_history_keeps_last_turns() -> None:
    history = [
        ("q1", "a1"),
        ("q2", "a2"),
        ("q3", "a3"),
    ]
    assert limit_history(history, 2) == [("q2", "a2"), ("q3", "a3")]


def test_build_retrieval_query_returns_plain_question_without_history() -> None:
    assert build_retrieval_query("Когда обсуждали бюджет?") == "Когда обсуждали бюджет?"


def test_infer_response_language_uses_question_language() -> None:
    assert infer_response_language("О чем это видео?") == "русском"
    assert infer_response_language("What is this video about?") == "английском"


def test_build_answer_messages_binds_language_to_question_not_context() -> None:
    messages = build_answer_messages(
        question="О чем это видео?",
        context="The video is about AI assistants and automation.",
    )

    assert "Язык ответа определяется только языком вопроса пользователя" in messages[0]["content"]
    assert "полностью на русском языке" in messages[0]["content"]
    assert "переведи содержание ответа на русском язык" in messages[-1]["content"]


def test_normalize_answer_text_cleans_common_english_leakage_for_russian_question() -> None:
    normalized = normalize_answer_text(
        "O mention UncleFrank произносится в fragment#1 и repeats in the same section around [04:55].",
        question="когда в видео говорят о дяде френке",
    )

    assert "mention" not in normalized.lower()
    assert "fragment#1" not in normalized.lower()
    assert "repeats" not in normalized.lower()
    assert "around" not in normalized.lower()
    assert "упоминание UncleFrank" in normalized
    assert "фрагменте #1" in normalized
