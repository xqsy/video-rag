from video_rag.schemas import Answer


def library_answer(question: str, text: str) -> Answer:
    return Answer(video_id="", question=question, answer_text=text)
