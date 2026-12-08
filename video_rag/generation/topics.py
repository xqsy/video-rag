from collections.abc import Sequence
from math import ceil

from video_rag.generation.llm import OpenRouterLLM
from video_rag.ingest.asr import TranscriptionResult


def classify_topic(
    llm: OpenRouterLLM,
    title: str,
    transcript: TranscriptionResult,
    summary: str | None,
    existing: Sequence[str],
) -> str:
    stride = max(1, ceil(len(transcript.segments) / 24))
    sample = "\n".join(segment.text[:260] for segment in transcript.segments[::stride])
    prompt = [
        {
            "role": "system",
            "content": (
                "Определи устойчивую основную тему видеозаписи для её группировки в библиотеке. "
                "Если подходит существующая тема, выбери её. Иначе кратко назови новую. "
                "Верни только одно название на русском, без пояснений, нумерации или Markdown."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Существующие темы: {', '.join(existing) or 'пока нет'}\n"
                f"Название видео: {title}\nРеплики: {sample}\n"
                f"Конспект: {(summary or 'нет')[:2400]}"
            ),
        },
    ]
    response = llm.generate(prompt, temperature=0.1, max_tokens=60)
    lines = response.strip().splitlines()
    topic = lines[0].strip(' #-*`"«».') if lines else ""
    if not topic or len(topic) > 160:
        raise ValueError("Модель не предложила подходящее название темы.")
    return topic
