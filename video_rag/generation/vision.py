import re
from base64 import b64encode
from collections.abc import Sequence
from pathlib import Path

from video_rag.generation.citations import parse_timecode
from video_rag.generation.llm import Message
from video_rag.generation.prompts import format_timestamp
from video_rag.schemas import FrameReference, FrameResult

VISUAL_REQUEST = re.compile(
    r"^\[\[(КАДР|СЕРИЯ)(?:\s+((?:\d{2,}:)?\d{2}:\d{2}))?\]\]",
    re.IGNORECASE,
)
SCOPED_VISUAL_REQUEST = re.compile(r"^\[\[(КАДР|СЕРИЯ)((?:\s+S\d+)+)\]\]", re.IGNORECASE)

SCOPED_VISUAL_ROUTING = (
    "\nСначала оцени, можно ли полностью ответить по речи и текстовым описаниям кадров. "
    "Если достаточно текста, дай ответ сразу. Если нужно рассмотреть изображение, начни с "
    "[[КАДР S1]] или [[СЕРИЯ S1]], где S1 обозначает источник, связанный с нужным моментом. "
    "Для сопоставления изображений из двух роликов допустимо указать две метки, например "
    "[[КАДР S1 S4]]. После маркера дай подтверждённую текстом часть ответа, если она есть."
)

VISUAL_ROUTING = (
    "\nСначала оцени, можно ли полностью ответить по речи и другим текстовым сведениям. "
    "Если достаточно текста, дай ответ сразу. Если необходимо рассмотреть изображение, "
    "начни отдельную строку с [[КАДР 00:00]] или [[СЕРИЯ 00:00]], подставив подходящий "
    "таймкод из источников, либо напиши [[КАДР]] или [[СЕРИЯ]], если время неизвестно. "
    "Выбирай СЕРИЯ для последовательности действий, в том числе для уточнения "
    "«что произошло после этого» о показанной сцене. После маркера дай подтверждённую часть ответа."
)


def image_part(path: Path) -> dict:
    data = b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def describe_frame_messages(path: Path) -> list[Message]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Кратко опиши видимые детали изображения по-русски для поискового индекса. "
                        "Сохрани читаемые подписи, числа и названия в оригинале. "
                        "Укажи объекты и их связи. Не додумывай невидимые данные."
                    ),
                },
                image_part(path),
            ],
        }
    ]


def describe_frame_results(results: Sequence[FrameResult]) -> str:
    return "\n".join(
        f"[{format_timestamp(item.frame.seconds)}] {item.frame.description}" for item in results
    )


def parse_visual_request(answer: str) -> tuple[bool, float | None, str] | None:
    marker = VISUAL_REQUEST.match(answer.lstrip())
    if marker is None:
        return None
    timecode = marker[2]
    return (
        marker[1].upper() == "СЕРИЯ",
        parse_timecode(timecode) if timecode else None,
        answer.lstrip()[marker.end() :].strip(),
    )


def visual_answer_messages(
    messages: Sequence[Message],
    images: Sequence[tuple[FrameReference, Path]],
    excerpts: str,
    labels: Sequence[str] | None = None,
) -> list[Message]:
    content = [
        {
            "type": "text",
            "text": (
                f"{messages[-1]['content']}\n\nРеплики в момент показа:\n"
                f"{excerpts or 'Реплик в этом интервале нет.'}"
            ),
        }
    ]
    for index, (frame, path) in enumerate(images):
        label = f"[{labels[index]}] " if labels else ""
        content.append({"type": "text", "text": f"{label}Кадр [{format_timestamp(frame.seconds)}]"})
        content.append(image_part(path))
    return [
        {
            "role": "system",
            "content": (
                f"{messages[0]['content']} Сопоставь только видимые детали кадров с репликами. "
                "Кадры идут по времени. Ссылайся на их таймкоды и явно укажи, "
                "какие детали невозможно установить по доступным кадрам и речи."
            ),
        },
        {"role": "user", "content": content},
    ]
