from base64 import b64encode
from pathlib import Path

from video_rag.generation.llm import Message


def image_part(path: Path) -> dict:
    data = b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def describe_frame_messages(path: Path) -> list[Message]:
    return [{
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
    }]
