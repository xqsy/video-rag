import json

import httpx
from openai import OpenAI

from video_rag.generation.llm import OpenRouterLLM, OpenRouterRateLimitError
from video_rag.generation.vision import describe_frame_messages


class FakeRateLimitError(Exception):
    def __init__(self) -> None:
        super().__init__(
            "Error code: 429 - {'error': {'message': 'Rate limit exceeded: free-models-per-min.', 'metadata': {'headers': {'X-RateLimit-Reset': '9999999999999'}}}}"
        )
        self.status_code = 429
        self.body = {
            "error": {
                "message": "Rate limit exceeded: free-models-per-min.",
                "metadata": {
                    "headers": {
                        "X-RateLimit-Reset": "9999999999999",
                    }
                },
            }
        }


class FakeCompletions:
    def create(self, **kwargs):
        raise FakeRateLimitError()


class FakeChat:
    def __init__(self) -> None:
        self.completions = FakeCompletions()


class FakeClient:
    def __init__(self) -> None:
        self.chat = FakeChat()


def test_openrouter_llm_rewrites_rate_limit_error_to_user_friendly_message() -> None:
    llm = OpenRouterLLM(api_key="test-key")
    llm._client = FakeClient()

    try:
        llm.generate(messages=[{"role": "user", "content": "hello"}])
        assert False, "Expected OpenRouterRateLimitError"
    except OpenRouterRateLimitError as exc:
        message = str(exc)
        assert "Превышен лимит запросов OpenRouter для бесплатной модели." in message
        assert "Повторите попытку позже" in message


def test_openrouter_sends_image_input_to_selected_model(tmp_path) -> None:
    snapshot = tmp_path / "frame.jpg"
    snapshot.write_bytes(b"\xff\xd8\xff")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "fixture-vision"
        text, image = payload["messages"][0]["content"]
        assert text["type"] == "text"
        assert image == {
            "type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/"},
        }
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": payload["model"],
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Описание кадра"},
            }],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        llm = OpenRouterLLM(api_key="test-key")
        llm._client = OpenAI(
            api_key="test-key", base_url="https://fixture.invalid/api/v1", http_client=http_client,
        )
        assert llm.generate(
            describe_frame_messages(snapshot), model="fixture-vision",
        ) == "Описание кадра"
