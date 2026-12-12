import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import sys
from threading import Thread

import httpx
from openai import OpenAI
import pytest

from video_rag.generation.http_transport import IsolatedHTTPTransport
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
        assert "reasoning" not in payload
        text, image = payload["messages"][-1]["content"]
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


@pytest.mark.parametrize("effort", ["none", "low", "high"])
def test_openrouter_keeps_reasoning_effort_when_retrying_truncated_response(effort) -> None:
    budgets = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "deepseek/deepseek-v4.1-flash-1017"
        assert payload["reasoning"] == {"effort": effort}
        budgets.append(payload["max_tokens"])
        return httpx.Response(200, json={
            "choices": [{
                "message": {"content": "Готовый ответ"},
                "finish_reason": "length" if len(budgets) == 1 else "stop",
            }],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        llm = OpenRouterLLM(api_key="test-key", model="deepseek/deepseek-v4.1-flash-1017")
        llm._client = OpenAI(
            api_key="test-key", base_url="https://fixture.invalid/api/v1", http_client=http_client,
        )
        assert llm.generate(
            [{"role": "user", "content": "Вопрос"}], max_tokens=1600, reasoning_effort=effort,
        ) == "Готовый ответ"
    assert budgets == [1600, 3200]


def test_isolated_http_transport_preserves_openrouter_response_and_stream() -> None:
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], payload))
            if payload["stream"]:
                body = b'data: {"choices":[{"index":0,"delta":{"content":"streamed"}}]}\n\ndata: [DONE]\n\n'
                content_type = "text/event-stream"
            else:
                body = json.dumps({
                    "choices": [{"message": {"content": "ordinary"}, "finish_reason": "stop"}],
                }).encode()
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with httpx.Client(transport=IsolatedHTTPTransport()) as http_client:
                llm = OpenRouterLLM(api_key="test-key")
                llm._client = OpenAI(
                    api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    http_client=http_client,
                )
                messages = [{"role": "user", "content": "тест"}]
                assert llm.generate(messages) == "ordinary"
                assert list(llm.stream_generate(messages)) == ["streamed"]
        finally:
            server.shutdown()
            thread.join()
    assert len(requests) == 2
    assert all(
        path == "/v1/chat/completions" and authorization == "Bearer test-key"
        and payload["messages"] == messages
        for path, authorization, payload in requests
    )


def test_isolated_http_transport_converts_helper_exit_to_connection_error(monkeypatch) -> None:
    popen = subprocess.Popen

    def failed_helper(_command, **kwargs):
        return popen([sys.executable, "-c", "import sys; sys.stdin.read(); sys.exit(7)"], **kwargs)

    monkeypatch.setattr("video_rag.generation.http_transport.subprocess.Popen", failed_helper)
    with httpx.Client(transport=IsolatedHTTPTransport()) as client:
        with pytest.raises(httpx.ConnectError, match="code 7"):
            client.get("https://fixture.invalid")


def test_plan_retries_invalid_json_and_rejects_missing_action() -> None:
    from unittest.mock import Mock

    from pydantic import ValidationError

    from video_rag.chat.planning import plan_chat

    llm = Mock()
    llm.generate.side_effect = ["{}", '{"action":"summary"}', "invalid", "invalid"]
    assert plan_chat(llm, "Конспект", [], [], "", "").action == "summary"
    assert llm.generate.call_count == 2
    schema = llm.generate.call_args.kwargs["response_format"]["json_schema"]
    assert schema["strict"] and "action" in schema["schema"]["required"]
    with pytest.raises(ValidationError):
        plan_chat(llm, "Конспект", [], [], "", "")
    assert llm.generate.call_count == 4


def test_plan_with_provider_without_json_schema() -> None:
    from video_rag.chat.planning import plan_chat

    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if "response_format" in payload:
            return httpx.Response(400, json={"error": {"message": "Unsupported response_format"}})
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": payload["model"],
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"action":"answer"}'},
            }],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        llm = OpenRouterLLM(api_key="test-key")
        llm._client = OpenAI(
            api_key="test-key", base_url="https://fixture.invalid/api/v1", http_client=http_client,
        )
        assert plan_chat(llm, "Что показано?", [], [], "", "").action == "answer"
    first, fallback = requests
    assert first.pop("response_format")["type"] == "json_schema"
    assert first == fallback


@pytest.mark.parametrize("blank", [None, "None", "null", [], "  "])
def test_retry_when_final_text_is_missing(blank):
    from unittest.mock import Mock

    from video_rag.generation.llm import EmptyModelResponse

    llm = OpenRouterLLM(api_key="test-key")
    empty = Mock(choices=[Mock(message=Mock(content=blank), finish_reason="length")])
    good = Mock(choices=[Mock(message=Mock(content="Описание"), finish_reason="stop")])
    llm._create_completion = Mock(side_effect=[empty, good, empty, empty])
    assert llm.generate([], reasoning_effort="high", max_tokens=1600) == "Описание"
    retry = llm._create_completion.call_args.kwargs
    assert retry["reasoning_effort"] == "low"
    assert retry["max_tokens"] == 3200
    with pytest.raises(EmptyModelResponse):
        llm.generate([], reasoning_effort="high")
    assert llm._create_completion.call_count == 4


def test_complete_response_rejects_truncated_text():
    from unittest.mock import Mock

    from video_rag.generation.llm import IncompleteModelResponse

    llm = OpenRouterLLM(api_key="test-key")
    choice = Mock(message=Mock(content="Начало конспекта"), finish_reason="length")
    llm._create_completion = Mock(return_value=Mock(choices=[choice]))
    with pytest.raises(IncompleteModelResponse):
        llm.generate([], max_tokens=10000, require_complete=True)
    llm._create_completion.assert_called_once()
