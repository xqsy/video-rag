import shutil
import subprocess
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from fastapi.testclient import TestClient

from video_rag.config import settings
from video_rag.ingest.asr import TranscriptionResult, TranscriptionSegment
from video_rag.pipeline import VideoRAGPipeline
from video_rag.retrieval.dense import DenseRetriever
from video_rag.services import VideoLibraryService
from video_rag.web import app, dependencies


class FixtureTranscriber:
    def __init__(self):
        self.fail_once = set()
        self.languages = {}
        self.text = "Trasa prowadzi przez most."

    def transcribe(self, audio_path, video_id, profile, language, force):
        self.languages[video_id] = language
        if video_id in self.fail_once:
            self.fail_once.remove(video_id)
            raise RuntimeError("Временная ошибка распознавания")
        result = TranscriptionResult(
            video_id=video_id,
            source_path=str(audio_path),
            audio_path=str(audio_path),
            model_name="fixture",
            profile=profile,
            language=language or "pl",
            duration_seconds=4,
            segments=[
                TranscriptionSegment(id=0, start=1, end=3, text=self.text),
            ],
        )
        (settings.transcripts_dir / f"{video_id}__fixture__{profile}.json").write_text(
            result.model_dump_json(),
            encoding="utf-8",
        )
        return result


class FixtureEmbedder:
    def embed_passages(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        if "Лесная" in text or "Лесной" in text:
            return [0.0, 1.0]
        return [1.0, 0.0]


class FixtureLLM:
    def generate(
        self, messages, temperature=0.2, max_tokens=1200, *,
        reasoning_effort=None, require_complete=False,
    ):
        assert "на русском языке" in messages[0]["content"]
        prompt = messages[-1]["content"]
        assert "Trasa prowadzi przez most." in prompt or "Посмотрите на карту." in prompt
        if "Сформируй структурированный конспект" in prompt:
            return "Тезисы\n- Маршрут идёт через мост.\nТаймлайн\n- [00:01] Маршрут"
        return "Маршрут идёт через мост [00:01]."


@pytest.fixture
def library(tmp_path, monkeypatch):
    for name in ("videos", "audio", "transcripts", "chroma"):
        monkeypatch.setattr(settings, f"{name}_dir", tmp_path / name)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "sqlite_path", tmp_path / "library.db")
    monkeypatch.setattr(settings, "openrouter_vision_model", None)
    monkeypatch.setattr(settings, "auto_topic_collections", False)
    monkeypatch.setattr(settings, "auto_summaries", False)
    service = VideoLibraryService(
        retriever=DenseRetriever(embedder=FixtureEmbedder()),
        transcriber=FixtureTranscriber(),
    )
    monkeypatch.setattr(dependencies, "get_library_service", lambda: service)
    monkeypatch.setattr(
        dependencies,
        "get_pipeline",
        lambda: VideoRAGPipeline(retriever=service.retriever, llm=FixtureLLM()),
    )
    return TestClient(app), service


@pytest.fixture
def wav_payload(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for media integration tests")
    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(4 * 16000 * 2))
    return path.read_bytes()


@pytest.fixture
def map_payload(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for media integration tests")
    path = tmp_path / "map.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=320x180:r=10:d=8",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "8",
            "-vf",
            "drawbox=x=12:y=75:w=296:h=30:color=red:t=fill",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    return path.read_bytes()


@pytest.fixture
def map_stream(map_payload):
    class VideoHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested_range = self.headers.get("Range")
            start, end = 0, len(map_payload) - 1
            if requested_range:
                before, _, after = requested_range.removeprefix("bytes=").partition("-")
                start = int(before)
                if after:
                    end = min(end, int(after))
            self.send_response(206 if requested_range else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if requested_range:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(map_payload)}")
            self.end_headers()
            self.wfile.write(map_payload[start : end + 1])

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), VideoHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/map.mp4"
        finally:
            server.shutdown()
            thread.join()
