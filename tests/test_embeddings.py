import json
import sys
from io import StringIO
from types import SimpleNamespace

import pytest

from video_rag.ingest import embeddings
from video_rag.ingest.embeddings import EmbeddingEncoder


def test_e5_prefixes_are_applied() -> None:
    assert EmbeddingEncoder.format_query("когда был бюджет?") == "query: когда был бюджет?"
    assert (
        EmbeddingEncoder.format_passage("Бюджет обсуждали в начале")
        == "passage: Бюджет обсуждали в начале"
    )


@pytest.mark.parametrize("cached", [True, False])
def test_windows_encoder_reads_local_model_and_downloads_in_helper_if_needed(
    monkeypatch, cached
) -> None:
    model = object()
    loads = []
    downloads = []

    def load(name, *, local_files_only):
        loads.append((name, local_files_only))
        if not cached and not downloads:
            raise OSError("Model does not exist in the cache")
        return model

    def download(command, *, check, creationflags):
        assert check and command[0] == sys.executable
        downloads.append(command[-1])

    monkeypatch.setattr(
        embeddings, "sys", SimpleNamespace(platform="win32", executable=sys.executable)
    )
    monkeypatch.setattr(embeddings.subprocess, "run", download)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load)
    )
    encoder = EmbeddingEncoder(model_name="demo/model")

    assert encoder._get_model() is model
    assert encoder._get_model() is model
    assert downloads == ([] if cached else ["demo/model"])
    assert loads == [("demo/model", True)] * (1 if cached else 2)


def test_windows_encoder_restarts_a_crashed_worker_and_reuses_the_replacement(monkeypatch) -> None:
    class Worker:
        def __init__(self, replies, exit_code=None):
            self.stdin = StringIO()
            self.stdout = StringIO(replies)
            self.exit_code = exit_code

        def poll(self):
            return self.exit_code

        def wait(self, *, timeout):
            return self.exit_code

    crashed = Worker("", exit_code=-1073741819)
    healthy = Worker('{"embeddings":[[0.4]]}\n{"embeddings":[[0.7]]}\n')
    started = iter([crashed, healthy])
    encoder = EmbeddingEncoder()
    monkeypatch.setattr(embeddings, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(encoder, "_start_worker", lambda: next(started))

    assert encoder.embed_query("first") == [0.4]
    assert encoder.embed_query("second") == [0.7]
    assert crashed.stdin.closed and crashed.stdout.closed
    written = [json.loads(line) for line in healthy.stdin.getvalue().splitlines()]
    assert written == [["query: first"], ["query: second"]]
