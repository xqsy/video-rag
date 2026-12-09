from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout, suppress
from threading import Lock

from loguru import logger

from video_rag.config import settings


class EmbeddingEncoder:
    def __init__(self, model_name: str | None = None, batch_size: int | None = None) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.batch_size = batch_size or settings.embedding_batch_size
        self._model = None
        self._worker: subprocess.Popen[str] | None = None
        self._worker_lock = Lock()

    @staticmethod
    def format_passage(text: str) -> str:
        return f"passage: {text.strip()}"

    @staticmethod
    def format_query(text: str) -> str:
        return f"query: {text.strip()}"

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        payload = [self.format_passage(text) for text in texts]
        return self._encode(payload)

    def embed_query(self, text: str) -> list[float]:
        payload = self._encode([self.format_query(text)])
        return payload[0]

    def embedding_dimension(self) -> int:
        return len(self.embed_query("dimension probe"))

    def _encode(self, payload: Sequence[str]) -> list[list[float]]:
        if not payload:
            return []
        if sys.platform == "win32":
            # Keep failures in native model libraries outside the server process.
            return self._encode_in_worker(payload)
        return self._encode_local(payload)

    def _encode_local(self, payload: Sequence[str]) -> list[list[float]]:
        model = self._get_model()
        embeddings = model.encode(
            list(payload),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def _encode_in_worker(self, payload: Sequence[str]) -> list[list[float]]:
        request = json.dumps(list(payload)) + "\n"
        with self._worker_lock:
            for attempt in range(2):
                if self._worker is None or self._worker.poll() is not None:
                    self._close_worker()
                    self._worker = self._start_worker()
                worker = self._worker
                assert worker.stdin is not None and worker.stdout is not None
                try:
                    worker.stdin.write(request)
                    worker.stdin.flush()
                    line = worker.stdout.readline()
                    if not line:
                        raise EOFError("Embedding worker closed its output")
                    response = json.loads(line)
                except (OSError, EOFError, ValueError) as exc:
                    exit_code = self._close_worker()
                    logger.warning("Embedding worker stopped (exit code {})", exit_code)
                    if attempt == 1:
                        raise RuntimeError(
                            "Не удалось запустить модель поиска. Повторите попытку."
                        ) from exc
                    continue
                if "error" in response:
                    raise RuntimeError(
                        f"Модель поиска не смогла обработать текст: {response['error']}"
                    )
                return response["embeddings"]
        raise AssertionError("Embedding worker attempts did not complete")

    def _start_worker(self) -> subprocess.Popen[str]:
        try:
            return subprocess.Popen(
                [
                    sys.executable,
                    "-X",
                    "faulthandler",
                    "-u",
                    "-m",
                    "video_rag.ingest.embeddings",
                    self.model_name,
                    str(self.batch_size),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise RuntimeError("Не удалось запустить процесс модели поиска.") from exc

    def _close_worker(self) -> int | None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return None
        assert worker.stdin is not None and worker.stdout is not None
        with suppress(OSError):
            worker.stdin.close()
        worker.stdout.close()
        try:
            return worker.wait(timeout=3)
        except subprocess.TimeoutExpired:
            worker.kill()
            return worker.wait()

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Install project dependencies first."
                ) from exc
            if sys.platform == "win32":
                try:
                    self._model = SentenceTransformer(self.model_name, local_files_only=True)
                except OSError:
                    # Download in a clean process so its network failure cannot stop the server.
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            "from sentence_transformers import SentenceTransformer; "
                            "import sys; SentenceTransformer(sys.argv[1], device='cpu')",
                            self.model_name,
                        ],
                        check=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    self._model = SentenceTransformer(self.model_name, local_files_only=True)
            else:
                self._model = SentenceTransformer(self.model_name)
        return self._model


def _run_worker(model_name: str, batch_size: int) -> None:
    encoder = EmbeddingEncoder(model_name, batch_size)
    output = sys.stdout
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            try:
                response = {"embeddings": encoder._encode_local(json.loads(line))}
            except Exception as exc:
                response = {"error": str(exc)}
        print(json.dumps(response), file=output, flush=True)


if __name__ == "__main__":
    _run_worker(sys.argv[1], int(sys.argv[2]))
