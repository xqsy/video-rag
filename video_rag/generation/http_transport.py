from __future__ import annotations

from base64 import b64decode, b64encode
from collections.abc import Iterator
import json
import subprocess
import sys

import httpx


class _ProcessStream(httpx.SyncByteStream):
    def __init__(self, process: subprocess.Popen[bytes], request: httpx.Request) -> None:
        self.process = process
        self.request = request

    def __iter__(self) -> Iterator[bytes]:
        assert self.process.stdout is not None
        while chunk := self.process.stdout.read1(65536):
            yield chunk
        if self.process.wait():
            raise httpx.ReadError("HTTP helper stopped while reading the response", request=self.request)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
        if self.process.stdout is not None:
            self.process.stdout.close()
        self.process.wait()


class IsolatedHTTPTransport(httpx.BaseTransport):
    """Keep Windows network faults outside the process that runs the video models."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        payload = json.dumps({
            "method": request.method,
            "url": str(request.url),
            "headers": request.headers.multi_items(),
            "body": b64encode(request.read()).decode("ascii"),
            "timeout": request.extensions.get("timeout", {}),
        }).encode("utf-8")
        try:
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", __name__],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise httpx.ConnectError("Could not start the HTTP helper", request=request) from exc

        assert process.stdin is not None and process.stdout is not None
        stream = _ProcessStream(process, request)
        try:
            with process.stdin:
                process.stdin.write(payload)
            header = process.stdout.readline()
            if not header:
                raise httpx.ConnectError(
                    f"HTTP helper exited before a response (code {process.wait()})", request=request,
                )
            envelope = json.loads(header)
            if envelope.get("error"):
                error = httpx.ReadTimeout if envelope["error"] == "timeout" else httpx.ConnectError
                raise error(envelope["message"], request=request)
            return httpx.Response(envelope["status"], headers=envelope["headers"], stream=stream)
        except (OSError, ValueError) as exc:
            stream.close()
            raise httpx.ConnectError("Invalid response from the HTTP helper", request=request) from exc
        except BaseException:
            stream.close()
            raise


def _send_header(fields: dict) -> None:
    sys.stdout.buffer.write(json.dumps(fields).encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def _run_request() -> None:
    payload = json.load(sys.stdin.buffer)
    timeout = httpx.Timeout(60.0, **payload["timeout"])
    response_started = False
    with httpx.Client(timeout=timeout) as client:
        try:
            with client.stream(
                payload["method"], payload["url"],
                headers=payload["headers"], content=b64decode(payload["body"]),
            ) as response:
                _send_header({"status": response.status_code, "headers": response.headers.multi_items()})
                response_started = True
                for chunk in response.iter_raw():
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
        except httpx.RequestError as exc:
            if response_started:
                raise
            _send_header({
                "error": "timeout" if isinstance(exc, httpx.TimeoutException) else "connection",
                "message": str(exc),
            })


if __name__ == "__main__":
    _run_request()
