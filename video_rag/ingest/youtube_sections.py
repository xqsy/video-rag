import json
import sys

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError


def main() -> int:
    request = json.load(sys.stdin.buffer)
    try:
        with YoutubeDL({
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "retries": 0,
            "format": request["format"],
            "outtmpl": request["outtmpl"],
            "download_ranges": lambda *_: request["ranges"],
            "external_downloader": {"default": "ffmpeg"},
            "external_downloader_args": {
                "ffmpeg_i": ["-rw_timeout", "6000000"],
                "ffmpeg_o": ["-an"],
            },
            "force_keyframes_at_cuts": True,
        }) as downloader:
            downloader.process_ie_result(request["info"], download=True)
    except DownloadError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
