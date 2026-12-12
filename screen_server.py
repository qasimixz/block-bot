"""Video-only iPhone screen server (same HTTP API as `serve-web`).

pymobiledevice3's stock server also starts an audio stream. On Windows the
audio decoder doesn't exist (macOS only), the audio side crashes, and touches
get accepted but never reach the app. This runs the server with audio turned
off completely.

    python screen_server.py [--udid UDID] [--port 8080]

Needs `pymobiledevice3 remote tunneld` running (admin).
"""
import argparse
import asyncio
import logging
import time

import sys

from pymobiledevice3.remote.core_device import screen_stream
from pymobiledevice3.remote.core_device.screen_stream import ScreenStreamServer
from pymobiledevice3.tunneld.api import get_tunneld_device_by_udid, get_tunneld_devices


class _DiscardAudio:
    """Stands in for the macOS-only AAC-ELD decoder: the audio session stays
    alive (iOS throttles a lone video stream) but the audio is thrown away."""

    def __init__(self, *a, **k):
        pass

    def decode(self, payload: bytes) -> bytes:
        return b""


screen_stream.AACELDDecoder = _DiscardAudio
AUDIO_MODE = "--no-audio-session" not in sys.argv


class VideoOnlyScreenStreamServer(ScreenStreamServer):
    async def _ensure_audio_stream(self) -> None:
        if AUDIO_MODE:
            await super()._ensure_audio_stream()

    async def _stop_audio_stream(self) -> None:
        if AUDIO_MODE:
            await super()._stop_audio_stream()

    async def _handle_touch(self, body: bytes):
        t0 = time.perf_counter()
        res = await super()._handle_touch(body)
        logging.info("touch %s handled in %.0f ms (queue wait before: %d)",
                     body[:40], (time.perf_counter() - t0) * 1000, self._hid_queue.qsize())
        return res


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--udid", default="")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-audio-session", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if a.udid:
        rsd = await get_tunneld_device_by_udid(a.udid)
    else:
        devs = await get_tunneld_devices()
        rsd = devs[0] if devs else None
    if rsd is None:
        raise SystemExit("no iPhone tunnel found - is `pymobiledevice3 remote tunneld` running as admin?")
    server = VideoOnlyScreenStreamServer(rsd, bind="127.0.0.1", http_port=a.port,
                                         audio_default_on=False)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())
