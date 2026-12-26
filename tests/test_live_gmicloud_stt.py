# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Live tests, gated behind GMI_CLOUD_LIVE=1 and a real key."""

import os
import struct
import wave
from io import BytesIO

import aiohttp
import pytest
from pipecat.frames.frames import TranscriptionFrame

from pipecat_gmicloud_stt import GmicloudSTTService
from tests.live_key import resolve_live_api_key

pytestmark = pytest.mark.skipif(
    os.environ.get("GMI_CLOUD_LIVE") != "1" or not resolve_live_api_key(),
    reason="live tests need GMI_CLOUD_LIVE=1 and GMI_CLOUD_API_KEY",
)


def _silence_wav() -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(struct.pack("<h", 0) * 16000)
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_live_silence_segment_does_not_error():
    async with aiohttp.ClientSession(trust_env=True) as session:
        service = GmicloudSTTService(
            api_key=resolve_live_api_key(),
            aiohttp_session=session,
        )
        frames = [frame async for frame in service.run_stt(_silence_wav())]
    assert all(isinstance(frame, TranscriptionFrame) for frame in frames)
