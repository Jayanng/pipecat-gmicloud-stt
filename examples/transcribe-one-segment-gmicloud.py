# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Transcribe one WAV file with GMI Cloud through Pipecat.

Usage:
    export GMI_CLOUD_API_KEY=...
    python3 examples/transcribe-one-segment-gmicloud.py speech.wav

The WAV file is queued as a single VAD speech segment through a real
Pipecat pipeline, the same path live microphone audio takes, and the
final transcript is printed.
"""

import asyncio
import os
import sys
import wave

import aiohttp
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from pipecat_gmicloud_stt import GmicloudSTTService

MAX_WAV_BYTES = 25 * 1024 * 1024


class _CollectSink(FrameProcessor):
    def __init__(self, transcripts, finished):
        super().__init__()
        self._transcripts = transcripts
        self._finished = finished

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self._transcripts.append(frame.text)
            print(frame.text, flush=True)
            self._finished.set()
        await self.push_frame(frame, direction)


def _load_segment(path: str) -> tuple[bytes, int]:
    if os.path.getsize(path) > MAX_WAV_BYTES:
        raise SystemExit("WAV file is larger than 25 MiB.")
    with wave.open(path, "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise SystemExit("WAV file must be mono 16-bit PCM.")
        sample_rate = handle.getframerate()
        pcm = handle.readframes(handle.getnframes())
    if not pcm:
        raise SystemExit("WAV file contains no audio.")
    return pcm, sample_rate


async def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: transcribe-one-segment-gmicloud.py speech.wav")
    api_key = os.environ.get("GMI_CLOUD_API_KEY")
    if not api_key:
        raise SystemExit("Set GMI_CLOUD_API_KEY to your GMI Cloud API key.")
    pcm, sample_rate = _load_segment(sys.argv[1])
    transcripts = []
    errors = []
    finished = asyncio.Event()
    async with aiohttp.ClientSession(trust_env=True) as session:
        stt = GmicloudSTTService(
            api_key=api_key,
            aiohttp_session=session,
            sample_rate=sample_rate,
        )
        worker = PipelineWorker(
            Pipeline([stt, _CollectSink(transcripts, finished)]),
            cancel_on_idle_timeout=False,
        )
        runner = WorkerRunner()
        await runner.add_workers(worker)
        started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def _on_pipeline_started(worker, frame):
            started.set()

        # Error frames travel upstream to the worker, not downstream
        # to the sink, so collect them here or a failed request
        # would wait for the full timeout.
        @worker.event_handler("on_pipeline_error")
        async def _on_pipeline_error(worker, frame):
            errors.append(frame)
            finished.set()

        async def drive():
            await started.wait()
            try:
                await worker.queue_frame(VADUserStartedSpeakingFrame())
                chunk = sample_rate * 2 // 10  # 100 ms of PCM16
                for offset in range(0, len(pcm), chunk):
                    await worker.queue_frame(
                        InputAudioRawFrame(
                            audio=pcm[offset : offset + chunk],
                            sample_rate=sample_rate,
                            num_channels=1,
                        )
                    )
                await worker.queue_frame(VADUserStoppedSpeakingFrame())
                await asyncio.wait_for(finished.wait(), timeout=120)
            finally:
                await worker.queue_frame(EndFrame())

        task = asyncio.create_task(drive())
        await runner.run()
        await asyncio.wait_for(task, timeout=180)
    if errors:
        raise SystemExit(f"STT request failed: {errors[0].error}")
    if not "".join(transcripts).strip():
        raise SystemExit("STT request finished without a transcript.")


if __name__ == "__main__":
    asyncio.run(main())
