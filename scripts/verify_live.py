# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Live-verify GmicloudSTTService through a real Pipecat pipeline.

Usage:
    export GMI_CLOUD_API_KEY=...
    python3 scripts/verify_live.py speech.wav "expected words"

Queues the WAV file as one VAD segment, prints the transcript and
latency, and exits non-zero when the transcript is empty or an
expected word is missing. Spends one GMI Cloud request.
"""

import asyncio
import os
import sys
import time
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


class _CollectSink(FrameProcessor):
    def __init__(self, transcripts, finished):
        super().__init__()
        self._transcripts = transcripts
        self._finished = finished

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self._transcripts.append(frame.text)
            self._finished.set()
        await self.push_frame(frame, direction)


async def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: verify_live.py speech.wav [expected words]", file=sys.stderr)
        return 2
    api_key = os.environ.get("GMI_CLOUD_API_KEY")
    if not api_key:
        print("Set GMI_CLOUD_API_KEY to your GMI Cloud API key.", file=sys.stderr)
        return 2
    with wave.open(sys.argv[1], "rb") as handle:
        sample_rate = handle.getframerate()
        pcm = handle.readframes(handle.getnframes())
    transcripts: list[str] = []
    errors = []
    finished = asyncio.Event()
    segment_end = 0.0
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

        @worker.event_handler("on_pipeline_error")
        async def _on_pipeline_error(worker, frame):
            errors.append(frame)
            finished.set()

        async def drive():
            nonlocal segment_end
            await started.wait()
            try:
                await worker.queue_frame(VADUserStartedSpeakingFrame())
                chunk = sample_rate * 2 // 10
                for offset in range(0, len(pcm), chunk):
                    await worker.queue_frame(
                        InputAudioRawFrame(
                            audio=pcm[offset : offset + chunk],
                            sample_rate=sample_rate,
                            num_channels=1,
                        )
                    )
                segment_end = time.perf_counter()
                await worker.queue_frame(VADUserStoppedSpeakingFrame())
                await asyncio.wait_for(finished.wait(), timeout=120)
            finally:
                await worker.queue_frame(EndFrame())

        task = asyncio.create_task(drive())
        await runner.run()
        await asyncio.wait_for(task, timeout=180)
    latency = time.perf_counter() - segment_end if segment_end else 0.0
    if errors:
        print(f"FAIL: {errors[0].error}", file=sys.stderr)
        return 1
    transcript = " ".join(transcripts).strip()
    print(f"transcript: {transcript}")
    print(f"latency_s: {latency:.3f}")
    if not transcript:
        print("FAIL: empty transcript", file=sys.stderr)
        return 1
    if len(sys.argv) > 2:
        expected = sys.argv[2].lower().split()
        heard = transcript.lower().strip(".").split()
        missing = [word for word in expected if word.strip(".") not in heard]
        if missing:
            print(f"FAIL: missing words {missing}", file=sys.stderr)
            return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
