# pipecat-gmicloud-stt

A [Pipecat](https://github.com/pipecat-ai/pipecat) segmented
speech-to-text service for [GMI Cloud](https://www.gmicloud.ai)
multimodal models. Community-maintained by
[@Jayanng](https://github.com/Jayanng) (GMI Cloud Ambassador). This
is not an official GMI Cloud or Pipecat project.

Each VAD speech segment is sent to a GMI Cloud model as base64 WAV
inside an `input_audio` content part, through the OpenAI-compatible
chat completions endpoint, and answered with one final
`TranscriptionFrame`. Put it next to
[`pipecat-gmicloud`](https://github.com/Jayanng/pipecat-gmicloud)
(TTS), [`pipecat-gmicloud-llm`](https://github.com/Jayanng/pipecat-gmicloud-llm)
(LLM),
[`pipecat-gmicloud-image`](https://github.com/Jayanng/pipecat-gmicloud-image)
(image generation), and
[`pipecat-gmicloud-vision`](https://github.com/Jayanng/pipecat-gmicloud-vision)
(vision) for a voice agent that hears, sees, thinks, speaks, and
draws on one GMI Cloud key.

Segmented means one transcript per utterance, after the user stops
speaking. There are no interim transcripts and no speaker
diarization.

## Models

The default model is `google/gemini-3.1-flash-lite-preview`,
verified live with a base64 WAV `input_audio` segment on
2026-12-26: 8/8 words correct on a 2.18 second segment, 2.26
seconds latency. Any GMI Cloud model that accepts audio input
should work through the `model` setting, but only the default is
claimed. [MODELS.md](MODELS.md) lists what was checked, including a
model that timed out and is not claimed.

## Installation

```bash
uv add pipecat-gmicloud-stt
```

Requires a GMI Cloud API key
([get one here](https://console.gmicloud.ai/)).

## Usage

VAD must be enabled in the pipeline, because segments are cut on
VAD speech events.

```python
import os

import aiohttp
from pipecat.pipeline.pipeline import Pipeline

from pipecat_gmicloud_stt import GmicloudSTTService

async with aiohttp.ClientSession() as session:
    stt = GmicloudSTTService(
        api_key=os.environ["GMI_CLOUD_API_KEY"],
        aiohttp_session=session,
        settings=GmicloudSTTService.Settings(
            model="google/gemini-3.1-flash-lite-preview",
        ),
    )

    pipeline = Pipeline([transport.input(), stt, llm, tts, transport.output()])
```

## Settings

| Setting | Default | Notes |
|---|---|---|
| `model` | `google/gemini-3.1-flash-lite-preview` | Any GMI Cloud model that accepts audio input |
| `language` | `None` (detect) | Sent as a prompt hint; the endpoint has no language field |
| `prompt` | `Transcribe the speech exactly. Reply with only the spoken words.` | Instruction sent with each segment |
| `temperature` | `0.0` | Keeps transcripts literal |
| `max_completion_tokens` | `1000` | Reasoning models count reasoning tokens against it |
| `extra_payload` | `{}` | Extra request fields; service-owned and credential-shaped fields are rejected |

Settings update at runtime through `STTUpdateSettingsFrame`.
Invalid updates are rejected atomically and change nothing.

Constructor parameters: `api_key` (or `GMI_CLOUD_API_KEY`),
`base_url` (HTTPS only, except localhost), `aiohttp_session`,
`sample_rate`, `timeout_secs`, and `ttfs_p99_latency`. The
deprecated `model=` constructor shortcut still works; prefer
`settings=`.

## Behaviour

- One final `TranscriptionFrame` per speech segment. Empty
  transcripts yield no frame.
- Segments over 25 MiB are refused before sending.
- Redirects are not followed, provider output is size-bounded, and
  failures yield exactly one `ErrorFrame` with the API key and
  audio data redacted.
- Reasoning text is never yielded as transcript text.
- Interruption and cancellation drop queued segments through the
  Pipecat segmented base class.

## Example

```bash
export GMI_CLOUD_API_KEY=...
python3 examples/transcribe-one-segment-gmicloud.py speech.wav
```

The example queues one WAV file as a single VAD segment through a
real Pipecat pipeline and prints the transcript. It fails fast on
API errors.

## Live verification

Verified live on 2026-12-26 through the chat completions endpoint
with a base64 WAV `input_audio` segment: the default model
transcribed a known 2.18 second sentence with 8/8 words correct in
2.26 seconds. `scripts/verify_live.py` repeats the check through a
full Pipecat pipeline; live tests are gated behind
`GMI_CLOUD_LIVE=1`.

## License

BSD-2-Clause. See [LICENSE](LICENSE).
