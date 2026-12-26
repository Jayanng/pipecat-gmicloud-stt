# Models

`GmicloudSTTService` sends each speech segment to GMI Cloud's
OpenAI-compatible chat completions endpoint
(`https://api.gmi-serving.com/v1/chat/completions`) as an
`input_audio` content part holding base64 WAV data with
`format: "wav"`. That is the audio-input request shape GMI Cloud
documents for its multimodal models.

Any GMI Cloud model that accepts audio input should work through the
`model` setting, but only the default below is verified live through
this endpoint. The catalog changes, so check the model page before
relying on a specific model id.

| Model id | Audio input evidence | Live verified |
|---|---|---|
| `google/gemini-3.1-flash-lite-preview` (default) | Live catalog id; GMI Cloud documents `input_audio` base64 WAV through this endpoint | 2026-12-26, 8/8 words correct on a 2.18s segment, 2.26s latency |

Checked and not claimed:

- `Qwen/Qwen3.8-27B` timed out at 120s on the same segment on
  2026-12-26 and returned no transcript. Audio support is not
  claimed for it.
- GMI Cloud has no dedicated Whisper-style transcription model in
  the catalog checked on 2026-12-26; this service uses multimodal
  audio input instead.

Switching models is one setting:

```python
settings=GmicloudSTTService.Settings(model="google/gemini-3.1-flash-lite-preview")
```

Notes:

- A model that does not accept audio input returns an API error,
  which the service yields as one `ErrorFrame` with the provider
  message, the API key redacted.
- Reasoning models count reasoning tokens against
  `max_completion_tokens`. The service defaults it to 1000 so a small
  budget cannot be spent before the transcript starts. Reasoning
  text is never yielded as transcript text.
- `language` is sent as a prompt hint, because the chat completions
  shape has no language field. Leave it unset to let the model
  detect the language.
