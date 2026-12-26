# Changelog

## 0.1.0

- Initial release: `GmicloudSTTService` (Pipecat
  `SegmentedSTTService`) for GMI Cloud multimodal models through the
  OpenAI-compatible chat completions endpoint.
- Default model `google/gemini-3.1-flash-lite-preview`, verified live
  with a base64 WAV `input_audio` segment on 2026-12-26. MODELS.md
  lists what was checked; no other model is claimed.
- Each VAD speech segment yields one final `TranscriptionFrame`.
  No interim transcripts and no speaker diarization.
- Settings are validated at construction and on runtime updates,
  segments and provider output are size-bounded, redirects are not
  followed, and failures yield exactly one `ErrorFrame` with the API
  key and audio data redacted.
