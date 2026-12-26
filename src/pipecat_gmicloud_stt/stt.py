# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""GMI Cloud speech-to-text service for Pipecat.

Transcribes each VAD speech segment with a multimodal model on GMI
Cloud's OpenAI-compatible chat completions endpoint
(``https://api.gmi-serving.com/v1``), sending the segment as base64
WAV inside an ``input_audio`` content part, the audio-input request
shape GMI Cloud documents, and yields one final
``TranscriptionFrame`` per segment.

This is segmented transcription: there are no interim transcripts
and no speaker diarization. The default model is
``google/gemini-3.1-flash-lite-preview``, verified live through this
endpoint on 2026-12-26. Any other GMI Cloud model that accepts audio
input should work through the ``model`` setting, but only the
default is claimed; MODELS.md lists what was checked.
"""

import asyncio
import base64
import copy
import json
import math
import os
import re
import warnings
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import aiohttp
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven

DEFAULT_BASE_URL = "https://api.gmi-serving.com/v1"
DEFAULT_MODEL = "google/gemini-3.1-flash-lite-preview"
DEFAULT_PROMPT = "Transcribe the speech exactly. Reply with only the spoken words."
DEFAULT_MAX_COMPLETION_TOKENS = 1000
DEFAULT_TIMEOUT_SECS = 60.0
# Measured live latency was 2.26s for a 2.18s segment; this p99 is a
# conservative segmented estimate, not a benchmark claim.
DEFAULT_TTFS_P99_LATENCY = 4.0

# Segments larger than this are refused before sending, so a stuck
# VAD cannot turn into an unbounded request body. 25 MiB of 16 kHz
# mono PCM16 WAV is roughly 13 minutes of speech.
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_PROMPT_CHARS = 10_000

# Bounds on provider output, so a broken or hostile endpoint cannot
# grow memory without limit inside the request timeout.
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_TRANSCRIPT_CHARS = 1_000_000
MAX_ERROR_BODY_BYTES = 64 * 1024

# Fields the service owns, plus credential-shaped fields that must
# never travel inside the request body. Compared case-insensitively.
_RESERVED_PAYLOAD_KEYS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "temperature",
        "max_completion_tokens",
        "n",
        "extra_body",
        "response_format",
        "tool_choice",
        "tools",
        "max_tokens",
        "api_key",
        "apikey",
        "authorization",
        "x-api-key",
        "headers",
        "extra_headers",
    }
)
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+")
_CREDENTIAL_RE = re.compile(
    r"(?i)(api[_-]?key|authorization|x-api-key)(\"?\s*[:=]\s*\"?)[^\s\",}]+"
)
_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/=]{200,}")


def _redact(text: str, api_key: str) -> str:
    """Remove secrets and audio data from provider error text."""
    if api_key:
        text = text.replace(api_key, "[redacted]")
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    text = _CREDENTIAL_RE.sub(r"\1\2[redacted]", text)
    text = _BASE64_BLOB_RE.sub("[audio data redacted]", text)
    if len(text) > 500:
        text = text[:500] + "..."
    return text


def _content_text(content: Any) -> str:
    """Transcript text from a message ``content`` value.

    Accepts a plain string or a list of content parts, keeping only
    ``text`` parts. Reasoning fields are never read here, so reasoning
    cannot leak into the transcript.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "refusal":
                refusal = part.get("refusal")
                raise ValueError(
                    "GMI Cloud STT model refused the request"
                    + (f": {refusal}" if isinstance(refusal, str) and refusal else "")
                )
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


@dataclass
class GmicloudSTTSettings(STTSettings):
    """Runtime-updatable settings for ``GmicloudSTTService``.

    Parameters:
        model: GMI Cloud model id that accepts audio input.
        language: Expected speech language, or ``None`` to let the
            model detect it. Sent as a prompt hint, because the
            chat completions shape has no language field.
        prompt: Instruction sent with the audio segment.
        temperature: Sampling temperature. Defaults to 0 so
            transcripts stay literal.
        max_completion_tokens: Completion token budget. Reasoning
            models count reasoning tokens against it.
        extra_payload: Extra top-level request fields, merged into
            the request body. Service-owned and credential-shaped
            fields are rejected.
    """

    prompt: str | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    temperature: float | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_completion_tokens: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    extra_payload: dict[str, Any] | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


class GmicloudSTTService(SegmentedSTTService):
    """Segmented speech-to-text using GMI Cloud multimodal models.

    Requires VAD in the pipeline: each speech segment is sent as one
    WAV ``input_audio`` part and answered with one final
    ``TranscriptionFrame``. No interim transcripts, no diarization.

    Event handlers:
        on_connected: Called when the service starts.
        on_disconnected: Called when the service stops.
        on_connection_error: Called when a request fails.
    """

    Settings = GmicloudSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        aiohttp_session: aiohttp.ClientSession | None = None,
        sample_rate: int | None = None,
        timeout_secs: float = DEFAULT_TIMEOUT_SECS,
        ttfs_p99_latency: float | None = DEFAULT_TTFS_P99_LATENCY,
        model: str | None = None,
        settings: Settings | None = None,
        **kwargs: Any,
    ):
        """Initialize the GMI Cloud STT service.

        Args:
            api_key: GMI Cloud API key. Falls back to the
                ``GMI_CLOUD_API_KEY`` environment variable.
            base_url: API base URL. Must be HTTPS, except localhost
                for local testing. Init-only; the API key is only
                ever sent to this host.
            aiohttp_session: Optional shared HTTP session. When not
                provided, one is created and closed by the service.
            sample_rate: Input sample rate in Hz. If None, uses the
                pipeline rate.
            timeout_secs: Total per-segment request timeout.
            ttfs_p99_latency: P99 speech-end to transcript latency
                broadcast to downstream processors.
            model: Deprecated shortcut for ``settings`` model.
            settings: Runtime-updatable settings; values here win
                over defaults.
            **kwargs: Passed to ``SegmentedSTTService``.
        """
        default_settings = self.Settings(
            model=DEFAULT_MODEL,
            language=None,
            prompt=DEFAULT_PROMPT,
            temperature=0.0,
            max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,
            extra_payload={},
        )
        if model is not None:
            warnings.warn(
                "model is deprecated, use settings=GmicloudSTTService.Settings(model=...)",
                DeprecationWarning,
                stacklevel=2,
            )
            default_settings.model = model
        if settings is not None:
            default_settings.apply_update(copy.deepcopy(settings))
        if default_settings.extra_payload is None:
            default_settings.extra_payload = {}
        self._validate_settings(default_settings)
        self._validate_base_url(base_url)
        if (
            isinstance(timeout_secs, bool)
            or not isinstance(timeout_secs, (int, float))
            or not math.isfinite(timeout_secs)
            or timeout_secs <= 0
        ):
            raise ValueError("timeout_secs must be a positive number")

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key or os.environ.get("GMI_CLOUD_API_KEY") or ""
        if not isinstance(self._api_key, str) or not self._api_key.strip():
            raise ValueError("GMI_CLOUD_API_KEY must be a non-empty string")
        if not self._api_key:
            raise ValueError(
                "GMI_CLOUD_API_KEY must be provided either through api_key "
                "parameter or environment variable"
            )
        self._base_url = base_url.rstrip("/")
        self._timeout_secs = float(timeout_secs)
        self._session: aiohttp.ClientSession | None = aiohttp_session
        self._owns_session = aiohttp_session is None

    # -- validation ---------------------------------------------------

    @staticmethod
    def _validate_base_url(base_url: str) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        parsed = urlparse(base_url)
        if parsed.username or parsed.password:
            raise ValueError("base_url must not contain credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain a query or fragment")
        host = (parsed.hostname or "").lower()
        if not host:
            raise ValueError("base_url must contain a host")
        if parsed.scheme == "https":
            return
        if parsed.scheme == "http" and host in _LOCAL_HOSTS:
            return
        raise ValueError("base_url must use HTTPS (HTTP only for localhost)")

    @staticmethod
    def _validate_settings(settings: "GmicloudSTTService.Settings") -> None:
        model = settings.model
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        language = settings.language
        if language is not None and not isinstance(language, (str, Language)):
            raise ValueError("language must be a Language, string, or None")
        if isinstance(language, str) and not language.strip():
            raise ValueError("language must not be empty")
        prompt = settings.prompt
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt must be at most {MAX_PROMPT_CHARS} characters")
        temperature = settings.temperature
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0 <= temperature <= 2
        ):
            raise ValueError("temperature must be a number between 0 and 2")
        max_tokens = settings.max_completion_tokens
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError("max_completion_tokens must be a positive integer")
        extra = settings.extra_payload
        if extra is None:
            extra = {}
        if not isinstance(extra, dict):
            raise TypeError("extra_payload must be a dict")
        for key in extra:
            if not isinstance(key, str) or key.lower() in _RESERVED_PAYLOAD_KEYS:
                raise ValueError(f"extra_payload field {key!r} is reserved")
        # The payload must stay JSON-serializable; check now so a bad
        # update fails here instead of mid-request.
        try:
            json.dumps(extra)
        except (TypeError, ValueError) as e:
            raise ValueError(f"extra_payload is not JSON-serializable: {e}") from e

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a settings delta after validating the result.

        The update is atomic: an invalid delta raises and leaves the
        current settings untouched. ``extra_payload`` is copied, so
        later mutation by the caller cannot change configured
        requests or smuggle in a reserved field.
        """
        if not isinstance(delta, self.Settings):
            raise TypeError("settings delta must be GmicloudSTTService.Settings")
        delta = copy.deepcopy(delta)
        if delta.extra_payload is None:
            delta.extra_payload = {}
        candidate = self._settings.copy()
        candidate.apply_update(delta)
        if candidate.extra_payload is None:
            candidate.extra_payload = {}
        self._validate_settings(candidate)
        return await super()._update_settings(delta)

    # -- service contract ----------------------------------------------

    def can_generate_metrics(self) -> bool:
        """Return True; segmented requests are timed per segment."""
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Language enum to the prompt-hint language code."""
        return language.value.lower()

    async def cleanup(self):
        """Close the HTTP session at teardown, unless caller-provided."""
        try:
            await super().cleanup()
        finally:
            if self._owns_session and self._session:
                await self._session.close()
                self._session = None

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: str | None = None
    ):
        """Record the final transcript for tracing and metrics."""
        await self.stop_processing_metrics()

    def _prompt_text(self) -> str:
        prompt = str(self._settings.prompt)
        language = self._settings.language
        if language:
            code = language.value if isinstance(language, Language) else str(language)
            prompt = f"{prompt} The speech language is {code}."
        return prompt

    def _build_payload(self, audio: bytes) -> dict[str, Any]:
        payload: dict[str, Any] = dict(self._settings.extra_payload or {})
        payload.update(
            {
                "model": self._settings.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self._prompt_text()},
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": base64.b64encode(audio).decode(),
                                    "format": "wav",
                                },
                            },
                        ],
                    }
                ],
                "temperature": float(self._settings.temperature),  # type: ignore[arg-type]
                "max_completion_tokens": self._settings.max_completion_tokens,
                "stream": False,
            }
        )
        return payload

    async def _read_bounded(self, resp: aiohttp.ClientResponse, limit: int) -> bytes:
        body = bytearray()
        async for chunk in resp.content.iter_chunked(64 * 1024):
            body.extend(chunk)
            if len(body) > limit:
                raise ValueError("GMI Cloud response exceeded size limit")
        return bytes(body)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe one WAV speech segment.

        Args:
            audio: WAV bytes for the segment, from the base class.

        Yields:
            One final ``TranscriptionFrame`` for non-empty speech, or
            exactly one ``ErrorFrame`` on failure, with the API key
            and audio data redacted. Empty transcripts yield nothing.
        """
        if not audio:
            return
        if len(audio) > MAX_AUDIO_BYTES:
            yield ErrorFrame(
                error=(
                    f"GMI Cloud STT segment too large: {len(audio)} bytes "
                    f"(limit {MAX_AUDIO_BYTES})"
                )
            )
            return
        try:
            await self.start_ttfb_metrics()
            await self.start_processing_metrics()
            if not self._session:
                self._session = aiohttp.ClientSession()
            payload = self._build_payload(audio)
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            timeout = aiohttp.ClientTimeout(total=self._timeout_secs)
            async with self._session.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=timeout,
                allow_redirects=False,
            ) as resp:
                if resp.status != 200:
                    raw = await self._read_bounded(resp, MAX_ERROR_BODY_BYTES)
                    detail = _redact(raw.decode(errors="replace"), self._api_key)
                    yield ErrorFrame(
                        error=f"GMI Cloud STT error ({resp.status}): {detail}"
                    )
                    return
                raw = await self._read_bounded(resp, MAX_RESPONSE_BYTES)
            data = json.loads(raw)
            choices = data.get("choices") if isinstance(data, dict) else None
            if not choices or not isinstance(choices, list):
                raise ValueError("GMI Cloud STT response had no choices")
            choice = choices[0] if isinstance(choices[0], dict) else {}
            finish_reason = choice.get("finish_reason")
            if finish_reason in ("length", "content_filter"):
                raise ValueError(
                    f"GMI Cloud STT transcript incomplete ({finish_reason})"
                )
            message = choice.get("message")
            if not isinstance(message, dict):
                raise ValueError("GMI Cloud STT response had no message")  # noqa: TRY004
            refusal = message.get("refusal")
            if isinstance(refusal, str) and refusal:
                raise ValueError(f"GMI Cloud STT model refused the request: {refusal}")
            text = _content_text(message.get("content")).strip()
            if len(text) > MAX_TRANSCRIPT_CHARS:
                raise ValueError("GMI Cloud STT transcript exceeded size limit")
            if not text:
                logger.debug("GMI Cloud STT returned an empty transcript")
                return
            language = self._settings.language
            frame_language: Language | None = None
            if isinstance(language, Language):
                frame_language = language
            elif isinstance(language, str):
                try:
                    frame_language = Language(language)
                except ValueError:
                    frame_language = None
            await self._handle_transcription(
                text, True, frame_language.value if frame_language else None
            )
            yield TranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                frame_language,
                result={
                    "model": data.get("model"),
                    "usage": data.get("usage"),
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one ErrorFrame per failure
            detail = _redact(str(e), self._api_key)
            yield ErrorFrame(error=f"GMI Cloud STT error: {detail}")
        finally:
            await self.stop_ttfb_metrics()
            await self.stop_processing_metrics()
