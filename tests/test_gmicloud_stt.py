# Copyright (c) 2026, Jayanng
#
# SPDX-License-Identifier: BSD-2-Clause

"""Unit tests for GmicloudSTTService with a fake HTTP session."""

import asyncio
import base64
import json

import pytest
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language

from pipecat_gmicloud_stt import GmicloudSTTService
from pipecat_gmicloud_stt.stt import MAX_AUDIO_BYTES, _content_text, _redact

WAV = b"RIFF" + b"\x00" * 100


class _FakeContent:
    def __init__(self, body: bytes):
        self._body = body

    async def iter_chunked(self, size):
        for offset in range(0, len(self._body), size):
            yield self._body[offset : offset + size]


class _FakeResponse:
    def __init__(self, status, body: bytes):
        self.status = status
        self.content = _FakeContent(body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeSession:
    def __init__(self, status=200, payload=None, raw=None, exc=None):
        self.status = status
        self.raw = raw if raw is not None else json.dumps(payload or {}).encode()
        self.exc = exc
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.exc:
            raise self.exc
        return _FakeResponse(self.status, self.raw)

    async def close(self):
        pass


def _ok_payload(text="The harbor lights came on."):
    return {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 68, "completion_tokens": 9},
    }


def _service(session=None, **kwargs):
    kwargs.setdefault("api_key", "test-key")
    if session is not None:
        kwargs["aiohttp_session"] = session
    return GmicloudSTTService(**kwargs)


async def _collect(service, audio=WAV):
    return [frame async for frame in service.run_stt(audio)]


def test_is_segmented_stt_service():
    assert issubclass(GmicloudSTTService, SegmentedSTTService)


def test_defaults():
    service = _service(_FakeSession())
    assert service._settings.model == "google/gemini-3.1-flash-lite-preview"
    assert service._settings.language is None
    assert service._settings.temperature == 0.0
    assert service.can_generate_metrics() is True


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("GMI_CLOUD_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GMI_CLOUD_API_KEY"):
        GmicloudSTTService()


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("GMI_CLOUD_API_KEY", "env-key")
    service = GmicloudSTTService(aiohttp_session=_FakeSession())
    assert service._api_key == "env-key"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.gmi-serving.com/v1",
        "https://user:pass@api.gmi-serving.com/v1",
        "https://api.gmi-serving.com/v1?x=1",
        "ftp://example.com",
        "",
    ],
)
def test_bad_base_url_rejected(base_url):
    with pytest.raises(ValueError):
        _service(_FakeSession(), base_url=base_url)


def test_localhost_http_allowed():
    service = _service(_FakeSession(), base_url="http://localhost:8080/v1/")
    assert service._base_url == "http://localhost:8080/v1"


@pytest.mark.parametrize(
    "settings",
    [
        GmicloudSTTService.Settings(model=""),
        GmicloudSTTService.Settings(prompt=""),
        GmicloudSTTService.Settings(prompt="x" * 10_001),
        GmicloudSTTService.Settings(temperature=3),
        GmicloudSTTService.Settings(temperature=float("nan")),
        GmicloudSTTService.Settings(max_completion_tokens=0),
        GmicloudSTTService.Settings(max_completion_tokens=True),
        GmicloudSTTService.Settings(extra_payload={"model": "x"}),
        GmicloudSTTService.Settings(extra_payload={"Authorization": "x"}),
        GmicloudSTTService.Settings(extra_payload={"ok": object()}),
    ],
)
def test_bad_settings_rejected(settings):
    with pytest.raises(ValueError):
        _service(_FakeSession(), settings=settings)


def test_deprecated_model_kwarg():
    with pytest.warns(DeprecationWarning):
        service = _service(_FakeSession(), model="some/model")
    assert service._settings.model == "some/model"


@pytest.mark.asyncio
async def test_run_stt_success_payload_shape():
    session = _FakeSession(payload=_ok_payload())
    service = _service(session)
    frames = await _collect(service)
    assert len(frames) == 1
    frame = frames[0]
    assert isinstance(frame, TranscriptionFrame)
    assert frame.text == "The harbor lights came on."
    assert frame.result == {
        "model": None,
        "usage": {"prompt_tokens": 68, "completion_tokens": 9},
    }
    url, kwargs = session.calls[0]
    assert url == "https://api.gmi-serving.com/v1/chat/completions"
    assert kwargs["allow_redirects"] is False
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    payload = kwargs["json"]
    assert payload["model"] == "google/gemini-3.1-flash-lite-preview"
    assert payload["stream"] is False
    content = payload["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "input_audio"
    assert content[1]["input_audio"]["format"] == "wav"
    assert base64.b64decode(content[1]["input_audio"]["data"]) == WAV


@pytest.mark.asyncio
async def test_language_prompt_hint_and_frame_language():
    session = _FakeSession(payload=_ok_payload("Bonjour."))
    service = _service(
        session,
        settings=GmicloudSTTService.Settings(language=Language.FR),
    )
    frames = await _collect(service)
    assert frames[0].language == Language.FR
    prompt = session.calls[0][1]["json"]["messages"][0]["content"][0]["text"]
    assert "fr" in prompt


@pytest.mark.asyncio
async def test_empty_transcript_yields_nothing():
    session = _FakeSession(payload=_ok_payload("   "))
    frames = await _collect(_service(session))
    assert frames == []


@pytest.mark.asyncio
async def test_empty_audio_yields_nothing_and_no_call():
    session = _FakeSession(payload=_ok_payload())
    frames = await _collect(_service(session), audio=b"")
    assert frames == []
    assert session.calls == []


@pytest.mark.asyncio
async def test_oversized_segment_refused():
    session = _FakeSession(payload=_ok_payload())
    frames = await _collect(_service(session), audio=b"x" * (MAX_AUDIO_BYTES + 1))
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert session.calls == []


@pytest.mark.asyncio
async def test_http_error_redacts_key_and_audio():
    blob = base64.b64encode(b"a" * 300).decode()
    session = _FakeSession(
        status=401,
        raw=f'{{"error":"bad key test-key Bearer abc123 {blob}"}}'.encode(),
    )
    frames = await _collect(_service(session))
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "401" in frames[0].error
    assert "test-key" not in frames[0].error
    assert "abc123" not in frames[0].error
    assert blob not in frames[0].error


@pytest.mark.asyncio
async def test_malformed_json_yields_error_frame():
    session = _FakeSession(raw=b"not json")
    frames = await _collect(_service(session))
    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)


@pytest.mark.asyncio
async def test_no_choices_yields_error_frame():
    session = _FakeSession(payload={"choices": []})
    frames = await _collect(_service(session))
    assert isinstance(frames[0], ErrorFrame)


@pytest.mark.asyncio
async def test_refusal_yields_error_frame():
    payload = {
        "choices": [{"message": {"content": [{"type": "refusal", "refusal": "no"}]}}]
    }
    frames = await _collect(_service(_FakeSession(payload=payload)))
    assert isinstance(frames[0], ErrorFrame)
    assert "refused" in frames[0].error


@pytest.mark.asyncio
async def test_content_parts_text_only():
    payload = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "reasoning", "text": "secret thoughts"},
                        {"type": "text", "text": "world."},
                    ],
                    "reasoning_content": "more thoughts",
                }
            }
        ]
    }
    frames = await _collect(_service(_FakeSession(payload=payload)))
    assert frames[0].text == "Hello world."


@pytest.mark.asyncio
async def test_network_exception_yields_error_frame():
    session = _FakeSession(exc=ConnectionError("boom test-key"))
    frames = await _collect(_service(session))
    assert isinstance(frames[0], ErrorFrame)
    assert "test-key" not in frames[0].error


@pytest.mark.asyncio
async def test_cancellation_propagates():
    class _SlowSession(_FakeSession):
        def post(self, url, **kwargs):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _collect(_service(_SlowSession()))


@pytest.mark.asyncio
async def test_extra_payload_merged_but_service_fields_win():
    session = _FakeSession(payload=_ok_payload())
    service = _service(
        session,
        settings=GmicloudSTTService.Settings(extra_payload={"seed": 7}),
    )
    await _collect(service)
    payload = session.calls[0][1]["json"]
    assert payload["seed"] == 7
    assert payload["model"] == "google/gemini-3.1-flash-lite-preview"


@pytest.mark.asyncio
async def test_runtime_update_atomic_on_invalid():
    service = _service(_FakeSession())
    before = service._settings.model
    with pytest.raises(ValueError):
        await service._update_settings(
            GmicloudSTTService.Settings(model="ok/model", temperature=99)
        )
    assert service._settings.model == before


@pytest.mark.asyncio
async def test_runtime_update_applies():
    service = _service(_FakeSession())
    await service._update_settings(
        GmicloudSTTService.Settings(model="other/model", language=Language.ES)
    )
    assert service._settings.model == "other/model"
    assert service._settings.language == "es"


@pytest.mark.asyncio
async def test_update_wrong_type_raises():
    service = _service(_FakeSession())
    with pytest.raises(TypeError):
        await service._update_settings(object())  # type: ignore[arg-type]


def test_language_to_service_language():
    service = _service(_FakeSession())
    assert service.language_to_service_language(Language.EN_US) == "en-us"


def test_redact_truncates():
    assert len(_redact("x" * 1000, "k")) <= 503


def test_content_text_string():
    assert _content_text("hi") == "hi"
    assert _content_text(None) == ""


@pytest.mark.asyncio
async def test_truncated_transcript_yields_error_frame():
    payload = {"choices": [{"message": {"content": "half"}, "finish_reason": "length"}]}
    frames = await _collect(_service(_FakeSession(payload=payload)))
    assert isinstance(frames[0], ErrorFrame)
    assert "incomplete" in frames[0].error


@pytest.mark.asyncio
async def test_string_refusal_yields_error_frame():
    payload = {
        "choices": [
            {"message": {"content": "", "refusal": "no"}, "finish_reason": "stop"}
        ]
    }
    frames = await _collect(_service(_FakeSession(payload=payload)))
    assert isinstance(frames[0], ErrorFrame)
    assert "refused" in frames[0].error
