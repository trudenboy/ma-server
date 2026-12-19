"""
Tests for StreamsAudio.get_media_stream.

The ffmpeg input arguments and process, the length it measures, the stream slots of music
providers and the restarts of a radio station.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
from collections.abc import AsyncGenerator, Callable
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from music_assistant_models.enums import ContentType, MediaType, ProviderType, StreamType
from music_assistant_models.errors import AudioError, ProviderUnavailableError
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.queue_item import QueueItem
from music_assistant_models.streamdetails import MultiPartPath, StreamDetails

import music_assistant.controllers.streams.audio as audio_mod
from music_assistant.controllers.streams.audio import StreamsAudio
from music_assistant.controllers.streams.audio_buffer import AudioBuffer
from music_assistant.controllers.streams.constants import (
    HLS_RADIO_INPUT_BURST,
    HLS_RADIO_INPUT_CATCHUP,
    HLS_RADIO_SEGMENT_RETRIES,
    LIVE_SOURCE_INPUT_BURST,
    RADIO_BUFFER_SIZE,
    STREAMDETAILS_INBAND_TITLE_HANDOFF_KEY,
    STREAMDETAILS_INBAND_TITLE_KEY,
)
from music_assistant.controllers.streams.controller import StreamsController
from music_assistant.controllers.streams.errors import RadioStreamRefusedError
from music_assistant.controllers.streams.file_stream import PRECISE_LENGTH_MARGIN, declared_frames
from music_assistant.controllers.streams.inband_titles import (
    apply_heard_inband_title,
    record_inband_title,
)
from music_assistant.controllers.streams.source_length import (
    apply_measured_duration,
    delivered_media_covers_item,
    take_source_length,
)
from music_assistant.helpers.audio import (
    HTTP_HEADERS,
    get_measured_duration,
    store_measured_duration,
)
from music_assistant.helpers.mp3 import NO_SEEK_HINTS, Mp3SeekHints
from music_assistant.models.music_provider import MusicProvider, ProviderStreamLimitError
from tests.common import use_real_create_task

# input args a provider may attach to its StreamDetails (podcastfeed does exactly this).
# Kept as a tuple so the tests below can never assert against a mutated expectation.
_PROVIDER_INPUT_ARGS = ("-user_agent", "Test/1.0")


class _FakeFFMpeg:
    """FFMpeg test double that records the arguments it was constructed with."""

    last_instance: _FakeFFMpeg | None = None
    # exit code the process is reaped with; None while it is still running
    exit_code: int = 0

    def __init__(
        self,
        *,
        audio_input: object,
        input_format: AudioFormat,
        extra_input_args: list[str] | None = None,
        **_kwargs: Any,
    ) -> None:
        self.audio_input = audio_input
        self.extra_input_args = extra_input_args
        # Tests inspect the original `input_format` AudioFormat passed in to confirm
        # which one the controller picked.
        self.input_format = input_format
        self.parsed_duration: float | None = None
        self.duration_estimated = False
        # mirrors the real FFMpeg: unset while the process runs, filled in on reap
        self.returncode: int | None = None
        self.log_history: list[str] = []
        self.proc = MagicMock(pid=1234)
        self.stdin_feeder_exception: Exception | None = None
        # records which teardown the stream picked: a clean end drains, anything
        # else kills outright
        self.torn_down_via: str | None = None
        type(self).last_instance = self

    async def start(self) -> None:
        """Start nothing: the audio comes from `iter_chunked`."""

    async def iter_chunked(self, _chunk_size: int) -> AsyncGenerator[bytes]:
        yield b"\x00\x01" * 256

    async def wait_with_timeout(self, _timeout: float) -> None:
        self.returncode = self.exit_code

    async def close(self) -> None:
        self.torn_down_via = "close"
        self.returncode = self.exit_code

    async def kill(self) -> None:
        self.torn_down_via = "kill"
        self.returncode = -9


class _FakeCache:
    """Cache double that keeps what is stored in it and counts the writes."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, int, str], Any] = {}
        self.writes = 0

    async def get(self, key: str, provider: str = "default", category: int = 0) -> Any:
        return self.entries.get((provider, category, key))

    async def set(
        self, key: str, data: Any, provider: str = "default", category: int = 0, **_kwargs: Any
    ) -> None:
        self.entries[(provider, category, key)] = data
        self.writes += 1


class _FakeProbe:
    """Stand-in for the remote MP3 probe that records the URLs and headers it is asked for."""

    def __init__(self) -> None:
        self.result: Mp3SeekHints | None = NO_SEEK_HINTS
        self.calls: list[tuple[str, dict[str, str]]] = []

    async def __call__(
        self, _http_session: object, url: str, headers: dict[str, str]
    ) -> Mp3SeekHints | None:
        self.calls.append((url, headers))
        return self.result


@pytest.fixture(autouse=True)
def mp3_probe(monkeypatch: pytest.MonkeyPatch) -> _FakeProbe:
    """Keep every test off the network: the probe finds nothing unless a test says so."""
    probe = _FakeProbe()
    monkeypatch.setattr(audio_mod, "probe_mp3_seek_hints", probe)
    return probe


@pytest.fixture
def patch_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> type[_FakeFFMpeg]:
    """Swap the real FFMpeg in the streams.audio module for the fake."""
    _FakeFFMpeg.last_instance = None
    monkeypatch.setattr(audio_mod, "FFMpeg", _FakeFFMpeg)
    return _FakeFFMpeg


@pytest.fixture
def patch_two_minute_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> type[_TwoMinuteFFMpeg]:
    """Swap the real FFMpeg for the fake that emits a fixed amount of audio."""
    _TwoMinuteFFMpeg.last_instance = None
    monkeypatch.setattr(audio_mod, "FFMpeg", _TwoMinuteFFMpeg)
    return _TwoMinuteFFMpeg


def _make_audio_controller() -> StreamsAudio:
    """Build a StreamsAudio with just enough mass scaffolding to run get_media_stream."""
    audio = StreamsAudio(MagicMock())
    audio.mass.cache = cast("Any", _FakeCache())
    use_real_create_task(audio.mass)
    return audio


def _cache_of(audio: StreamsAudio) -> _FakeCache:
    """Return the cache double of an audio controller from `_make_audio_controller`."""
    return cast("_FakeCache", audio.mass.cache)


def _make_pcm_format() -> AudioFormat:
    return AudioFormat(
        content_type=ContentType.PCM_S16LE,
        codec_type=ContentType.PCM_S16LE,
        sample_rate=44100,
        bit_depth=16,
        channels=2,
    )


_PCM_SAMPLE_SIZE = _make_pcm_format().pcm_sample_size


def _make_streamdetails(
    *,
    audio_format: AudioFormat,
    decoded_audio_format: AudioFormat | None = None,
    extra_input_args: list[str] | None = None,
) -> StreamDetails:
    return StreamDetails(
        provider="test_provider",
        item_id="main",
        audio_format=audio_format,
        decoded_audio_format=decoded_audio_format,
        media_type=MediaType.AUDIO_SOURCE,
        stream_type=StreamType.NAMED_PIPE,
        path="/tmp/fake-fifo",  # noqa: S108
        extra_input_args=extra_input_args or [],
    )


_PCM_SAMPLE_SIZE = _make_pcm_format().pcm_sample_size


async def _drain(gen: AsyncGenerator[bytes]) -> None:
    async for _ in gen:
        pass


def _recording_multi_file_stream() -> tuple[Any, list[int]]:
    """
    Build a stand-in for the concat stream plus the list of seek positions it received.

    Avoids a real ffmpeg process and temp file while still proving the seek was
    handed off to the source rather than applied through the -ss argument.
    """
    received_seeks: list[int] = []

    async def _empty_stream() -> AsyncGenerator[bytes]:
        yield b""

    # record on call rather than on first iteration: the FFMpeg double never
    # consumes the generator it is handed, so its body would never run
    def _fake_stream(
        _streamdetails: StreamDetails, seek_position: int = 0
    ) -> AsyncGenerator[bytes]:
        received_seeks.append(seek_position)
        return _empty_stream()

    return _fake_stream, received_seeks


class _TwoMinuteFFMpeg(_FakeFFMpeg):
    """FFMpeg double that emits exactly two minutes of PCM at the format below."""

    seconds_emitted = 120
    reported_duration: float | None = None
    reported_duration_estimated = False

    async def iter_chunked(self, _chunk_size: int) -> AsyncGenerator[bytes]:
        self.parsed_duration = self.reported_duration
        self.duration_estimated = self.reported_duration_estimated
        for _ in range(self.seconds_emitted):
            yield b"\x00" * _PCM_SAMPLE_SIZE


class _TrackFFMpeg(_TwoMinuteFFMpeg):
    """FFMpeg double that emits a track of 215.487 seconds."""

    seconds_emitted = 215

    async def iter_chunked(self, _chunk_size: int) -> AsyncGenerator[bytes]:
        async for chunk in super().iter_chunked(_chunk_size):
            yield chunk
        yield b"\x00" * (round(0.487 * 44100) * _PCM_SAMPLE_SIZE // 44100)


class _AlreadyExitedFFMpeg(_FakeFFMpeg):
    """FFMpeg double whose process exited with an error code before teardown."""

    exit_code = 1


class _FailingStartFFMpeg(_FakeFFMpeg):
    """FFMpeg double that fails while opening its source."""

    async def start(self) -> None:
        """Fail source startup."""
        raise RuntimeError("source failed")


class _FeederErrorFFMpeg(_FakeFFMpeg):
    """FFMpeg double whose input feeder failed before producing PCM."""

    error: Exception

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.stdin_feeder_exception = self.error

    async def iter_chunked(self, _chunk_size: int) -> AsyncGenerator[bytes]:
        """Yield no PCM after the feeder failure."""
        if _chunk_size < 0:
            yield b""


class _SourceConsumingFFMpeg(_FakeFFMpeg):
    """FFMpeg double that consumes its generator input before ending stdout."""

    async def iter_chunked(self, _chunk_size: int) -> AsyncGenerator[bytes]:
        """Yield source bytes and record a source failure like the real feeder."""
        assert isinstance(self.audio_input, AsyncGenerator)
        try:
            async for chunk in self.audio_input:
                yield chunk
        except Exception as err:  # noqa: BLE001 - records any source failure like the real feeder
            self.stdin_feeder_exception = err


class _LimitedProvider(MusicProvider):
    """Music provider with one source-stream slot."""

    @property
    def max_concurrent_streams(self) -> int:
        """Return one source-stream slot."""
        return 1

    def get_audio_stream(
        self, _streamdetails: StreamDetails, seek_position: int = 0
    ) -> AsyncGenerator[bytes]:
        """Yield a custom source chunk."""
        del seek_position

        async def _source() -> AsyncGenerator[bytes]:
            yield b"source"

        return _source()


def _limited_provider() -> _LimitedProvider:
    """Build a one-slot music provider."""
    mass = MagicMock()
    manifest = MagicMock()
    manifest.type = ProviderType.MUSIC
    manifest.domain = "limited"
    manifest.name = "Limited"
    config = MagicMock()
    config.name = "Limited"
    config.instance_id = "limited--1"
    config.get_value.return_value = "GLOBAL"
    provider = _LimitedProvider(mass, manifest, config)
    # a provider that can serve a stream is a loaded one
    provider.available = True
    return provider


def _provider_http_streamdetails(provider: MusicProvider) -> StreamDetails:
    """Build HTTP stream details owned by the given provider."""
    return StreamDetails(
        provider=provider.instance_id,
        item_id="track-1",
        audio_format=AudioFormat(content_type=ContentType.MP3),
        media_type=MediaType.TRACK,
        stream_type=StreamType.HTTP,
        path="http://test.invalid/track.mp3",
    )


def _multi_part_streamdetails(duration: int = 3600) -> StreamDetails:
    """Build StreamDetails for a multi-file audiobook of two 30 minute parts."""
    return StreamDetails(
        provider="test_provider",
        item_id="audiobook-1",
        audio_format=AudioFormat(content_type=ContentType.MP3),
        media_type=MediaType.AUDIOBOOK,
        stream_type=StreamType.HTTP,
        path=[
            MultiPartPath(path="http://test.invalid/part-1.mp3", duration=1800),
            MultiPartPath(path="http://test.invalid/part-2.mp3", duration=1800),
        ],
        duration=duration,
        can_seek=True,
        allow_seek=True,
    )


@pytest.mark.asyncio
async def test_get_media_stream_prefers_decoded_audio_format(
    patch_ffmpeg: type[_FakeFFMpeg],
) -> None:
    """When decoded_audio_format is set, ffmpeg receives that as input_format."""
    source_format = AudioFormat(
        content_type=ContentType.OGG,
        codec_type=ContentType.VORBIS,
        sample_rate=44100,
        bit_depth=16,
        channels=2,
        bit_rate=320,
    )
    decoded_format = AudioFormat(
        content_type=ContentType.PCM_S16LE,
        codec_type=ContentType.PCM_S16LE,
        sample_rate=44100,
        bit_depth=16,
        channels=2,
    )
    streamdetails = _make_streamdetails(
        audio_format=source_format, decoded_audio_format=decoded_format
    )

    audio = _make_audio_controller()
    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format()))

    assert patch_ffmpeg.last_instance is not None
    assert patch_ffmpeg.last_instance.input_format is decoded_format


@pytest.mark.asyncio
async def test_get_media_stream_falls_back_to_audio_format(
    patch_ffmpeg: type[_FakeFFMpeg],
) -> None:
    """When decoded_audio_format is not set, ffmpeg receives audio_format as input_format."""
    source_format = AudioFormat(
        content_type=ContentType.FLAC,
        codec_type=ContentType.FLAC,
        sample_rate=44100,
        bit_depth=16,
        channels=2,
    )
    streamdetails = _make_streamdetails(audio_format=source_format)

    audio = _make_audio_controller()
    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format()))

    assert patch_ffmpeg.last_instance is not None
    assert patch_ffmpeg.last_instance.input_format is source_format


def _write_tone(path: Path, *encode_args: str) -> Path:
    """
    Write a second of a 48 kHz stereo tone with ffmpeg.

    :param path: Where to write the tone.
    :param encode_args: The ffmpeg output arguments that set its format.
    """
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:duration=1:sample_rate=48000",
            "-ac",
            "2",
            *encode_args,
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _local_file_streamdetails(
    path: Path, audio_format: AudioFormat, decoded_audio_format: AudioFormat | None = None
) -> StreamDetails:
    """Build the StreamDetails of a track in a local file."""
    return StreamDetails(
        provider="test_provider",
        item_id="tone",
        audio_format=audio_format,
        decoded_audio_format=decoded_audio_format,
        media_type=MediaType.TRACK,
        stream_type=StreamType.LOCAL_FILE,
        path=str(path),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("ffmpeg_version_checked")
async def test_get_media_stream_puts_the_format_ffmpeg_detects_on_the_stream_details(
    tmp_path: Path,
) -> None:
    """The codec and sample rate ffmpeg reads from the source land on the stream details."""
    streamdetails = _local_file_streamdetails(
        _write_tone(tmp_path / "tone.flac", "-c:a", "flac"),
        AudioFormat(content_type=ContentType.FLAC),
    )

    await _drain(_make_audio_controller().get_media_stream(streamdetails, _make_pcm_format()))

    assert streamdetails.audio_format.codec_type == ContentType.FLAC
    assert streamdetails.audio_format.sample_rate == 48000


@pytest.mark.asyncio
@pytest.mark.usefixtures("ffmpeg_version_checked")
async def test_get_media_stream_keeps_the_source_codec_of_audio_a_provider_decoded(
    tmp_path: Path,
) -> None:
    """What ffmpeg detects in audio a provider decoded lands on the decoded format only."""
    source_format = AudioFormat(content_type=ContentType.OGG, codec_type=ContentType.VORBIS)
    decoded_format = AudioFormat(content_type=ContentType.PCM_S16LE, sample_rate=48000)
    streamdetails = _local_file_streamdetails(
        _write_tone(tmp_path / "tone.pcm", "-f", "s16le"), source_format, decoded_format
    )

    await _drain(_make_audio_controller().get_media_stream(streamdetails, _make_pcm_format()))

    assert source_format.codec_type == ContentType.VORBIS
    assert decoded_format.codec_type == ContentType.PCM_S16LE


@pytest.mark.asyncio
async def test_get_media_stream_stores_measured_duration_for_full_playthrough(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """A multi-file item of unknown length gets its measured duration stored."""
    streamdetails = _multi_part_streamdetails(duration=0)
    audio = _make_audio_controller()
    fake_stream, _ = _recording_multi_file_stream()
    monkeypatch.setattr(audio, "get_multi_file_stream", fake_stream)

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format()))

    assert streamdetails.duration == patch_two_minute_ffmpeg.seconds_emitted


@pytest.mark.asyncio
async def test_get_media_stream_keeps_duration_when_the_source_stops_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source that ends mid-item must not shrink the item's own length to it."""
    streamdetails = _multi_part_streamdetails()
    audio = _make_audio_controller()
    fake_stream, _ = _recording_multi_file_stream()
    monkeypatch.setattr(audio, "get_multi_file_stream", fake_stream)
    monkeypatch.setattr(audio_mod, "FFMpeg", _TwoMinuteFFMpeg)

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format()))

    # the fake source delivered two minutes of a one hour book
    assert streamdetails.duration == 3600


@pytest.mark.asyncio
async def test_get_media_stream_keeps_duration_when_the_source_reports_more_than_it_served(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """A source announcing the whole item but ending after two minutes did not finish."""
    streamdetails = _seekable_streamdetails()
    monkeypatch.setattr(patch_two_minute_ffmpeg, "reported_duration", 3600)
    audio = _make_audio_controller()

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format()))

    assert streamdetails.duration == 3600


@pytest.mark.asyncio
async def test_get_media_stream_corrects_a_declared_length_the_source_never_had(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """A source that served everything it reports corrects a declared length that was too long."""
    streamdetails = _seekable_streamdetails()
    monkeypatch.setattr(patch_two_minute_ffmpeg, "reported_duration", 120)
    audio = _make_audio_controller()

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format()))

    assert streamdetails.duration == 120


@pytest.mark.asyncio
async def test_get_media_stream_corrects_a_declared_length_after_ffmpeg_seeked(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """Resuming an item that is shorter than declared still corrects its length."""
    streamdetails = _seekable_streamdetails()
    # unlike an MP3, a FLAC file is sought exactly
    streamdetails.audio_format = AudioFormat(content_type=ContentType.FLAC)
    monkeypatch.setattr(patch_two_minute_ffmpeg, "reported_duration", 180)
    audio = _make_audio_controller()

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format(), seek_position=60))

    assert patch_two_minute_ffmpeg.last_instance is not None
    assert "-ss" in (patch_two_minute_ffmpeg.last_instance.extra_input_args or [])
    # 60 s skipped plus the two minutes ffmpeg delivered is all the 180 s source has
    assert streamdetails.duration == 180


@pytest.mark.asyncio
async def test_get_media_stream_keeps_duration_when_ffmpeg_seeked_into_a_source_that_stopped(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """A resumed source that stops before the end it announced keeps the declared length."""
    streamdetails = _seekable_streamdetails()
    # unlike an MP3, a FLAC file is sought exactly
    streamdetails.audio_format = AudioFormat(content_type=ContentType.FLAC)
    monkeypatch.setattr(patch_two_minute_ffmpeg, "reported_duration", 3600)
    audio = _make_audio_controller()

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format(), seek_position=60))

    assert patch_two_minute_ffmpeg.last_instance is not None
    extra_input_args = patch_two_minute_ffmpeg.last_instance.extra_input_args or []
    assert "-ss" in extra_input_args
    assert "+fastseek" not in extra_input_args
    assert streamdetails.duration == 3600


@pytest.mark.asyncio
async def test_get_media_stream_keeps_duration_when_ffmpeg_fast_seeks_an_mp3_by_itself(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """Ffmpeg fast-seeks a remote MP3 whether or not the probe found hints for it."""
    streamdetails = _seekable_streamdetails()
    monkeypatch.setattr(patch_two_minute_ffmpeg, "reported_duration", 3600)
    audio = _make_audio_controller()

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format(), seek_position=3500))

    assert streamdetails.duration == 3600


@pytest.mark.asyncio
async def test_get_media_stream_keeps_duration_when_the_seek_only_lands_approximately(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
    mp3_probe: _FakeProbe,
) -> None:
    """A fast seek may land anywhere, so what follows it says nothing about the length."""
    streamdetails = _seekable_streamdetails()
    mp3_probe.result = Mp3SeekHints(True, 0)
    monkeypatch.setattr(patch_two_minute_ffmpeg, "reported_duration", 3600)
    audio = _make_audio_controller()

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format(), seek_position=3500))

    assert patch_two_minute_ffmpeg.last_instance is not None
    assert "+fastseek" in (patch_two_minute_ffmpeg.last_instance.extra_input_args or [])
    assert streamdetails.duration == 3600


@pytest.mark.asyncio
async def test_get_media_stream_stores_measured_duration_that_ends_a_little_short(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """A declared length a second too long is still corrected to what the source served."""
    streamdetails = _multi_part_streamdetails(duration=120)
    monkeypatch.setattr(patch_two_minute_ffmpeg, "seconds_emitted", 119)
    audio = _make_audio_controller()
    fake_stream, _ = _recording_multi_file_stream()
    monkeypatch.setattr(audio, "get_multi_file_stream", fake_stream)

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format()))

    # inside the tolerance, so the delivery stands in for the item's length
    assert streamdetails.duration == 119


@pytest.mark.asyncio
async def test_get_media_stream_keeps_duration_when_multi_file_seek_is_delegated(
    monkeypatch: pytest.MonkeyPatch,
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """Resuming a multi-file audiobook must not shrink its duration to the remainder."""
    streamdetails = _multi_part_streamdetails()
    audio = _make_audio_controller()
    fake_stream, received_seeks = _recording_multi_file_stream()
    monkeypatch.setattr(audio, "get_multi_file_stream", fake_stream)

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format(), seek_position=1800))

    # the concat stream consumes the seek itself, which clears the local seek
    # position before the duration writeback runs at the end of the stream
    assert received_seeks == [1800]
    assert patch_two_minute_ffmpeg.last_instance is not None
    assert "-ss" not in (patch_two_minute_ffmpeg.last_instance.extra_input_args or [])
    assert streamdetails.duration == 3600


@pytest.mark.asyncio
async def test_get_multi_file_stream_starts_in_the_part_that_holds_the_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A book of several parts is read from the part that holds the position, at its offset."""
    concat_inputs: list[tuple[str, list[str]]] = []

    async def _ffmpeg_stream(
        *, audio_input: str, extra_input_args: list[str], **_kwargs: Any
    ) -> AsyncGenerator[bytes]:
        # the list of the parts to read is removed once the stream ends
        concat_inputs.append((Path(audio_input).read_text(), extra_input_args))
        yield b""

    monkeypatch.setattr(audio_mod, "get_ffmpeg_stream", _ffmpeg_stream)

    await _drain(_make_audio_controller().get_multi_file_stream(_multi_part_streamdetails(), 2000))

    # 2000 s into a book of two parts of 1800 s is 200 s into the second part, which ffmpeg
    # opens at that point
    [(parts, input_args)] = concat_inputs
    assert parts == (
        "file 'http://test.invalid/part-2.mp3'\ninpoint 200\noption ignore_chapters 1\n"
    )
    assert "-ss" not in input_args


@pytest.mark.asyncio
async def test_get_multi_file_stream_reads_up_to_a_position_its_parts_cannot_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without part durations, ffmpeg reads the book up to the position instead."""
    concat_inputs: list[tuple[str, list[str]]] = []

    async def _ffmpeg_stream(
        *, audio_input: str, extra_input_args: list[str], **_kwargs: Any
    ) -> AsyncGenerator[bytes]:
        concat_inputs.append((Path(audio_input).read_text(), extra_input_args))
        yield b""

    monkeypatch.setattr(audio_mod, "get_ffmpeg_stream", _ffmpeg_stream)
    streamdetails = _multi_part_streamdetails()
    assert isinstance(streamdetails.path, list)
    for part in streamdetails.path:
        part.duration = None

    await _drain(_make_audio_controller().get_multi_file_stream(streamdetails, 2000))

    # the position may lie past the first part, which an in point can't reach
    [(parts, input_args)] = concat_inputs
    assert "inpoint" not in parts
    assert input_args[-2:] == ["-ss", "2000"]


@pytest.mark.asyncio
async def test_get_media_stream_keeps_duration_when_provider_seek_is_delegated(
    patch_two_minute_ffmpeg: type[_TwoMinuteFFMpeg],
) -> None:
    """A seekable provider stream must not shrink its duration to the remainder either."""
    streamdetails = StreamDetails(
        provider="test_provider",
        item_id="track-1",
        audio_format=AudioFormat(content_type=ContentType.OGG),
        media_type=MediaType.TRACK,
        stream_type=StreamType.CUSTOM,
        duration=240,
        can_seek=True,
        allow_seek=True,
    )
    audio = _make_audio_controller()
    provider = cast("MagicMock", audio.mass).get_provider.return_value

    await _drain(audio.get_media_stream(streamdetails, _make_pcm_format(), seek_position=90))

    # a provider that can seek receives the position and the local one is cleared,
    # so only the remaining audio reaches ffmpeg
    provider.get_audio_stream.assert_called_once_with(streamdetails, seek_position=90)
    assert patch_two_minute_ffmpeg.last_instance is not None
    assert "-ss" not in (patch_two_minute_ffmpeg.last_instance.extra_input_args or [])
    assert streamdetails.duration == 240
