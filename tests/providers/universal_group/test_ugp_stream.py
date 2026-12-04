"""Tests for the stream of the Universal Group Player."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from music_assistant_models.enums import ContentType
from music_assistant_models.media_items import AudioFormat

from music_assistant.controllers.streams.constants import output_pacing_args
from music_assistant.providers.universal_group.ugp_stream import UGPStream

PCM_FORMAT = AudioFormat(
    content_type=ContentType.PCM_F32LE, sample_rate=44100, bit_depth=32, channels=2
)
# the audio of a stream, one recognisable chunk after the other
CHUNKS = [bytes([number]) * 8 for number in range(40)]


def _stream_of(audio_source: AsyncGenerator[bytes]) -> UGPStream:
    """Return a group stream of an audio source."""
    return UGPStream(
        audio_source=audio_source,
        audio_format=PCM_FORMAT,
        base_pcm_format=PCM_FORMAT,
        queue_id="q",
        session_id="s",
    )


async def _paced(chunks: list[bytes], hold: asyncio.Event | None = None) -> AsyncGenerator[bytes]:
    """
    Yield chunks at the pace of playback.

    :param chunks: The chunks to yield.
    :param hold: Wait for this event before the first chunk, if given.
    """
    if hold is not None:
        await hold.wait()
    for chunk in chunks:
        await asyncio.sleep(STREAM_CHUNK_SECONDS)
        yield chunk


@contextmanager
def _runner_hands_the_source_over() -> Iterator[None]:
    """Let the runner of a group stream hand its source to the subscribers as it comes."""

    async def fake_ffmpeg_stream(**kwargs: Any) -> AsyncGenerator[bytes]:
        async for chunk in kwargs["audio_input"]:
            yield chunk

    with patch(
        "music_assistant.providers.universal_group.ugp_stream.get_ffmpeg_stream",
        fake_ffmpeg_stream,
    ):
        yield


async def test_ugp_stream_is_paced_like_the_flow_stream() -> None:
    """
    The group stream is one continuous stream fanned out to all members.

    Its source is the raw PCM queue flow, which carries no pacing of its own, so this
    ffmpeg is the single pacing point and takes the flow route's realtime pace.
    """
    recorded: dict[str, Any] = {}
    pcm_format = AudioFormat(
        content_type=ContentType.PCM_F32LE,
        sample_rate=44100,
        bit_depth=32,
        channels=2,
    )

    async def fake_ffmpeg_stream(**kwargs: Any) -> AsyncGenerator[bytes]:
        recorded.update(kwargs)
        yield b"\x00" * 16

    async def audio_source() -> AsyncGenerator[bytes]:
        yield b"\x00" * 16

    stream = UGPStream(
        audio_source=audio_source(),
        audio_format=pcm_format,
        base_pcm_format=pcm_format,
        queue_id="q",
        session_id="s",
    )
    with patch(
        "music_assistant.providers.universal_group.ugp_stream.get_ffmpeg_stream",
        fake_ffmpeg_stream,
    ):
        chunks = [chunk async for chunk in stream.subscribe_raw()]

    assert chunks == [b"\x00" * 16]
    assert recorded["extra_input_args"] == output_pacing_args()
