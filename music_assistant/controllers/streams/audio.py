"""
Audio streaming helpers that interact with core controllers and providers.

This module contains all audio stream acquisition and processing functions
that need access to the MusicAssistant instance. Generic audio utilities
that do not need controller interaction live in helpers/audio.py.
"""

from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import time
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, Callable, Iterable, Sequence
from contextlib import aclosing, asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import aiofiles
import aiofiles.os
import aiohttp
import shortuuid
from aiohttp import ClientConnectorSSLError, ClientTimeout
from music_assistant_models.dsp import DSPConfig, DSPDetails, DSPState
from music_assistant_models.enums import (
    ContentType,
    CrossfadeMode,
    MediaType,
    PlayerFeature,
    PlayerType,
    ProviderType,
    SpeakerChannel,
    StreamType,
    VolumeNormalizationMode,
)
from music_assistant_models.errors import (
    AudioError,
    InvalidDataError,
    MediaNotFoundError,
    MusicAssistantError,
    ProviderUnavailableError,
    QueueEmpty,
    RateLimited,
    ResourceTemporarilyUnavailable,
    RetriesExhausted,
)
from music_assistant_models.media_items import Album, AudioFormat, Playlist, Track
from music_assistant_models.player_queue import PlayLogEntry
from music_assistant_models.streamdetails import MultiPartPath, StreamMetadata

from music_assistant.constants import (
    CONF_CROSSFADE_DURATION,
    CONF_CROSSOVER_FREQUENCY,
    CONF_ENTRY_CROSSFADE_DIFFERENT_SAMPLE_RATES,
    CONF_ENTRY_VOLUME_NORMALIZATION_TARGET,
    CONF_OUTPUT_CHANNELS,
    CONF_SAMPLE_RATES,
    CONF_SMART_FADES_MODE,
    CONF_VOLUME_NORMALIZATION_FIXED_GAIN_RADIO,
    CONF_VOLUME_NORMALIZATION_FIXED_GAIN_TRACKS,
    CONF_VOLUME_NORMALIZATION_RADIO,
    CONF_VOLUME_NORMALIZATION_TARGET,
    INTERNAL_PCM_FORMAT,
    LOUDNESS_MEASUREMENT_MIN_LUFS,
    MASS_LOGGER_NAME,
    RADIO_STREAM_READ_TIMEOUT,
    STREAM_STALL_TIMEOUT,
    STREAM_START_TIMEOUT,
    VERBOSE_LOG_LEVEL,
)
from music_assistant.controllers.streams.audio_buffer import AudioBuffer
from music_assistant.controllers.streams.audio_processing import (
    AudioOutputPlan,
    get_normalization_details,
)
from music_assistant.controllers.streams.constants import (
    CACHE_CATEGORY_NO_TRACK_MATCH,
    CACHE_CATEGORY_RESOLVED_RADIO_URL,
    CACHE_PROVIDER,
    CONF_ALLOW_CROSSFADE_SAME_ALBUM,
    DEFAULT_VOLUME_NORMALIZATION_MODE,
    ICY_PLACEHOLDER_IMAGE_URLS,
    NORMALIZATION_LIMITER_CEILING_DB,
    OUTCOME_ONLY_NORMALIZATION_MODES,
    STREAM_SLOT_MATCH_TIMEOUT,
    STREAM_SLOT_PLAYBACK_WAIT_TIMEOUT,
    STREAM_SLOT_WAIT_TIMEOUT,
    STREAMDETAILS_INBAND_TITLE_HANDOFF_KEY,
    STREAMDETAILS_INBAND_TITLE_KEY,
    UNPLAYABLE_TRACK_MATCH_TIMEOUT,
    VOICE_OVER_RAMP,
    BufferMode,
)
from music_assistant.controllers.streams.errors import RadioStreamRefusedError
from music_assistant.controllers.streams.item_gain import (
    GainStage,
    ItemGain,
    ItemGains,
    corrected_gain,
)
from music_assistant.controllers.streams.ogg_handler import get_chained_ogg_stream
from music_assistant.controllers.streams.smart_fades import SmartFadesMixer
from music_assistant.controllers.streams.smart_fades.fades import SMART_CROSSFADE_DURATION
from music_assistant.helpers import ssl as ssl_util
from music_assistant.helpers.aiohttp_client import encoded_request_url
from music_assistant.helpers.audio import (
    HTTP_HEADERS,
    HTTP_HEADERS_ICY,
    arriving_audio_format,
    audio_source_silence_keepalive,
    build_concat_filelist,
    calculate_content_length,
    decoded_pcm_format,
    get_bit_rate,
    get_measured_duration,
    get_normalization_mode,
    get_parts_from_position,
    is_grouping_preventing_dsp,
    iter_pcm_slices,
    parse_extinf_metadata,
    resample_pcm_audio,
    resolve_output_player_ids,
    store_measured_duration,
)
from music_assistant.helpers.compare import compare_item_ids
from music_assistant.helpers.dsp import ComplexFilter, filter_to_ffmpeg_params
from music_assistant.helpers.ffmpeg import (
    FFMpeg,
    add_input_fflag,
    get_ffmpeg_overlay_stream,
    get_ffmpeg_stream,
    seeks_by_byte_offset,
)
from music_assistant.helpers.mp3 import (
    NO_SEEK_HINTS,
    Mp3SeekHints,
    ffmpeg_http_headers,
    probe_mp3_seek_hints,
)
from music_assistant.helpers.dsp import filter_to_ffmpeg_params
from music_assistant.helpers.ffmpeg import FFMpeg, get_ffmpeg_stream
from music_assistant.helpers.playlists import IsHLSPlaylist, PlaylistItem, fetch_playlist, parse_m3u
from music_assistant.helpers.throttle_retry import BYPASS_THROTTLER
from music_assistant.helpers.util import clean_stream_title, detect_charset, remove_file
from music_assistant.models.smart_fades import SmartFadesMode
from music_assistant.providers.sync_group.constants import SGP_PREFIX

if TYPE_CHECKING:
    from music_assistant_models.media_items import (
        MediaItemType,
        PlayableMediaItemType,
        ProviderMapping,
    )
    from music_assistant_models.player_queue import PlayerQueue
    from music_assistant_models.queue_item import QueueItem
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.controllers.players.audio_sources import AudioSourceSession
    from music_assistant.controllers.streams.audio_analysis import (
        AudioAnalysisController,
        RelatedLoudness,
    )
    from music_assistant.mass import MusicAssistant
    from music_assistant.models.player import Player
    from music_assistant.providers.sync_group import SyncGroupPlayer

# ruff: noqa: PLR0915


@dataclass
class CrossfadeHandover:
    """The live continuation of a boundary mix, handed from the outgoing stream to the next."""

    # the not-yet-consumed remainder of the mix; exhausted (and owned) by the next
    # item's request
    stream: AsyncGenerator[bytes] | None
    # how much of the next item the mix consumed; final once `stream` is exhausted
    fade_in_media_duration: float
    pcm_format: AudioFormat  # format the mix renders in (the outgoing track's format)
    queue_item_id: str


async def _continue_mix(head: bytes, mix: AsyncGenerator[bytes]) -> AsyncGenerator[bytes]:
    """
    Yield a boundary mix from where the outgoing stream stopped consuming it.

    :param head: The remainder of the chunk the split landed inside.
    :param mix: The still-open mix output.
    """
    try:
        if head:
            yield head
        async for chunk in mix:
            yield chunk
    finally:
        await mix.aclose()


async def _continue_mix(head: bytes, mix: AsyncGenerator[bytes]) -> AsyncGenerator[bytes]:
    """
    Yield a boundary mix from where the outgoing stream stopped consuming it.

    :param head: The remainder of the chunk the split landed inside.
    :param mix: The still-open mix output.
    """
    try:
        if head:
            yield head
        async for chunk in mix:
            yield chunk
    finally:
        await mix.aclose()


def overlay_active(queue: PlayerQueue) -> bool:
    """Return True if the given queue has an audio overlay enabled and a source selected."""
    return queue.overlay_enabled and queue.overlay_source is not None


def tail_hold_target(queue_item: QueueItem, max_bytes: int, frame_size: int) -> int:
    """
    Return how many bytes of tail may be held back for a fade right now.

    Nothing until the source has delivered the whole item, the full window after:
    an earlier hold would come out of audio the player is still waiting for.

    :param queue_item: The item being streamed.
    :param max_bytes: The full fade-out window (the cap).
    :param frame_size: PCM frame size the target is aligned down to.
    """
    streamdetails = queue_item.streamdetails
    audio_buffer = cast("AudioBuffer | None", streamdetails.buffer) if streamdetails else None
    if audio_buffer is None or not audio_buffer.eof:
        return 0
    if audio_buffer.has_error:
        # a failed source is skipped without a fade, so its remaining audio is
        # better off played out than held back for one
        return 0
    return max_bytes // frame_size * frame_size


async def _incoming_overlap_stream(
    collected: bytes,
    stream: AsyncGenerator[bytes],
    target_size: int,
    overshoot: bytearray,
    on_pulled: Callable[[int], None],
) -> AsyncGenerator[bytes]:
    """
    Yield exactly the incoming track's overlap: what is in hand, then the live stream.

    :param collected: Overlap bytes already collected when the mix starts.
    :param stream: The incoming track's stream, read further as needed; bytes read
        beyond the overlap are not lost (see ``overshoot``) and the stream itself
        stays open for the track's body.
    :param target_size: Exact number of overlap bytes to yield.
    :param overshoot: Receives bytes read beyond the overlap (they open the body).
    :param on_pulled: Called with the size of every chunk taken off the stream here,
        as it is taken - these bypass the caller's own read loop.
    """
    taken = 0
    if collected:
        part = collected[:target_size]
        overshoot.extend(collected[target_size:])
        taken = len(part)
        yield part
    while taken < target_size:
        try:
            next_chunk = await anext(stream)
        except StopAsyncIteration:
            return
        on_pulled(len(next_chunk))
        remaining = target_size - taken
        part = next_chunk[:remaining]
        overshoot.extend(next_chunk[remaining:])
        taken += len(part)
        yield part


@dataclass(eq=False)
class _ItemClaim:
    """A stream's decision to play a queue item, from before it has read any of the item."""

    # who claims, for log lines
    name: str
    # the playback session the stream is part of, the only one the claim holds the item for
    session_id: str | None
    queue_item: QueueItem | None = None


class _FlowLog(list[PlayLogEntry]):
    """The play log of one flow stream, which knows whether that stream still runs."""

    running = True


class _IncomingFadePrefetcher:
    """
    Collect the incoming track's fade-in while the outgoing track's tail is held back.

    A flow stream emits nothing while it gathers the audio a transition blends in, so the
    player hears that wait as lost lead. Gathering it alongside the held-back tail instead
    of after it keeps audio flowing right up to the transition. The collected audio and the
    still-open stream are handed over together, so the track is decoded exactly once and the
    seam is a plain continuation.
    """

    def __init__(
        self, audio: StreamsAudio, pcm_format: AudioFormat, session_id: str | None
    ) -> None:
        """
        Initialize the prefetcher for one flow stream.

        :param audio: Audio sub-controller used to open the incoming track's stream.
        :param pcm_format: Shared PCM format of the flow stream.
        :param session_id: Queue session that owns the flow stream.
        """
        self._audio = audio
        self._pcm_format = pcm_format
        self._session_id = session_id
        self._queue_item_id: str | None = None
        self._streamdetails: StreamDetails | None = None
        self._seek_position = 0
        self._stream: AsyncGenerator[bytes] | None = None
        self._chunks: deque[bytes] = deque()
        self._target = 0
        self._failed = False
        self._collected_at_handover = 0
        self._task: asyncio.Task[None] | None = None

    def ensure_started(
        self,
        queue: PlayerQueue,
        queue_item: QueueItem,
        crossfade_mode: CrossfadeMode,
        standard_crossfade_duration: int,
    ) -> None:
        """
        Start collecting the next track's fade-in when it can be served from its buffer.

        Does nothing when a prefetch is already running or the next track is not prepared
        yet, so this is safe (and cheap) to call for every chunk of the outgoing track.

        :param queue: Queue being streamed.
        :param queue_item: Queue item whose tail is currently held back.
        :param crossfade_mode: Crossfade mode selected for this queue item.
        :param standard_crossfade_duration: Configured standard overlap in seconds.
        """
        if self._task is not None or crossfade_mode == CrossfadeMode.DISABLED:
            return
        next_item = self._audio.mass.player_queues.get_next_item(
            queue.queue_id, queue_item.queue_item_id
        )
        tail_overlap = queue_item.streamdetails.tail_overlap if queue_item.streamdetails else None
        if (
            next_item is None
            or next_item.queue_item_id == queue_item.queue_item_id
            # a declared overlap only ever plays into the item it was planned against
            or (
                tail_overlap is not None
                and next_item.queue_item_id != tail_overlap.next_queue_item_id
            )
            or next_item.media_type != MediaType.TRACK
            or (streamdetails := next_item.streamdetails) is None
            # without a duration the read below cannot be kept clear of the track's end
            or not streamdetails.duration
            or (audio_buffer := cast("AudioBuffer | None", streamdetails.buffer)) is None
            or audio_buffer.has_error
            or not audio_buffer.is_valid()
        ):
            return
        overlap: float
        if tail_overlap is not None:
            overlap = tail_overlap.duration + VOICE_OVER_RAMP
        elif crossfade_mode == CrossfadeMode.SMART_CROSSFADE:
            overlap = SMART_CROSSFADE_DURATION
        else:
            overlap = standard_crossfade_duration
        # never read a track to its end in the background: that would report it to its
        # provider as streamed before a single second of it has reached the player.
        # A track always plays at its own pace, so what is left of it after the seek is
        # also what is left of the stream.
        seek_position = int(streamdetails.seek_position)
        overlap = min(overlap, (streamdetails.duration - seek_position) / 2)
        if overlap <= 0:
            return
        self._target = int(self._pcm_format.pcm_sample_size * overlap)
        self._queue_item_id = next_item.queue_item_id
        self._streamdetails = streamdetails
        self._seek_position = seek_position
        self._chunks = deque()
        self._stream = self._audio.get_queue_item_stream(
            next_item,
            pcm_format=self._pcm_format,
            seek_position=seek_position,
            playback_speed=cast("float", next_item.extra_attributes.get("playback_speed", 1.0)),
            raise_on_error=False,
            session_id=self._session_id,
            prepared_buffer=audio_buffer,
        )
        self._task = asyncio.create_task(self._collect(self._stream, self._chunks))
        self._audio.logger.debug(
            "Prefetching %.0f seconds of %s while the tail of %s is held back",
            overlap,
            next_item.name,
            queue_item.name,
        )

    async def take(self, queue_item: QueueItem, seek_position: int) -> AsyncGenerator[bytes] | None:
        """
        Hand over the prefetched stream for the given queue item.

        Returns None unless the prefetch is for exactly the track and position the flow
        stream is about to play and is still usable; the caller then opens the stream
        itself, which also gives a broken source its chance to be re-resolved.

        :param queue_item: Queue item the flow stream is about to play.
        :param seek_position: Position in seconds the item is to be streamed from.
        """
        if self._task is None:
            return None
        if (
            self._queue_item_id != queue_item.queue_item_id
            or self._streamdetails is not queue_item.streamdetails
            or self._seek_position != seek_position
        ):
            await self.close()
            return None
        # stop collecting: from here the flow stream reads the same generator itself
        self._target = 0
        try:
            # the collector only sees the new target once its next chunk arrives, so a
            # source that stalled would hold the handover; give up on it instead
            await asyncio.wait_for(self._task, timeout=PREFETCH_HANDOVER_TIMEOUT)
        except TimeoutError:
            await self.close()
            return None
        if self._failed or (self._streamdetails is not None and self._streamdetails.stream_error):
            await self.close()
            return None
        chunks, stream = self._chunks, self._stream
        assert stream is not None
        self._collected_at_handover = sum(len(chunk) for chunk in chunks)
        self._reset()
        return self._replay(chunks, stream)

    @property
    def collected_at_handover(self) -> int:
        """Return how many bytes the last handover already had in hand."""
        return self._collected_at_handover

    async def close(self) -> None:
        """Abandon a pending prefetch and release the incoming track's stream."""
        task, stream = self._task, self._stream
        # stop the collector before dropping the handles, so a task still running
        # cannot write into the state a next prefetch starts from
        self._target = 0
        if task is not None:
            task.cancel()
            # gather consumes the collector's own cancellation but still lets a
            # cancellation of this task through, so a stopped flow really stops
            await asyncio.gather(task, return_exceptions=True)
        if stream is not None:
            await stream.aclose()
        self._reset()

    # --- Private methods ---

    def _reset(self) -> None:
        """Drop the handles of the current prefetch so a next one can start."""
        self._task = None
        self._stream = None
        self._queue_item_id = None
        self._streamdetails = None
        self._seek_position = 0
        self._chunks = deque()
        self._target = 0
        self._failed = False

    async def _collect(self, stream: AsyncGenerator[bytes], chunks: deque[bytes]) -> None:
        """Read the incoming track until the fade-in target is reached."""
        collected = 0
        try:
            async for chunk in stream:
                chunks.append(chunk)
                collected += len(chunk)
                # re-read the target every chunk: it drops to zero on handover
                if collected >= self._target:
                    return
            # the target is kept clear of the track's end, so running out here means the
            # source gave up early and the flow stream is better off opening it again
            self._failed = True
        except Exception as err:  # noqa: BLE001 - see the comment below
            # the flow stream opens the track itself rather than inheriting a dead stream
            self._failed = True
            self._audio.logger.warning("Failed to prefetch the incoming fade-in: %s", err)

    async def _replay(
        self, chunks: deque[bytes], stream: AsyncGenerator[bytes]
    ) -> AsyncGenerator[bytes]:
        """Yield the collected audio, then continue from the same stream."""
        async with aclosing(stream):
            while chunks:
                yield chunks.popleft()
            async for chunk in stream:
                yield chunk


def _segments_for_seconds(durations: list[float], seconds: float) -> int:
    """
    Return how many segments from the end of a playlist cover the given seconds.

    :param durations: The durations of the segments of the playlist, oldest first.
    :param seconds: The seconds to cover, all segments are returned when they cover less.
    """
    covered = 0.0
    for count, duration in enumerate(reversed(durations), start=1):
        covered += duration
        if covered >= seconds:
            return count
    return len(durations)


class _SourceAnalysisTap:
    """
    Hand the audio of a live source to the analysis providers that follow it.

    A failure of the analysis switches the tap off for the rest of the stream: it is logged
    once and never reaches the source's own audio.
    """

    def __init__(
        self,
        audio_analysis: AudioAnalysisController,
        logger: logging.Logger,
        source_session: AudioSourceSession,
        stream_session_id: str,
        streamdetails: StreamDetails,
        pcm_format: AudioFormat,
    ) -> None:
        """Start the analysis of the source, if any provider follows it."""
        self._audio_analysis = audio_analysis
        self._logger = logger
        self._session_key: str | None = None
        try:
            self._session_key = audio_analysis.start_source_analysis(
                source_session, stream_session_id, streamdetails, pcm_format
            )
        except Exception as err:  # noqa: BLE001 - analysis must never break playback
            self._log_failure(err)

    def feed(self, chunk: bytes) -> None:
        """Hand the next audio of the source to its analysis."""
        if self._session_key is None:
            return
        try:
            self._audio_analysis.feed_source_analysis(self._session_key, chunk)
        except Exception as err:  # noqa: BLE001 - analysis must never break playback
            self._log_failure(err)
            self.stop()

    def stop(self) -> None:
        """End the analysis of the source."""
        session_key, self._session_key = self._session_key, None
        if session_key is None:
            return
        try:
            self._audio_analysis.stop_source_analysis(session_key)
        except Exception as err:  # noqa: BLE001 - analysis must never break playback
            self._log_failure(err)

    def _log_failure(self, err: Exception) -> None:
        self._logger.warning(
            "Audio analysis of this source failed, it plays on without it: %s", err, exc_info=err
        )


class StreamsAudio:
    """Audio stream acquisition and processing for the streams controller."""

    def __init__(self, mass: MusicAssistant) -> None:
        """
        Initialize StreamsAudio.

        :param mass: The MusicAssistant instance.
        """
        self.mass = mass
        self.logger = logging.getLogger(f"{MASS_LOGGER_NAME}.streams.audio")
        # the gains of the items that play with Automatic normalization on an estimate
        self.item_gains = ItemGains()
        self._crossfade_handover: dict[str, CrossfadeHandover] = {}
        # queue_id -> (item the fade is being built for, set once its data is stored).
        # The speaker asks for the next item's url before the outgoing stream is done,
        # so without this the handoff is a race the fade loses.
        self._crossfade_pending: dict[str, tuple[str, asyncio.Event]] = {}
        self._smart_fades_mixer: SmartFadesMixer | None = None
        # serializes buffer preparation per queue item, so concurrent callers share
        # the single source (and the single capacity reselection) instead of racing
        self._audio_buffer_locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
            WeakValueDictionary()
        )
        # serializes streamdetails resolution per queue item, so concurrent callers share
        # one result instead of each fetching details the others then overwrite
        self._stream_details_locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
            WeakValueDictionary()
        )

    def setup(self) -> None:
        """Set up the audio sub-controller (called after all core controllers are created)."""
        self._smart_fades_mixer = SmartFadesMixer(self.mass.streams)

    @property
    def smart_fades_mixer(self) -> SmartFadesMixer:
        """Return the smart fades mixer."""
        assert self._smart_fades_mixer is not None, "StreamsAudio.setup() not called"
        return self._smart_fades_mixer

    # --- Public methods ---

    async def get_stream_details(
        self,
        queue_item: QueueItem,
        seek_position: int = 0,
        fade_in: bool = False,
        prefer_album_loudness: bool = False,
        excluded_provider_instances: set[str] | None = None,
    ) -> StreamDetails:
        """
        Get streamdetails for the given QueueItem.

        This is called just-in-time when a PlayerQueue wants a MediaItem to be played.
        Do not try to request streamdetails too much in advance as this is expiring data.
        The result is also stored on the queue item.

        :param queue_item: Queue item to resolve.
        :param seek_position: Requested playback position in seconds.
        :param fade_in: Whether playback should fade in.
        :param prefer_album_loudness: Whether album loudness should be preferred.
        :param excluded_provider_instances: Provider instances to skip during this selection.
        """
        mass = self.mass
        streamdetails: StreamDetails | None = None
        excluded_provider_instances = excluded_provider_instances or set()
        time_start = time.time()
        self.logger.debug("Getting streamdetails for %s", queue_item.uri)

        if not queue_item.media_item and not queue_item.streamdetails:
            # in case of a non-media item queue item, the streamdetails should already be provided
            # this should not happen, but guard it just in case
            raise MediaNotFoundError(
                f"Unable to retrieve streamdetails for {queue_item.name} ({queue_item.uri})"
            )

        if queue_item.streamdetails and (
            # reuse if the buffer can serve this seek position (fast seek path)
            (
                queue_item.streamdetails.buffer
                and queue_item.streamdetails.buffer.is_valid(seek_position * 1000)
            )
        ):
            streamdetails = queue_item.streamdetails
        else:
            # need to (re)create streamdetails
            # retrieve streamdetails from provider

            media_item = queue_item.media_item
            assert media_item is not None  # for type checking
            preferred_providers: list[str] = []
            if (
                (pq_data := mass.player_queues.queue_data_or_none(queue_item.queue_id))
                and pq_data.userid
                and (playback_user := await mass.webserver.auth.get_user(pq_data.userid))
                and playback_user.provider_filter
            ):
                # handle steering into user preferred providerinstance
                preferred_providers = playback_user.provider_filter
            else:
                preferred_providers = [x.provider_instance for x in media_item.provider_mappings]
            for allow_other_provider in (False, True):
                if streamdetails:
                    break
                # sort by quality and check item's availability
                for prov_media in sorted(
                    media_item.provider_mappings, key=lambda x: x.quality or 0, reverse=True
                ):
                    if not prov_media.available:
                        self.logger.debug(f"Skipping unavailable {prov_media}")
                        continue
                    if (
                        not allow_other_provider
                        and prov_media.provider_instance not in preferred_providers
                    ):
                        continue
                    # the second pass is there to widen to providers the steering held back,
                    # not to give a mapping a second chance: without a user provider filter
                    # the first pass already tried them all, so re-attempting one just buys
                    # the same failure at the cost of another provider round-trip
                    attempt = (prov_media.provider_instance, prov_media.item_id)
                    if attempt in attempted:
                        continue
                    # guard that provider is available
                    music_prov = mass.get_provider(prov_media.provider_instance)
                    if TYPE_CHECKING:  # avoid circular import
                        assert isinstance(music_prov, MusicProvider)
                    if not music_prov:
                        self.logger.debug(f"Skipping {prov_media} - provider not available")
                        continue  # provider not available ?
                    # get streamdetails from provider
                    try:
                        BYPASS_THROTTLER.set(True)
                        streamdetails = await music_prov.get_stream_details(
                            prov_media.item_id, media_item.media_type
                        )
                    except MusicAssistantError as err:
                        self.logger.warning(str(err))
                    else:
                        break
                    finally:
                        BYPASS_THROTTLER.set(False)

            if not streamdetails:
                msg = f"Unable to retrieve streamdetails for {queue_item.name} ({queue_item.uri})"
                raise MediaNotFoundError(msg)

            # work out how to handle radio stream
            if (
                streamdetails.stream_type in (StreamType.ICY, StreamType.HLS, StreamType.HTTP)
                and streamdetails.media_type == MediaType.RADIO
                and isinstance(streamdetails.path, str)
            ):
                resolved_url, stream_type = await self.resolve_radio_stream(streamdetails.path)
                streamdetails.path = resolved_url
                streamdetails.stream_type = stream_type
                # Set up metadata monitoring callback for HLS radio streams, if not already set
                if (
                    stream_type == StreamType.HLS
                    and not streamdetails.stream_metadata_update_callback
                ):
                    streamdetails.stream_metadata_update_callback = partial(
                        self._update_hls_radio_metadata
                    )
                    streamdetails.stream_metadata_update_interval = 5
            # handle volume normalization details
            if result := await mass.music.get_loudness(
                streamdetails.item_id, streamdetails.provider, media_type=queue_item.media_type
            ):
                streamdetails.loudness = result[0]
                streamdetails.loudness_album = result[1]

        # providers report an unknown duration as either None or 0
        if not streamdetails.duration:
            if queue_item.media_item and queue_item.media_item.duration:
                streamdetails.duration = queue_item.media_item.duration
            elif queue_item.duration:
                streamdetails.duration = queue_item.duration
        if seek_position and not streamdetails.allow_seek:
            self.logger.warning("seeking is not possible on this stream!")
            seek_position = 0
        elif seek_position and not streamdetails.duration:
            self.logger.warning("seeking is not possible on duration-less streams!")
            seek_position = 0

        if streamdetails.media_type in (MediaType.RADIO, MediaType.AUDIO_SOURCE):
            # radio stations and live audio sources hand over their audio at playback pace
            streamdetails.is_realtime = True

        # set queue_id on the streamdetails so we know what is being streamed
        streamdetails.queue_id = queue_item.queue_id
        # handle skip/fade_in details
        streamdetails.seek_position = seek_position
        streamdetails.fade_in = fade_in

        streamdetails.prefer_album_loudness = prefer_album_loudness
        conf_volume_normalization_target = float(
            mass.streams.get_config_value(CONF_VOLUME_NORMALIZATION_TARGET, return_type=int)
        )
        # guard against invalid volume normalization values
        # range and default_value are guaranteed to be set for this constant
        volume_range = CONF_ENTRY_VOLUME_NORMALIZATION_TARGET.range
        assert volume_range is not None
        if (
            conf_volume_normalization_target < volume_range[0]
            or conf_volume_normalization_target >= volume_range[1]
        ):
            default_val = CONF_ENTRY_VOLUME_NORMALIZATION_TARGET.default_value
            assert isinstance(default_val, (int, float))
            conf_volume_normalization_target = float(default_val)
            self.logger.warning(
                "Invalid volume normalization target configured, resetting to default of %s LUFS",
                CONF_ENTRY_VOLUME_NORMALIZATION_TARGET.default_value,
            )
        streamdetails.target_loudness = conf_volume_normalization_target
        volume_normalization_enabled = (
            mass.config.get_effective_player_queue_config_value(
                streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
            )
            != CONF_VALUE_DISABLED
        )
        streamdetails.volume_normalization_mode = get_normalization_mode(
            self._get_volume_normalization_preference(streamdetails),
            volume_normalization_enabled,
            streamdetails,
            self.mass.streams.source_normalizes_audio(streamdetails),
        )

        self.logger.debug(
            "Retrieved streamdetails for %s in %s milliseconds",
            queue_item.uri,
            int((time.time() - time_start) * 1000),
        )
        return streamdetails

    async def get_audio_buffer(
        self,
        queue_item: QueueItem,
        seek_position_ms: int = 0,
        reason: str = "",
        capacity_wait_timeout: float = STREAM_SLOT_PLAYBACK_WAIT_TIMEOUT,
        allow_provider_match: bool = True,
        take_over_slots: bool = True,
        consumer_connected: Callable[[], bool] | None = None,
        user: BufferUser | None = None,
    ) -> AudioBuffer | None:
        """
        Return a ready AudioBuffer for the given queue item.

        Compatible provider mappings are reselected while the owning provider has no free
        source-stream slot. A source that holds such a slot and that nothing needs is stopped
        first, and another queue holding that slot is made to give it up when it is paused, or
        when it plays the account for someone other than the owner this playback is for.
        Other AudioErrors propagate as on a direct buffer request.

        :param queue_item: Queue item whose source should be buffered.
        :param seek_position_ms: Position in milliseconds to start from.
        :param reason: Caller context for logging (e.g. 'prepare_next', 'streaming').
        :param capacity_wait_timeout: Total seconds to spend waiting for source capacity.
        :param allow_provider_match: Whether an on-demand cross-provider match may widen
            the candidates when all are saturated.
        :param take_over_slots: Whether another queue may be made to give up the slot it
            holds, as a paused queue or one playing the account for someone else does.
        :param consumer_connected: Reports whether the consumer this audio is for is still
            connected; once it reports False, no source is opened for it.
        :param user: The party the buffer is for, which uses it from here until it calls
            ``release``. Without one this call only waits for the buffer, which keeps nothing.
        :return: The buffer, or None when the consumer reported it left or the queue no
            longer wants audio for the item.
        :raises ProviderStreamLimitError: If no source slot becomes available within the budget.
        :raises ProviderStreamHeldError: If another player's realtime playback holds the only
            slot of the source and the item needs a new one, refused without waiting.
        """
        lock_key = (queue_item.queue_id, queue_item.queue_item_id)
        if (buffer_lock := self._audio_buffer_locks.get(lock_key)) is None:
            buffer_lock = asyncio.Lock()
            self._audio_buffer_locks[lock_key] = buffer_lock
        async with buffer_lock:
            return await self._get_audio_buffer(
                queue_item,
                seek_position_ms,
                reason,
                capacity_wait_timeout,
                allow_provider_match,
                take_over_slots,
                consumer_connected,
                user,
            )

    async def get_media_stream(
        self,
        streamdetails: StreamDetails,
        pcm_format: AudioFormat,
        seek_position: int = 0,
        filter_params: list[str] | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Get audio stream for given media details as raw PCM."""
        mass = self.mass
        logger = self.logger.getChild("media_stream")
        logger.log(VERBOSE_LOG_LEVEL, "Starting media stream for %s", streamdetails.uri)
        extra_input_args = streamdetails.extra_input_args or []
        # the branches below zero out seek_position where the seek is delegated to the
        # source itself, so keep the requested position for the duration writeback
        requested_seek_position = seek_position

        # work out audio source for these streamdetails
        audio_source: str | AsyncGenerator[bytes]
        stream_type = streamdetails.stream_type
        if stream_type == StreamType.CUSTOM:
            music_prov = mass.get_provider(streamdetails.provider)
            if TYPE_CHECKING:  # avoid circular import
                assert isinstance(music_prov, MusicProvider)
            audio_source = music_prov.get_audio_stream(
                streamdetails, seek_position=seek_position if streamdetails.can_seek else 0
            )
            seek_position = 0 if streamdetails.can_seek else seek_position
        elif stream_type == StreamType.ICY:
            assert isinstance(streamdetails.path, str)  # for type checking
            audio_source = self.get_icy_radio_stream(streamdetails.path, streamdetails)
            seek_position = 0  # seeking not possible on radio streams
        elif stream_type == StreamType.IN_BAND:
            assert isinstance(streamdetails.path, str)  # for type checking

            # For IN_BAND (OGG/Opus) radio streams, use chained OGG handler.
            # This handles the chained OGG format by stitching logical bitstreams together
            # so FFmpeg sees a single continuous stream. Metadata is extracted in-band.
            def _on_inband_metadata(metadata: dict[str, str]) -> None:
                """Handle metadata extracted from the OGG stream."""
                title = metadata.get("title", "")
                artist = metadata.get("artist", "")
                album = metadata.get("album", "")
                if not artist and " - " in title:
                    artist, title = title.split(" - ", 1)
                if title or artist:
                    if artist and title:
                        stream_title = f"{artist} - {title}"
                    elif title:
                        stream_title = title
                    else:
                        stream_title = artist
                    cleaned_title = clean_stream_title(stream_title)
                    if cleaned_title and cleaned_title != streamdetails.stream_title:
                        self.logger.log(VERBOSE_LOG_LEVEL, "In-band metadata: %s", cleaned_title)
                        streamdetails.stream_title = cleaned_title
                        streamdetails.stream_metadata = StreamMetadata(
                            title=title or cleaned_title, artist=artist or None, album=album or None
                        )

            audio_source = get_chained_ogg_stream(
                mass,
                streamdetails.path,
                metadata_callback=partial(self._handle_inband_metadata, streamdetails),
            )
            seek_position = 0  # seeking not possible on radio streams
        elif stream_type == StreamType.HLS:
            assert isinstance(streamdetails.path, str)  # for type checking
            substream = await self.get_hls_substream(streamdetails.path)
            audio_source = substream.path
            if streamdetails.media_type == MediaType.RADIO:
                # HLS streams (especially the BBC) struggle when they're played directly
                # with ffmpeg, where they just stop after some minutes,
                # so we tell ffmpeg to loop around in this case.
                extra_input_args += ["-stream_loop", "-1", "-re"]
        else:
            # all other stream types (HTTP, FILE, etc)
            if stream_type == StreamType.ENCRYPTED_HTTP:
                assert streamdetails.decryption_key is not None  # for type checking
                extra_input_args += ["-decryption_key", streamdetails.decryption_key]
            if isinstance(streamdetails.path, list):
                # multi part stream
                audio_source = self.get_multi_file_stream(streamdetails, seek_position)
                seek_position = 0  # handled by get_multi_file_stream
            else:
                # regular single file/url stream
                assert isinstance(streamdetails.path, str)  # for type checking
                audio_source = streamdetails.path

        # handle seek support
        if seek_position and streamdetails.duration and streamdetails.allow_seek:
            extra_input_args += ["-ss", str(int(seek_position))]

        bytes_sent = 0
        finished = False
        cancelled = False
        first_chunk_received = False
        ffmpeg_loglevel = "debug" if self.logger.isEnabledFor(VERBOSE_LOG_LEVEL) else "info"
        ffmpeg_proc = FFMpeg(
            audio_input=audio_source,
            input_format=streamdetails.audio_format,
            output_format=pcm_format,
            filter_params=filter_params,
            extra_input_args=extra_input_args,
            collect_log_history=True,
            loglevel=ffmpeg_loglevel,
        )

        try:
            await ffmpeg_proc.start()
            assert ffmpeg_proc.proc is not None  # for type checking
            if logger.isEnabledFor(VERBOSE_LOG_LEVEL):
                logger.log(
                    VERBOSE_LOG_LEVEL,
                    "Started media stream for %s - using streamtype: %s "
                    "- pcm format: %s - ffmpeg PID: %s",
                    streamdetails.uri,
                    streamdetails.stream_type,
                    pcm_format.content_type.value,
                    ffmpeg_proc.proc.pid,
                )
            else:
                logger.debug(
                    "Started media stream for %s - using streamtype: %s",
                    streamdetails.uri,
                    streamdetails.stream_type,
                )
            stream_start = mass.loop.time()
            chunk_size = calculate_content_length(pcm_format, 1)
            async for chunk in ffmpeg_proc.iter_chunked(chunk_size):
                if not first_chunk_received:
                    # At this point ffmpeg has started and should now know the codec used
                    # for encoding the audio.
                    first_chunk_received = True
                    streamdetails.audio_format.codec_type = ffmpeg_proc.input_format.codec_type
                    logger.debug(
                        "First chunk received after %.2f seconds (codec detected: %s)",
                        mass.loop.time() - stream_start,
                        ffmpeg_proc.input_format.codec_type,
                    )
                yield chunk

    async def resolve_radio_stream(self, url: str) -> tuple[str, StreamType]:
        """
        Resolve a streaming radio URL.

        Unwraps any playlists if needed.
        Determines if the stream supports ICY metadata or in-band metadata.

        Returns tuple;
        - unfolded URL as string
        - StreamType to determine ICY (radio), HLS, or IN_BAND stream.
        """
        mass = self.mass
        if cache := await mass.cache.get(
            key=url, provider=CACHE_PROVIDER, category=CACHE_CATEGORY_RESOLVED_RADIO_URL
        ):
            if TYPE_CHECKING:  # for type checking
                cache = cast("tuple[str, str]", cache)
            return (cache[0], StreamType(cache[1]))
        stream_type = StreamType.HTTP
        resolved_url = url
        timeout = ClientTimeout(total=None, connect=10, sock_read=5)
        try:
            async with self._connect_radio_stream(
                url, headers=HTTP_HEADERS_ICY, allow_redirects=True, timeout=timeout
            ) as resp:
                headers = resp.headers
                resp.raise_for_status()
                if not resp.headers:
                    raise InvalidDataError("no headers found")
            content_type = headers.get("content-type", "")
            if headers.get("icy-metaint") is not None:
                stream_type = StreamType.ICY
            elif content_type in ("application/ogg", "audio/ogg"):
                # Ogg streams (Opus/Vorbis) have in-band metadata via Vorbis comments
                stream_type = StreamType.IN_BAND
            if (
                url.endswith((".m3u", ".m3u8", ".pls"))
                or ".m3u?" in url
                or ".m3u8?" in url
                or ".pls?" in url
                or "audio/x-mpegurl" in headers.get("content-type", "")
                or "audio/x-scpls" in headers.get("content-type", "")
            ):
                # url is playlist, we need to unfold it
                try:
                    substreams = await parse_playlist_data(url, playlist_data, playlist_charset)
                    if not any(x for x in substreams if x.length):
                        for line in substreams:
                            if not line.is_url:
                                continue
                            # unfold first url of playlist
                            return await self.resolve_radio_stream(line.path)
                        raise InvalidDataError("No content found in playlist")
                except IsHLSPlaylist:
                    stream_type = StreamType.HLS

        except Exception as err:
            self.logger.warning("Error while parsing radio URL %s: %s", url, str(err))
            return (url, stream_type)

        result = (resolved_url, stream_type)
        cache_expiration = 3600 * 3
        await mass.cache.set(
            url,
            result,
            expiration=cache_expiration,
            provider=CACHE_PROVIDER,
            category=CACHE_CATEGORY_RESOLVED_RADIO_URL,
        )
        return result

    async def get_icy_radio_stream(
        self, url: str, streamdetails: StreamDetails
    ) -> AsyncGenerator[bytes, None]:
        """Get (radio) audio stream from HTTP, including ICY metadata retrieval."""
        timeout = ClientTimeout(total=None, connect=30, sock_read=5 * 60)
        self.logger.debug("Start streaming radio with ICY metadata from url %s", url)
        async with self._connect_radio_stream(
            url, allow_redirects=True, headers=HTTP_HEADERS_ICY, timeout=timeout
        ) as resp:
            headers = resp.headers
            meta_int = int(headers["icy-metaint"])
            while True:
                try:
                    yield await resp.content.readexactly(meta_int)
                    meta_byte = await resp.content.readexactly(1)
                    if meta_byte == b"\x00":
                        continue
                    meta_length = ord(meta_byte) * 16
                    meta_data = await resp.content.readexactly(meta_length)
                except asyncio.exceptions.IncompleteReadError:
                    break
                if not meta_data:
                    continue
                meta_data = meta_data.rstrip(b"\0")
                stream_title_re = re.search(rb"StreamTitle='([^']*)';", meta_data)
                if not stream_title_re:
                    continue
                try:
                    # in 99% of the cases the stream title is utf-8 encoded
                    stream_title = stream_title_re.group(1).decode("utf-8")
                except UnicodeDecodeError:
                    # fallback to iso-8859-1
                    stream_title = stream_title_re.group(1).decode("iso-8859-1", errors="replace")
                cleaned_stream_title = clean_stream_title(stream_title)
                if cleaned_stream_title != streamdetails.stream_title:
                    self.logger.log(
                        VERBOSE_LOG_LEVEL, "ICY Radio streamtitle original: %s", stream_title
                    )
                    self.logger.log(
                        VERBOSE_LOG_LEVEL, "ICY Radio streamtitle cleaned: %s", cleaned_stream_title
                    )
                    streamdetails.stream_title = cleaned_stream_title

    async def get_reconnecting_radio_stream(self, url: str) -> AsyncGenerator[bytes]:
        """
        Yield continuous radio stream data, automatically reconnecting on disconnect.

        :param url: URL of the radio stream.
        """
        timeout = ClientTimeout(total=None, connect=30, sock_read=RADIO_STREAM_READ_TIMEOUT)
        # Consecutive reconnects that delivered no audio; any audio resets it.
        reconnect_count = 0
        max_reconnects = 1000

        while reconnect_count <= max_reconnects:
            chunk_count = 0
            try:
                async with self._connect_radio_stream(
                    url, allow_redirects=True, headers=HTTP_HEADERS, timeout=timeout
                ) as resp:
                    async for chunk in resp.content.iter_any():
                        chunk_count += 1
                        yield chunk

                    # Connection closed normally - reconnect
                    self.logger.debug(
                        "Radio stream connection closed after %d chunks, reconnecting... "
                        "(reconnect #%d)",
                        chunk_count,
                        reconnect_count,
                    )
                    reconnect_count = 0 if chunk_count else reconnect_count + 1
                    await asyncio.sleep(0.1)  # Brief delay before reconnect

            except asyncio.CancelledError:
                self.logger.debug("Radio stream cancelled for %s", url)
                raise
            except (
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                aiohttp.ServerDisconnectedError,
            ) as err:
                # Transient network errors - retry
                self.logger.warning("Radio stream error (reconnect #%d): %s", reconnect_count, err)
                reconnect_count = 0 if chunk_count else reconnect_count + 1
                if reconnect_count > max_reconnects:
                    raise RetriesExhausted(
                        f"Radio stream failed after {max_reconnects} reconnects: {err}"
                    ) from err
                await asyncio.sleep(0.5)
            except aiohttp.ClientResponseError as err:
                if err.status == 404:
                    raise MediaNotFoundError(f"Radio stream not found: {url}") from err
                if err.status == 403:
                    raise RadioStreamRefusedError(
                        url, f"{err.status} {err.message}".strip()
                    ) from err
                # Other HTTP errors (5xx etc) - could be temporary
                raise ProviderUnavailableError(
                    f"Radio stream returned HTTP {err.status}: {err}"
                ) from err

        self.logger.warning("Radio stream reached max reconnects (%d) for %s", max_reconnects, url)

    async def get_hls_substream(self, url: str) -> PlaylistItem:
        """Select the (highest quality) HLS substream for given HLS playlist/URL."""
        mass = self.mass
        timeout = ClientTimeout(total=None, connect=30, sock_read=5 * 60)
        # fetch master playlist and select (best) child playlist
        # https://datatracker.ietf.org/doc/html/draft-pantos-http-live-streaming-19#section-10
        async with mass.http_session_no_ssl.get(
            encoded_request_url(url), allow_redirects=True, headers=HTTP_HEADERS, timeout=timeout
        ) as resp:
            resp.raise_for_status()
            raw_data = await resp.read()
            encoding = await detect_charset(raw_data, preferred=resp.charset)
            master_m3u_data = raw_data.decode(encoding, errors="replace")
            # replaces the current selected url with the actual url if there was a 302 forward
            if url != str(resp.real_url):
                url = str(resp.real_url)
        substreams = parse_m3u(master_m3u_data)
        # There is a chance that we did not get a master playlist with subplaylists
        # but just a single master/sub playlist with the actual audio stream(s)
        # so we need to detect if the playlist child's contain audio streams or
        # sub-playlists.
        if any(
            x
            for x in substreams
            if (x.length or x.path.endswith((".mp4", ".aac")))
            and not x.path.endswith((".m3u", ".m3u8"))
        ):
            return PlaylistItem(path=url, key=substreams[0].key)
        # sort substreams on best quality (highest bandwidth) when available
        if any(x for x in substreams if x.stream_info):
            substreams.sort(
                key=lambda x: int(
                    x.stream_info.get("BANDWIDTH", "0") if x.stream_info is not None else 0
                ),
                reverse=True,
            )
        substream = substreams[0]
        if not urlparse(substream.path).scheme:
            substream.path = urljoin(url, substream.path)
        return substream

    async def get_http_stream(
        self,
        url: str,
        streamdetails: StreamDetails,
        seek_position: int = 0,
        verify_ssl: bool = True,
    ) -> AsyncGenerator[bytes]:
        """Get audio stream from HTTP."""
        mass = self.mass
        self.logger.debug(
            "Start HTTP stream for %s (seek_position %s)", streamdetails.uri, seek_position
        )
        if seek_position:
            assert streamdetails.duration, "Duration required for seek requests"
        http_session = mass.http_session if verify_ssl else mass.http_session_no_ssl
        # try to get filesize with a head request
        seek_supported = streamdetails.can_seek
        if seek_position or not streamdetails.size:
            async with http_session.head(
                encoded_request_url(url), allow_redirects=True, headers=HTTP_HEADERS
            ) as resp:
                resp.raise_for_status()
                if size := resp.headers.get("Content-Length"):
                    streamdetails.size = int(size)
                seek_supported = resp.headers.get("Accept-Ranges") == "bytes"
        # headers
        headers = {**HTTP_HEADERS}
        timeout = ClientTimeout(total=None, connect=30, sock_read=5 * 60)
        skip_bytes = 0
        if seek_position and streamdetails.size:
            assert streamdetails.duration is not None  # for type checking
            skip_bytes = int(streamdetails.size / streamdetails.duration * seek_position)
            headers["Range"] = f"bytes={skip_bytes}-{streamdetails.size}"

        # seeking an unknown or container format is not supported due to the (moov) headers
        if seek_position and (
            not seek_supported
            or streamdetails.audio_format.content_type
            in (ContentType.UNKNOWN, ContentType.M4A, ContentType.M4B)
        ):
            self.logger.warning(
                "Seeking in %s (%s) not possible.",
                streamdetails.uri,
                streamdetails.audio_format.output_format_str,
            )
            seek_position = 0
            streamdetails.seek_position = 0

        # start the streaming from http
        bytes_received = 0
        async with http_session.get(
            encoded_request_url(url), allow_redirects=True, headers=headers, timeout=timeout
        ) as resp:
            is_partial = resp.status == 206
            if seek_position and not is_partial:
                raise InvalidDataError("HTTP source does not support seeking!")
            resp.raise_for_status()
            async for chunk in resp.content.iter_any():
                bytes_received += len(chunk)
                yield chunk

        # store size on streamdetails for later use
        if not streamdetails.size:
            streamdetails.size = bytes_received
        self.logger.debug(
            "Finished HTTP stream for %s (transferred %s/%s bytes)",
            streamdetails.uri,
            bytes_received,
            streamdetails.size,
        )

    async def get_file_stream(
        self,
        filename: str,
        streamdetails: StreamDetails,
        seek_position: int = 0,
    ) -> AsyncGenerator[bytes]:
        """Get audio stream from local accessible file."""
        if seek_position:
            assert streamdetails.duration, "Duration required for seek requests"
        if not streamdetails.size:
            stat = await asyncio.to_thread(os.stat, filename)
            streamdetails.size = stat.st_size

        # seeking an unknown or container format is not supported due to the (moov) headers
        if seek_position and (
            streamdetails.audio_format.content_type
            in (ContentType.UNKNOWN, ContentType.M4A, ContentType.M4B, ContentType.MP4)
        ):
            self.logger.warning(
                "Seeking in %s (%s) not possible.",
                streamdetails.uri,
                streamdetails.audio_format.output_format_str,
            )
            seek_position = 0
            streamdetails.seek_position = 0

        chunk_size = calculate_content_length(streamdetails.audio_format)
        async with aiofiles.open(streamdetails.data, "rb") as _file:
            if seek_position:
                assert streamdetails.duration is not None  # for type checking
                seek_pos = int((streamdetails.size / streamdetails.duration) * seek_position)
                await _file.seek(seek_pos)
            # yield chunks of data from file
            while True:
                data = await _file.read(chunk_size)
                if not data:
                    break
                yield data

    async def get_multi_file_stream(
        self,
        streamdetails: StreamDetails,
        seek_position: int = 0,
    ) -> AsyncGenerator[bytes]:
        """
        Return audio stream for a concatenation of multiple files.

        Arguments:
        seek_position: The position to seek to in seconds
        """
        if not isinstance(streamdetails.path, list):
            raise InvalidDataError("Multi-file streamdetails requires a list of MultiPartPath")
        parts, seek_position = get_parts_from_position(streamdetails.path, seek_position)
        files_list, pass_fds = await self.open_local_files(
            streamdetails, [part.path for part in parts]
        )

        # concat input files
        temp_file = f"/tmp/{shortuuid.random(20)}.txt"  # noqa: S108
        try:
            async with aiofiles.open(temp_file, "w") as f:
                await f.write(
                    build_concat_filelist(files_list, verify_ssl=streamdetails.verify_ssl)
                )
            async for chunk in get_ffmpeg_stream(
                audio_input=temp_file,
                input_format=streamdetails.audio_format,
                output_format=AudioFormat(
                    content_type=ContentType.NUT,
                    sample_rate=streamdetails.audio_format.sample_rate,
                    bit_depth=streamdetails.audio_format.bit_depth,
                    channels=streamdetails.audio_format.channels,
                ),
                extra_input_args=[
                    "-safe",
                    "0",
                    "-f",
                    "concat",
                    "-i",
                    temp_file,
                    "-ss",
                    str(seek_position),
                ],
                pass_fds=pass_fds,
            ):
                yield chunk
        finally:
            for fd in pass_fds:
                os.close(fd)
            await remove_file(temp_file)

    def attach_loudness_analyzer(
        self,
        audio_buffer: AudioBuffer,
        streamdetails: StreamDetails,
        max_duration_seconds: int = 600,
        min_duration_seconds: int = 10,
    ) -> None:
        """
        Attach a loudness measurement job to an AudioBuffer.

        Registers a chunk callback that feeds raw PCM into an FFmpeg ebur128 process.
        After max_duration_seconds of audio (or EOF), the measurement is finalized
        and stored via mass.music.set_loudness.

        :param audio_buffer: The AudioBuffer to observe.
        :param streamdetails: Stream details for the track being buffered.
        :param max_duration_seconds: Maximum seconds of audio to analyze.
        :param min_duration_seconds: Minimum seconds of audio required to persist the result.
        """
        item_id = streamdetails.item_id
        provider = streamdetails.provider
        media_type = streamdetails.media_type
        pcm_format = audio_buffer.pcm_format

        chunk_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        chunks_received = 0

        def _on_chunk(position_seconds: int, pcm_data: bytes) -> None:  # noqa: ARG001
            nonlocal chunks_received
            if chunks_received >= max_duration_seconds:
                return
            if not pcm_data:
                # EOF
                chunk_queue.put_nowait(None)
                return
            chunks_received += 1
            chunk_queue.put_nowait(pcm_data)
            if chunks_received >= max_duration_seconds:
                # signal we have enough data
                chunk_queue.put_nowait(None)

        async def _chunk_generator() -> AsyncGenerator[bytes, None]:
            """Yield chunks from the queue until None (EOF/done)."""
            while True:
                chunk = await chunk_queue.get()
                if chunk is None:
                    break
                yield chunk

        async def _run_analysis() -> None:
            """Run the ebur128 measurement in a background FFmpeg process."""
            try:
                async with FFMpeg(
                    audio_input=_chunk_generator(),
                    input_format=pcm_format,
                    output_format=pcm_format,
                    audio_output="NULL",
                    filter_params=["ebur128=framelog=verbose"],
                    collect_log_history=True,
                    loglevel="info",
                ) as ffmpeg_proc:
                    await ffmpeg_proc.wait()

                    if chunks_received < min_duration_seconds:
                        self.logger.debug(
                            "Loudness analysis for %s skipped: "
                            "insufficient audio data (%s/%s seconds analyzed)",
                            streamdetails.uri,
                            chunks_received,
                            min_duration_seconds,
                        )
                        return

                    log_lines_str = "\n".join(ffmpeg_proc.log_history)
                    try:
                        loudness_str = (
                            log_lines_str.split("Integrated loudness")[1]
                            .split("I:")[1]
                            .split("LUFS")[0]
                        )
                        loudness = float(loudness_str.strip())
                    except (IndexError, ValueError, AttributeError):
                        self.logger.debug(
                            "Could not determine loudness of %s from buffer analysis",
                            streamdetails.uri,
                        )
                        return

                    if loudness <= LOUDNESS_MEASUREMENT_MIN_LUFS:
                        self.logger.debug(
                            "Loudness measurement for %s discarded: "
                            "%s LUFS is below the reliability threshold (%s LUFS)",
                            streamdetails.uri,
                            loudness,
                            LOUDNESS_MEASUREMENT_MIN_LUFS,
                        )
                        return

                    await self.mass.music.set_loudness(
                        item_id, provider, loudness, media_type=media_type
                    )
                    # update the in-memory streamdetails so subsequent seeks
                    # can use measurement-based normalization instead of dynamic
                    streamdetails.loudness = loudness
                    self.logger.debug(
                        "Loudness measurement for %s: %s LUFS",
                        streamdetails.uri,
                        loudness,
                    )
            except Exception as err:
                self.logger.debug("Loudness analysis from buffer failed: %s", err)

        async def _attach() -> None:
            # check if loudness already exists
            if await self.mass.music.get_loudness(item_id, provider, media_type=media_type):
                return
            self.logger.debug("Attached loudness analyzer to buffer for %s", streamdetails.uri)
            audio_buffer.register_chunk_callback(_on_chunk)
            # start the FFmpeg analysis process
            await _run_analysis()

        self.mass.create_task(_attach)

    def get_player_dsp_details(
        self, player: Player, group_preventing_dsp: bool = False
    ) -> DSPDetails:
        """
        Return executable filters and matching output details for a player.

        :param protocol_id: ID of the protocol that renders the audio.
        :param input_format: PCM format entering player-specific processing.
        :param output_format: Furthest downstream output format known to the server.
        :param shared_player_ids: The other protocols receiving this identical output path, as
            the rendering protocol names its group members. An empty iterable marks a path that
            can gain shared destinations later.
        :param handoff_format: Earlier provider handoff format when it differs.
        :param queue_id: Explicit queue identifier for the processing snapshot.
        :param session_id: Explicit queue session identifier for the processing snapshot.
        :param queue_item_id: Queue item for a single-item output path.
        :param channel: The channel a speaker of the multi-channel player plays, in place
            of the configured output channels.
        :param with_subwoofer: Whether the subwoofer of that multi-channel player plays along,
            which takes over the bass of this speaker.
        """
        dsp_config = self.mass.config.get_player_dsp_config(player.player_id)
        dsp_state = DSPState.ENABLED if dsp_config.enabled else DSPState.DISABLED
        if dsp_state == DSPState.ENABLED and (
            group_preventing_dsp or is_grouping_preventing_dsp(player)
        ):
            dsp_state = DSPState.DISABLED_BY_UNSUPPORTED_GROUP
            dsp_config = DSPConfig(enabled=False)
        elif dsp_state == DSPState.DISABLED:
            dsp_config = DSPConfig(enabled=False)

        dsp_config.filters = [x for x in dsp_config.filters if x.enabled]

        output_limiter = self.is_output_limiter_enabled(player)
        return DSPDetails(
            state=dsp_state,
            input_gain=dsp_config.input_gain,
            filters=dsp_config.filters,
            output_gain=dsp_config.output_gain,
            output_limiter=output_limiter,
            output_format=player.extra_data.get("output_format", None),
        )

    def get_stream_dsp_details(self, queue_id: str) -> dict[str, DSPDetails]:
        """Return DSP details of all players playing this queue, keyed by player_id."""
        player = self.mass.players.get_player(queue_id)
        dsp: dict[str, DSPDetails] = {}
        assert player is not None
        group_preventing_dsp = is_grouping_preventing_dsp(player)
        output_format = None
        is_external_group = False

        if player.player_id.startswith(SGP_PREFIX):
            if group_preventing_dsp:
                sgp_player = cast("SyncGroupPlayer", player)
                if sync_leader := sgp_player.sync_leader:
                    output_format = sync_leader.extra_data.get("output_format", None)
        else:
            details = self.get_player_dsp_details(player)
            dsp[player.player_id] = details
            if group_preventing_dsp:
                output_format = player.extra_data.get("output_format", None)
            is_external_group = player.state.type in (PlayerType.GROUP, PlayerType.STEREO_PAIR)

        if player and player.state.group_members and not is_external_group:
            for child_id in player.state.group_members:
                if child_id in dsp:
                    continue
                if child_player := self.mass.players.get_player(child_id):
                    dsp[child_id] = self.get_player_dsp_details(
                        child_player, group_preventing_dsp=group_preventing_dsp
                    )
                    if group_preventing_dsp:
                        dsp[child_id].output_format = output_format
        return dsp

    def is_output_limiter_enabled(self, player: Player) -> bool:
        """Check if the player has the output limiter enabled."""
        deciding_player_id = player.player_id
        if player.state.active_group:
            deciding_player_id = player.state.active_group
        elif player.state.synced_to:
            deciding_player_id = player.state.synced_to
        output_limiter_enabled = self.mass.config.get_raw_player_config_value(
            deciding_player_id,
            CONF_ENTRY_OUTPUT_LIMITER.key,
            CONF_ENTRY_OUTPUT_LIMITER.default_value,
        )
        return bool(output_limiter_enabled)

    def get_player_filter_params(
        self, player_id: str, input_format: AudioFormat, output_format: AudioFormat
    ) -> list[str]:
        """Get player specific filter parameters for ffmpeg (if any)."""
        filter_params = []

        player = self.mass.players.get_player(player_id)
        dsp_player_id = player_id
        if player and player.protocol_parent_id:
            dsp_player_id = player.protocol_parent_id
        dsp = self.mass.config.get_player_dsp_config(dsp_player_id)
        limiter_enabled = True

        if player:
            if is_grouping_preventing_dsp(player):
                dsp.enabled = False
            elif player.provider.domain == "player_group" and (
                PlayerFeature.MULTI_DEVICE_DSP not in player.state.supported_features
            ):
                if player.state.group_members:
                    child_player = self.mass.players.get_player(player.state.group_members[0])
                    assert child_player is not None
                    dsp = self.mass.config.get_player_dsp_config(child_player.player_id)
                else:
                    dsp.enabled = False

            player.extra_data["output_format"] = output_format
            if player.protocol_parent_id:
                parent_player = self.mass.players.get_player(player.protocol_parent_id)
                if parent_player:
                    parent_player.extra_data["output_format"] = output_format

            limiter_enabled = self.is_output_limiter_enabled(player)

        enabled_filters = [dsp_filter for dsp_filter in dsp.filters if dsp_filter.enabled]
        # a neutral filter (0 dB gain, centered balance) emits no params; exclude
        # it so it is not reported as an active, non-bit-perfect stage
        effective_filters: list[DSPFilter] = []
        if dsp.enabled:
            if dsp.input_gain != 0:
                filter_params.append(f"volume={dsp.input_gain}dB")
            ir_dir = os.path.join(self.mass.storage_path, DSP_IRS_DIRNAME)
            known_ir_ids = {record["ir_id"] for record in self.mass.config.get_dsp_irs()}
            for dsp_filter in enabled_filters:
                if isinstance(dsp_filter, ConvolutionFilter) and dsp_filter.ir_id:
                    # ffmpeg fails to open the graph if the impulse response file is gone,
                    # which costs the player all audio, so drop the filter instead
                    if dsp_filter.ir_id not in known_ir_ids:
                        self.logger.warning(
                            "Skipping the convolution filter of player %s: "
                            "impulse response %s is not stored",
                            protocol_id,
                            dsp_filter.ir_id,
                        )
                        continue
                params = filter_to_ffmpeg_params(dsp_filter, input_format, ir_dir=ir_dir)
                if not params:
                    continue
                filter_params.extend(params)
                effective_filters.append(dsp_filter)
            if dsp.output_gain != 0:
                filter_params.append(f"volume={dsp.output_gain}dB")

        channel_value = (
            SPEAKER_CHANNEL_OUTPUT.get(channel, "stereo")
            if channel is not None
            else self._get_output_channels(player, protocol_id)
        )
        source_channel = None
        channel_mix = ""
        # a single channel source is already the downmix and holds no FL/FR to select
        # from, where a pan would silently resolve every gain to zero
        if input_format.channels > 1:
            if channel_value == "left":
                source_channel = AudioChannel.FL
                channel_mix = "FL"
            elif channel_value == "right":
                source_channel = AudioChannel.FR
                channel_mix = "FR"
            elif channel_value == "mono":
                # both source channels feed the downmix, so report ALL to keep the
                # output from ever being presented as bit perfect
                source_channel = AudioChannel.ALL
                channel_mix = "0.5*FL+0.5*FR"
        if channel_mix:
            # the pan runs in the command that emits the handoff format, and it feeds
            # every channel of it explicitly: leaving ffmpeg to upmix from a single
            # channel costs 3 dB through its rematrix
            if (handoff_format or output_format).channels == 1:
                filter_params.append(f"pan=mono|c0={channel_mix}")
            else:
                filter_params.append(f"pan=stereo|c0={channel_mix}|c1={channel_mix}")
        splits_bass = channel == SpeakerChannel.LFE or with_subwoofer
        if splits_bass:
            filter_params.extend(
                self._get_crossover_params(
                    protocol_id, input_format, subwoofer=channel == SpeakerChannel.LFE
                )
            )

        output_details = AudioOutputDetails(
            player_ids=sorted(destination_player_ids),
            dsp=AudioDSPDetails(
                state=dsp_state,
                input_gain=dsp.input_gain if dsp.enabled else 0.0,
                filters=effective_filters,
                output_gain=dsp.output_gain if dsp.enabled else 0.0,
                preset_id=dsp.preset_id,
            ),
            # together the speakers of a multi-channel player play every channel, so of a
            # speaker only the mono sum is reported
            source_channel=(
                source_channel if channel is None or source_channel == AudioChannel.ALL else None
            ),
            output_format=output_format,
        )
        output_plan = AudioOutputPlan(
            filter_params=filter_params,
            output_details=output_details,
            # the crossover is no filter of the user, so it is not listed with those. It
            # counts for every speaker of the player, also for one it leaves as it is
            alters_audio=splits_bass
            and any(
                self._get_crossover_params(protocol_id, input_format, subwoofer=subwoofer)
                for subwoofer in (True, False)
            ),
            input_format=input_format,
            handoff_format=handoff_format,
            dsp_config_id=dsp_config_id,
        )
        if queue_id is not None and session_id is not None:
            self.mass.streams.audio_processing.update_output(
                destination_player_id,
                output_plan,
                shared_player_ids=resolved_shared_player_ids,
                queue_id=queue_id,
                session_id=session_id,
                queue_item_id=queue_item_id,
            )
        self.logger.log(
            VERBOSE_LOG_LEVEL,
            "Generated ffmpeg params for player %s: %s",
            protocol_id,
            filter_params,
        )
        return output_plan

    async def get_output_format(
        self,
        output_format_str: str,
        player: PlayerProtocol,
        content_sample_rate: int,
        content_bit_depth: int,
    ) -> AudioFormat:
        """
        Parse (player specific) output format details for given format string.

        :param output_format_str: The codec the player asked for.
        :param player: The player the audio is encoded for.
        :param content_sample_rate: Sample rate of the internal PCM being encoded.
        :param content_bit_depth: Bit depth of the internal PCM being encoded.
        :param media_type: Media type being streamed.
        :param source_bit_depth: Bit depth of the source (see ``bit_depth_of_source``), which
            is not the same as ``content_bit_depth`` once the internal PCM is widened for
            processing.
        """
        content_type: ContentType = ContentType.try_parse(output_format_str)
        supported_rates_conf = cast(
            "list[tuple[str, str]]",
            await self.mass.config.get_player_config_value(
                player.player_id, CONF_SAMPLE_RATES, unpack_splitted_values=True
            ),
        )
        output_channels_str = self.mass.config.get_raw_player_config_value(
            player.player_id, CONF_OUTPUT_CHANNELS, "stereo"
        )
        supported_sample_rates = tuple(int(x[0]) for x in supported_rates_conf)

        if not supported_sample_rates or content_sample_rate in supported_sample_rates:
            output_sample_rate = content_sample_rate
        else:
            output_sample_rate = max(supported_sample_rates)

        # only consider bit depths that are actually paired with the chosen sample rate
        bit_depths_for_rate = [
            int(bd) for (sr, bd) in supported_rates_conf if int(sr) == output_sample_rate
        ]
        output_bit_depth = min(content_bit_depth, max(bit_depths_for_rate, default=16))

        if not content_type.is_lossless():
            # no point in having a higher bit depth for lossy formats
            output_bit_depth = 16
            output_sample_rate = min(48000, output_sample_rate)
        if output_format_str == "pcm":
            content_type = ContentType.from_bit_depth(output_bit_depth)
        fmt = AudioFormat(
            content_type=content_type,
            sample_rate=output_sample_rate,
            bit_depth=output_bit_depth,
            channels=1 if output_channels_str != "stereo" else 2,
        )

    async def select_flow_format(self, player: Player) -> AudioFormat:
        """Parse (player specific) flow stream PCM format."""
        supported_rates_conf = cast(
            "list[tuple[str, str]]",
            await self.mass.config.get_player_config_value(
                player.player_id, CONF_SAMPLE_RATES, unpack_splitted_values=True
            ),
        )
        supported_sample_rates = tuple(int(x[0]) for x in supported_rates_conf)
        output_sample_rate = INTERNAL_PCM_FORMAT.sample_rate
        for sample_rate in (192000, 96000, 48000, 44100):
            if sample_rate in supported_sample_rates:
                output_sample_rate = sample_rate
                break
        return AudioFormat(
            content_type=INTERNAL_PCM_FORMAT.content_type,
            sample_rate=output_sample_rate,
            bit_depth=INTERNAL_PCM_FORMAT.bit_depth,
            channels=2,
        )

    async def select_pcm_format(
        self,
        player: PlayerProtocol,
        streamdetails: StreamDetails,
        crossfade_enabled: bool,
        overlay_active: bool = False,
    ) -> AudioFormat:
        """
        Select the internal PCM format for streaming a queue item.

        Uses F32 (float32) when audio processing is expected (volume normalization,
        crossfade, DSP) for extra headroom. Falls back to the source material's
        native bit depth when no processing is needed, avoiding unnecessary conversion.

        :param player: The player requesting the stream.
        :param streamdetails: Stream details for the current item.
        :param crossfade_enabled: Whether crossfade is enabled for this stream.
        :param overlay_active: Whether an audio overlay will be mixed into this stream.
        """
        supported_rates_conf = cast(
            "list[tuple[str, str]]",
            await self.mass.config.get_player_config_value(
                player.player_id, CONF_SAMPLE_RATES, unpack_splitted_values=True
            ),
        )
        supported_sample_rates = tuple(int(x[0]) for x in supported_rates_conf)
        output_sample_rate = max(
            (r for r in supported_sample_rates if r <= streamdetails.audio_format.sample_rate),
            default=48000,
        )

        # determine if audio processing will be applied
        # if so, use F32 for headroom; otherwise use source bit depth
        needs_processing = (
            smartfades_enabled
            or streamdetails.volume_normalization_mode != VolumeNormalizationMode.DISABLED
            or self.mass.config.get_player_dsp_config(player.player_id).enabled
        )

        if needs_processing:
            content_type = INTERNAL_PCM_FORMAT.content_type
            bit_depth = INTERNAL_PCM_FORMAT.bit_depth
        else:
            bit_depth = streamdetails.audio_format.bit_depth
            content_type = ContentType.from_bit_depth(bit_depth)

        pcm_format = AudioFormat(
            sample_rate=output_sample_rate,
            content_type=content_type,
            bit_depth=bit_depth,
            # fold surround sources down to stereo right at the decode step: no
            # output format carries more than two channels, so a wider PCM format
            # only makes every bytes-to-seconds sum on the stream come out short
            channels=min(streamdetails.audio_format.channels, 2),
        )
        if crossfade_enabled or overlay_active:
            pcm_format.channels = 2

        return pcm_format

    async def get_queue_item_stream(
        self,
        queue_item: QueueItem,
        pcm_format: AudioFormat,
        seek_position: float = 0,
        playback_speed: float = 1.0,
        raise_on_error: bool = True,
        session_id: str | None = None,
        prepared_buffer: AudioBuffer | None = None,
        exact_seek: bool = False,
        consumer_connected: Callable[[], bool] | None = None,
        seek_position_ms: int | None = None,
    ) -> AsyncGenerator[bytes]:
        """
        Get the (PCM) audio stream for a single queue item.

        Audio is always served from the AudioBuffer which stores raw decoded PCM.
        Volume normalization and other filters are applied on-the-fly when reading
        from the buffer.
        """
        streamdetails = queue_item.streamdetails
        assert streamdetails
        filter_params: list[str] = []

        logger = self.logger.getChild("queue_item_stream")

        # re-evaluate normalization mode: the background loudness analyzer may have
        # updated streamdetails.loudness since get_stream_details was called
        if streamdetails.queue_id:
            core_config = await self.mass.config.get_core_config("streams")
            player_settings = await self.mass.config.get_player_config(streamdetails.queue_id)
            streamdetails.volume_normalization_mode = get_normalization_mode(
                core_config, player_settings, streamdetails
            )

        # get or create the AudioBuffer (stores raw decoded PCM). This runs before the
        # filters are built because a source-capacity reselection can hand back another
        # provider's streamdetails, which everything below must then work with.
        seek_position_ms = int(seek_position * 1000)
        try:
            if prepared_buffer is not None:
                if streamdetails.buffer is not prepared_buffer or not prepared_buffer.is_valid(
                    seek_position_ms
                ):
                    raise AudioError("Prepared crossfade buffer is no longer available")
                audio_buffer = prepared_buffer
            else:
                audio_buffer = await self.get_audio_buffer(
                    queue_item, seek_position_ms=seek_position_ms, reason="streaming"
                )
        except AudioError as err:
            streamdetails.stream_error = True
            if raise_on_error:
                raise
            logger.error(
                "AudioError while preparing queue item %s (%s): %s",
                queue_item.name,
                streamdetails.uri,
                err,
            )
            return
        streamdetails = queue_item.streamdetails
        assert streamdetails  # for type checking
        if normalization_override is not None:
            # a capacity reselection hands back freshly resolved details, so the
            # crossfade's intro/body normalization pin must be re-applied to them
            streamdetails.volume_normalization_mode = normalization_override

        # handle volume normalization
        gain_correct: float | None = None
        if streamdetails.volume_normalization_mode == VolumeNormalizationMode.DYNAMIC:
            filter_rule = (
                f"loudnorm=I={streamdetails.target_loudness}"
                ":TP=-2.0:LRA=10.0:offset=0.0:print_format=json"
            )
            filter_params.append(filter_rule)
        elif streamdetails.volume_normalization_mode == VolumeNormalizationMode.FIXED_GAIN:
            config_key = (
                CONF_VOLUME_NORMALIZATION_FIXED_GAIN_TRACKS
                if streamdetails.media_type == MediaType.TRACK
                else CONF_VOLUME_NORMALIZATION_FIXED_GAIN_RADIO
            )
            gain_value = self.mass.streams.get_config_value(config_key, return_type=float)
            gain_correct = round(gain_value, 2)
            filter_params.append(f"volume={gain_correct}dB")
        elif streamdetails.volume_normalization_mode == VolumeNormalizationMode.MEASUREMENT_ONLY:
            target_loudness = (
                float(streamdetails.target_loudness)
                if streamdetails.target_loudness is not None
                else 0.0
            )
            if streamdetails.prefer_album_loudness and streamdetails.loudness_album is not None:
                gain_correct = target_loudness - float(streamdetails.loudness_album)
            elif streamdetails.loudness is not None:
                gain_correct = target_loudness - float(streamdetails.loudness)
            else:
                gain_correct = 0.0
            gain_correct = round(gain_correct, 2)
            filter_params.append(f"volume={gain_correct}dB")
        streamdetails.volume_normalization_gain_correct = gain_correct
        # a positive gain can push peaks past full scale; a player's DSP chain owns its limiting
        if (
            gain_correct is not None
            and gain_correct > 0
            and not self._is_dsp_active_for_queue(streamdetails.queue_id)
        ):
            filter_params.append(
                f"alimiter=limit={NORMALIZATION_LIMITER_CEILING_DB}dB"
                ":level=false:asc=true:latency=true"
            )

        # handle playback speed
        if playback_speed != 1.0:
            filter_params.append(f"atempo={playback_speed}")

        # handle optional fade-in
        if streamdetails.fade_in:
            filter_params.insert(0, "afade=type=in:start_time=0:duration=3")

        logger.log(
            VERBOSE_LOG_LEVEL,
            "Starting queue item stream for %s (%s)"
            " - using fade-in: %s"
            " - using volume normalization: %s"
            " - using playback speed: %s",
            queue_item.name,
            streamdetails.uri,
            streamdetails.fade_in,
            streamdetails.volume_normalization_mode,
            playback_speed,
        )

        # get or create the AudioBuffer (stores raw decoded PCM)
        seek_position_ms = int(seek_position * 1000)
        audio_buffer = await AudioBuffer.get_buffer(
            mass=self.mass,
            streamdetails=streamdetails,
            seek_position_ms=seek_position_ms,
            reason="streaming",
        )

        # read from buffer with filters applied (volume normalization, speed, fade-in, etc.)
        # if no processing needed, this yields directly from the buffer
        media_stream_gen = audio_buffer.get_stream(
            output_format=pcm_format,
            seek_position_ms=seek_position_ms,
            filter_params=filter_params if filter_params else None,
        )

        first_chunk_received = False
        bytes_received = 0
        finished = False
        next_buffer_triggered = False
        stream_started_at = asyncio.get_event_loop().time()
        try:
            # hydrate loudness from audio analysis (just-in-time, so that a measurement
            # completed during a previous play is picked up here). A live analyzer run
            # may have already populated streamdetails.loudness in memory — don't clobber
            # that, and don't clobber a value set upstream by the music provider.
            if streamdetails.loudness is None:
                if analysis := await self.mass.streams.audio_analysis.get_audio_analysis(
                    streamdetails.item_id,
                    streamdetails.provider,
                    media_type=streamdetails.media_type,
                    # provider loudness wins; the builtin measurement is the per-field fallback
                    priority=LOUDNESS_PROVIDER_PRIORITY,
                ):
                    if analysis.loudness_integrated is not None:
                        streamdetails.loudness = round(analysis.loudness_integrated, 2)
                    if analysis.loudness_album is not None and streamdetails.loudness_album is None:
                        streamdetails.loudness_album = round(analysis.loudness_album, 2)

                # re-evaluate normalization mode: the background loudness analyzer may have
                # updated streamdetails.loudness since get_stream_details was called
                if streamdetails.queue_id:
                    volume_normalization_enabled = (
                        self.mass.config.get_effective_player_queue_config_value(
                            streamdetails.queue_id, CONF_VOLUME_NORMALIZATION, CONF_VALUE_ENABLED
                        )
                        != CONF_VALUE_DISABLED
                    )
                # trigger pre-buffering of the next track well before end
                # to ensure the raw PCM is ready when the next track needs to be streamed
                if (
                    not next_buffer_triggered
                    and streamdetails.duration
                    and (queue := self.mass.player_queues.get_active_queue(queue_item.queue_id))
                    and queue.next_item
                    and (bytes_received / pcm_format.pcm_sample_size + seek_position)
                    >= streamdetails.duration - 60
                    and (
                        next_item := self.mass.player_queues.get_next_item(
                            queue_item.queue_id, queue_item.queue_item_id
                        )
                    )
                    and next_item.queue_item_id != queue_item.queue_item_id
                    and next_item.media_type in (MediaType.TRACK, MediaType.SOUND_EFFECT)
                ):
                    next_buffer_triggered = True
                    self.mass.player_queues.prepare_next_audio_buffer(
                        queue_item.queue_id, queue_item.queue_item_id
                    )
                yield chunk
                del chunk
            finished = True
        except AudioError as err:
            streamdetails.stream_error = True
            # revoke availability when the stream never produced any audio
            if bytes_received == 0 and not isinstance(err, ProviderStreamLimitError):
                queue_item.available = False
            if raise_on_error:
                raise
            logger.error(
                "AudioError while streaming queue item %s (%s): %s",
                queue_item.name,
                streamdetails.uri,
                err,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            streamdetails.stream_error = True
            if raise_on_error:
                raise
            logger.exception(
                "Unexpected error while streaming queue item %s (%s)",
                queue_item.name,
                streamdetails.uri,
            )
        finally:
            seconds_streamed = bytes_received / pcm_format.pcm_sample_size
            streamdetails.seconds_streamed = seconds_streamed
            logger.log(
                VERBOSE_LOG_LEVEL,
                "Starting queue item stream for %s (%s)"
                " - using fade-in: %s"
                " - using volume normalization: %s"
                " - using playback speed: %s",
                queue_item.name,
                streamdetails.uri,
                streamdetails.fade_in,
                streamdetails.volume_normalization_mode,
                playback_speed,
            )
            if (finished or seconds_streamed >= 90) and (
                music_prov := self.mass.get_provider(streamdetails.provider)
            ):
                if TYPE_CHECKING:
                    assert isinstance(music_prov, MusicProvider)
                self.mass.create_task(music_prov.on_streamed(streamdetails))

            if (
                streamdetails.queue_id
                and (
                    queue_data := self.mass.player_queues.queue_data_or_none(streamdetails.queue_id)
                )
                and (processing_session_id := session_id or queue_data.session_id)
            ):
                self.mass.streams.audio_processing.update_item_runtime(
                    queue_id=streamdetails.queue_id,
                    session_id=processing_session_id,
                    queue_item_id=queue_item.queue_item_id,
                    input_format=audio_buffer.pcm_format,
                    pcm_format=pcm_format,
                    normalization=get_normalization_details(streamdetails, gain_correct),
                    playback_speed=playback_speed,
                    alters_audio=streamdetails.fade_in,
                )
            # read from buffer with filters applied (volume normalization, speed, fade-in, etc.)
            # if no processing needed, this yields directly from the buffer
            media_stream_gen = audio_buffer.get_stream(
                output_format=pcm_format,
                seek_position_ms=seek_position_ms,
                filter_params=filter_params or None,
                exact_seek=exact_seek,
                gain_stage=gain_stage,
            )

            first_chunk_received = False
            bytes_received = 0
            finished = False
            start_reported = False
            next_buffer_triggered = False
            hinted_item_id: str | None = None
            stream_started_at = asyncio.get_event_loop().time()
            try:
                async for chunk in media_stream_gen:
                    bytes_received += len(chunk)
                    if not first_chunk_received:
                        first_chunk_received = True
                        logger.log(
                            VERBOSE_LOG_LEVEL,
                            "First audio chunk received for %s (%s) after %.2f seconds",
                            queue_item.name,
                            streamdetails.uri,
                            asyncio.get_event_loop().time() - stream_started_at,
                        )
                        # the same streamdetails serve every stream of this playback (a seek,
                        # a reconnect, a crossfade intro and its body); only the first one,
                        # the one that finds no streamed seconds yet, starts the playback
                        if streamdetails.seconds_streamed is None:
                            start_reported = self._notify_provider_stream_started(streamdetails)
                    # trigger pre-buffering of the next item well before end
                    # to ensure the raw PCM is ready when the next item needs to be streamed.
                    # tracks and sound effects are finite files that fill and close immediately;
                    # live sources (radio, audio_source) open an upstream connection that would
                    # sit idle and likely time out before the player actually consumes it.
                    # For a realtime source the fill-complete signal usually prepares the next
                    # item first; this trigger covers a fill that completed before the player
                    # fetched the item.
                    if (
                        not next_buffer_triggered
                        and streamdetails.duration
                        and (bytes_received / pcm_format.pcm_sample_size + seek_position)
                        >= streamdetails.duration - NEXT_ITEM_LEAD_SECONDS
                        and (
                            next_item := self.mass.player_queues.get_next_item(
                                queue_item.queue_id, queue_item.queue_item_id
                            )
                        )
                        and next_item.queue_item_id != queue_item.queue_item_id
                        and next_item.media_type in (MediaType.TRACK, MediaType.SOUND_EFFECT)
                    ):
                        next_buffer_triggered = True
                        self.mass.player_queues.prepare_next_audio_buffer(
                            queue_item.queue_id, queue_item.queue_item_id
                        )
                    # a realtime source can only line up the next item while it still delivers
                    # this one, and it can be well ahead of what the player read: hint by how
                    # far the source is, and again when another item comes to follow this one
                    if (
                        audio_buffer.is_realtime
                        and not audio_buffer.eof
                        and streamdetails.duration
                        and audio_buffer.first_buffered_chunk + audio_buffer.seconds_available
                        >= streamdetails.duration - NEXT_ITEM_LEAD_SECONDS
                        and (
                            next_item := self.mass.player_queues.get_next_item(
                                queue_item.queue_id, queue_item.queue_item_id
                            )
                        )
                        and next_item.queue_item_id
                        not in (queue_item.queue_item_id, hinted_item_id)
                    ):
                        hinted_item_id = next_item.queue_item_id
                        self.mass.player_queues.hint_next_item(
                            queue_item.queue_id, queue_item.queue_item_id
                        )
                    yield chunk
                    del chunk
                finished = True
            except AudioError as err:
                streamdetails.stream_error = True
                # revoke availability when the stream never produced any audio
                if bytes_received == 0 and not isinstance(
                    err, ProviderStreamLimitError | RadioStreamRefusedError
                ):
                    queue_item.available = False
                # the source failed, as opposed to the reading of the audio it delivered
                if audio_buffer.has_error and not isinstance(err, ProviderStreamLimitError):
                    self.mass.player_queues.report_source_failure(queue_item, session_id)
                if raise_on_error:
                    raise
                logger.error(
                    "AudioError while streaming queue item %s (%s): %s",
                    queue_item.name,
                    streamdetails.uri,
                    err,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                streamdetails.stream_error = True
                if raise_on_error:
                    raise
                logger.exception(
                    "Unexpected error while streaming queue item %s (%s)",
                    queue_item.name,
                    streamdetails.uri,
                )
            finally:
                seconds_streamed = bytes_received / pcm_format.pcm_sample_size
                streamdetails.seconds_streamed = seconds_streamed
                logger.log(
                    VERBOSE_LOG_LEVEL,
                    "stream %s for %s in %.2f seconds - seconds streamed/buffered: %.2f",
                    "aborted" if not finished else "finished",
                    streamdetails.uri,
                    asyncio.get_event_loop().time() - stream_started_at,
                    seconds_streamed,
                )
                self._notify_provider_streamed(
                    streamdetails, finished, seconds_streamed, start_reported
                )
                # closed here rather than by the garbage collector, so the buffer sees
                # this reader leave when the stream ends
                await media_stream_gen.aclose()
        finally:
            if loudness_estimate is not None and not loudness_estimate[1].done():
                loudness_estimate[1].cancel()
            self._claim_item(claim, None)
            buffer_user.release()

    async def get_queue_item_stream_with_smartfade(  # noqa: C901, PLR0912
        self,
        player: PlayerProtocol,
        queue_item: QueueItem,
        pcm_format: AudioFormat,
        crossfade_mode: CrossfadeMode = CrossfadeMode.SMART_CROSSFADE,
        standard_crossfade_duration: int = 10,
        session_id: str | None = None,
        consumer_connected: Callable[[], bool] | None = None,
        start_ms: int | None = None,
        marks: ItemStreamMarks | None = None,
        player_id: str | None = None,
    ) -> AsyncGenerator[bytes]:
        """
        Return one queue item with a crossfade into the next item.

        :param player: Player consuming the stream.
        :param queue_item: Queue item to stream.
        :param pcm_format: Shared PCM format.
        :param crossfade_mode: Mode of the transition into the next item; DISABLED only
            plays the fade the item before mixed into this one.
        :param standard_crossfade_duration: Configured standard crossfade duration.
        :param session_id: Queue session that owns processing-detail updates; only a fade
            mixed in this session plays into the item.
        :param consumer_connected: Reports whether the consumer of this stream is still
            connected; once it reports False, no source is opened for the item and no
            fade into the next item is prepared.
        :param start_ms: The position in the item to go on from, for a stream that takes
            over where another stream of the item was left: it plays no fade into the
            item, reports none and stores no duration.
        :param marks: Takes the points where the fade into the item ends and where the
            held tail of the item starts.
        :param player_id: The id the stream was asked for under. The fade into the next item
            is made for the player that renders under that id by then, such as the new
            leader of a group.
        """
        queue = self.mass.player_queues.get(queue_item.queue_id)
        if not queue:
            raise RuntimeError(f"Queue {queue_item.queue_id} not found")

        streamdetails = queue_item.streamdetails
        assert streamdetails
        # Popped only when it is this item's: the mix continuation is a one-shot
        # generator, so a duplicate prefetch of the same url must not consume its
        # twin's audio - while a request for another item must not steal (and
        # close) a boundary that still belongs to the item after it.
        handover = self._crossfade_handover.get(queue.queue_id)
        if handover is not None and handover.queue_item_id == queue_item.queue_item_id:
            self._crossfade_handover.pop(queue.queue_id, None)
        elif handover is not None:
            # a leftover boundary for another item (a skip landed in between);
            # left in place for its own request, replaced by the next publish
            handover = None
        if handover is None and not streamdetails.seek_position:
            # the outgoing stream may still be building this item's fade. A seek
            # discards the fade below either way, and waiting for one would only
            # hold the response open on audio that is about to be thrown away.
            handover = await self._await_pending_crossfade(queue, queue_item)

        if handover and streamdetails.seek_position > 0:
            # don't do crossfade when seeking into track; the mix would never be
            # consumed, and an unconsumed one holds its incoming stream open
            self.logger.debug(
                "Discarding crossfade data for queue %s - seeking into track (pos=%s)",
                queue.display_name,
                streamdetails.seek_position,
            )
            await handover.close()
            handover = None
        if not handover:
            self.logger.debug(
                "No crossfade data available for queue %s (queue_item_id=%s)",
                queue.display_name,
                queue_item.queue_item_id,
            )

        self.logger.debug(
            "Start Streaming queue track: %s (%s) for queue %s on player %s"
            "- crossfade mode: %s "
            "- crossfading from previous track: %s ",
            queue_item.streamdetails.uri if queue_item.streamdetails else "Unknown URI",
            queue_item.name,
            queue.display_name,
            player.name,
            crossfade_mode,
            "true" if handover else "false",
        )
        # report the fade this item was actually faded into; the fade leaving it is
        # only known once the next item's overlap has been selected further down
        self._report_crossfade_mode(
            queue.queue_id,
            queue_item,
            pcm_format,
            handover.crossfade_mode if handover else CrossfadeMode.DISABLED,
            session_id,
            # only radio carries an overlay outside flow mode, and this path is tracks-only
            overlay_enabled=False,
        )

        buffer = b""
        bytes_written = 0
        # calculate crossfade buffer size (the ceiling; a slow source's boundary
        # carries whatever its buffer held at EOF, which can be less)
        crossfade_buffer_duration = (
            SMART_CROSSFADE_DURATION
            if crossfade_mode == CrossfadeMode.SMART_CROSSFADE
            else standard_crossfade_duration
        )
        crossfade_buffer_duration: float
        if crossfade_mode == CrossfadeMode.DISABLED:
            crossfade_buffer_duration = 0
        elif tail_overlap is not None:
            # a declared overlap is held back exactly
            crossfade_buffer_duration = tail_overlap.duration
            if crossfade_buffer_duration < MIN_VOICE_OVER_DURATION:
                crossfade_buffer_duration = 0
        else:
            crossfade_buffer_duration = (
                SMART_CROSSFADE_DURATION
                if crossfade_mode == CrossfadeMode.SMART_CROSSFADE
                else standard_crossfade_duration
            )
            crossfade_buffer_duration = min(
                crossfade_buffer_duration,
                int(streamdetails.duration / 2)
                if streamdetails.duration
                else crossfade_buffer_duration,
            )
            # skip crossfade if buffer would be too small to be meaningful
            if crossfade_buffer_duration < MIN_CROSSFADE_DURATION:
                crossfade_buffer_duration = 0
        # Ensure crossfade buffer size is aligned to frame boundaries
        # Frame size = bytes_per_sample * channels
        bytes_per_sample = pcm_format.bit_depth // 8
        frame_size = bytes_per_sample * pcm_format.channels
        crossfade_buffer_size = int(pcm_format.pcm_sample_size * crossfade_buffer_duration)
        # Round down to nearest frame boundary
        crossfade_buffer_size = (crossfade_buffer_size // frame_size) * frame_size
        fade_out_data: bytes | None = None
        uncredited_tail_bytes = 0
        # a declared overlap names the item it plays into, so its handoff is claimed
        # before the body streams: a player that fetches that item's url early then
        # waits for the mix (the clip bursts, so it lands within seconds) instead of
        # playing the intro itself
        handoff: asyncio.Event | None = None
        claimed_for: str | None = None
        if tail_overlap is not None and crossfade_buffer_size:
            handoff = asyncio.Event()
            claimed_for = tail_overlap.next_queue_item_id
            self._crossfade_pending[queue.queue_id] = (claimed_for, handoff)

        # a crossfade moves the position too, but only a seek of the request resumes the item
        resumed = handover is None and bool(streamdetails.seek_position)
        # pin the body to DYNAMIC when the intro was baked DYNAMIC,
        # else a late measurement flips it and causes a volume jump
        norm_override: VolumeNormalizationMode | None = None
        if handover and handover.normalization_mode == VolumeNormalizationMode.DYNAMIC:
            norm_override = VolumeNormalizationMode.DYNAMIC

        exact_buffer_seek = crossfade_data is not None
        if crossfade_data:
            # yield the second half of the crossfade from the previous track first
            # (optionally resample if previous track's format doesn't match current track's format)
            if crossfade_data.pcm_format != pcm_format:
                async for _chunk in resample_pcm_audio(
                    crossfade_data.data, crossfade_data.pcm_format, pcm_format
                ):
                    yield _chunk
                    bytes_written += len(_chunk)
            else:
                for pcm_slice in iter_pcm_slices(crossfade_data.data, pcm_format, 1000):
                    yield pcm_slice
                    await asyncio.sleep(0)
                bytes_written += len(crossfade_data.data)
            # skip past the source media already consumed by the crossfade
            discard_position = crossfade_data.fade_in_media_duration
            crossfade_data = None
            self._crossfade_data.pop(queue.queue_id, None)
        else:
            discard_seconds = streamdetails.seek_position
            discard_leftover = 0

        # Yield the first crossfade_buffer_size worth of audio immediately
        # so playback starts right away. Only after that, start accumulating
        # the crossfade holdback buffer for the end-of-track crossfade.
        warmup_bytes = 0
        total_chunks_received = 0
        async for chunk in self.get_queue_item_stream(
            queue_item,
            pcm_format,
            seek_position=discard_seconds,
            playback_speed=cast("float", queue_item.extra_attributes.get("playback_speed", 1.0)),
        ):
            total_chunks_received += 1
            if tail_hold is not None:
                tail_hold.note_bytes(len(chunk))

            if warmup_bytes < crossfade_buffer_size:
                # warmup: yield directly, don't buffer
                yield chunk
                warmup_bytes += len(chunk)
                bytes_written += len(chunk)
                del chunk
                continue

            buffer += chunk
            del chunk
            # yield everything above the crossfade buffer
            while len(buffer) > crossfade_buffer_size:
                yield buffer[: pcm_format.pcm_sample_size]
                bytes_written += pcm_format.pcm_sample_size
                buffer = buffer[pcm_format.pcm_sample_size :]

        #### HANDLE END OF TRACK

        # get next track for crossfade
        # NOTE: during this phase (loading next track + mixing crossfade),
        # no audio is yielded to the player. The player must survive on its buffer.
        crossfade_start_time = asyncio.get_event_loop().time()
        next_queue_item: QueueItem | None
        try:
            async for chunk in item_stream:
                total_chunks_received += 1
                if total_chunks_received == 1 and queue_item.streamdetails:
                    source_buffer = queue_item.streamdetails.buffer
                tail_window.extend(chunk)
                del chunk
                hold_target = tail_hold_target(queue_item, crossfade_buffer_size, frame_size)
                if len(tail_window) <= hold_target:
                    await asyncio.sleep(0)
                    continue
                # yield everything above the window, in whole frames, so the window is
                # cut at exactly its size however the audio came in; a slice can run
                # short of a whole second, so credit what is actually yielded - a
                # nominal full-second credit inflates the play log and the reported
                # duration
                excess = (len(tail_window) - hold_target) // frame_size * frame_size
                while excess > 0:
                    pcm_slice = bytes(tail_window[: min(excess, pcm_format.pcm_sample_size)])
                    yield pcm_slice
                    bytes_written += len(pcm_slice)
                    excess -= len(pcm_slice)
                    del tail_window[: len(pcm_slice)]
                    await asyncio.sleep(0)

            if consumer_connected is not None and not consumer_connected():
                # the boundary work below loads the next item and claims its fade on behalf of
                # this stream, and the bookkeeping after it would write the empty stream back
                # as the item's duration: neither is for a stream that lost its consumer
                self._release_handoff(queue.queue_id, handoff)
                return

            #### HANDLE END OF TRACK
            if marks is not None:
                marks.source_read_out(bytes_written)

            # get next track for crossfade; without a fade out of this item, the next
            # item's own request loads it
            crossfade_start_time = asyncio.get_event_loop().time()
            next_queue_item: QueueItem | None = None
            if crossfade_mode != CrossfadeMode.DISABLED:
                try:
                    self.logger.debug(
                        "Preloading NEXT track for crossfade for queue %s", queue.display_name
                    )
                    next_queue_item = await self.mass.player_queues.load_next_queue_item(
                        queue.queue_id, queue_item.queue_item_id
                    )
                    # set index_in_buffer to prevent our next track is overwritten while
                    # preloading
                    if next_queue_item.streamdetails is None:
                        raise InvalidDataError(
                            f"No streamdetails for next queue item {next_queue_item.queue_item_id}"
                        )
                    self.mass.player_queues.fading_into(
                        queue.queue_id, next_queue_item.queue_item_id
                    )
                except QueueEmpty:
                    # end of queue reached, no next item
                    next_queue_item = None
                except MusicAssistantError as err:
                    # the held tail plays out plainly; the next item's own request loads it
                    self.logger.warning(
                        "Not fading into the next item on queue %s, it could not be loaded: %s",
                        queue.display_name,
                        err,
                    )
                    next_queue_item = None
        except BaseException:
            # the stream ends before its boundary: nothing will be mixed for a waiter
            self._release_handoff(queue.queue_id, handoff)
            # and the item's buffer sees its reader leave right away
            await item_stream.aclose()
            raise

        crossfade_allowed = False
        transition_mode = CrossfadeMode.DISABLED
        fade_in_buffer_duration = 0.0
        fade_in_playback_speed = 1.0
        # a fade needs enough of the outgoing track to overlap with; a holdback that
        # armed late (or not at all) leaves less than that
        min_fade_out_size = int(pcm_format.pcm_sample_size * MIN_CROSSFADE_DURATION)
        # Claim the handoff the moment the next item is known, before the awaits that
        # size the fade: the speaker can ask for that item's url during them, and a
        # marker registered afterwards would arrive too late to be waited for.
        handoff: asyncio.Event | None = None
        if next_queue_item is not None:
            handoff = asyncio.Event()
            self._crossfade_pending[queue.queue_id] = (
                next_queue_item.queue_item_id,
                handoff,
            )
        try:
            if (
                len(tail_window) >= min_fade_out_size
                and next_queue_item
                and next_queue_item.streamdetails
            ):
                fade_in_playback_speed = cast(
                    "float", next_queue_item.extra_attributes.get("playback_speed", 1.0)
                )
                crossfade_allowed = transition_mode != CrossfadeMode.DISABLED
        if not crossfade_allowed:
            # no crossfade enabled/allowed, just yield the buffer last part
            bytes_written += len(buffer)
            for pcm_slice in iter_pcm_slices(buffer, pcm_format, 1000):
                yield pcm_slice
                await asyncio.sleep(0)
        else:
            assert next_queue_item is not None
            # if crossfade is enabled, save fadeout part in buffer to pickup for next track
            fade_out_data = buffer
            buffer = b""
            try:
                # request next track's intro-part (in current track's pcm_format)
                async for chunk in self.get_queue_item_stream(
                    next_queue_item,
                    pcm_format,
                    playback_speed=cast(
                        "float", queue_item.extra_attributes.get("playback_speed", 1.0)
                    ),
                ):
                    buffer += chunk
                    del chunk
                    if len(buffer) >= crossfade_buffer_size:
                        break
                # both fade_out_data and buffer are in pcm_format — mix directly
                crossfade_bytes = await self.smart_fades_mixer.mix(
                    fade_in_part=buffer,
                    fade_out_part=fade_out_data,
                    fade_in_streamdetails=cast("StreamDetails", next_queue_item.streamdetails),
                    fade_out_streamdetails=streamdetails,
                    pcm_format=pcm_format,
                    standard_crossfade_duration=standard_crossfade_duration,
                    mode=smart_fades_mode,
                )
                # first half yielded now, second half stored for next track
                split_point = (len(crossfade_bytes) + 1) // 2
                crossfade_first = crossfade_bytes[:split_point]
                crossfade_second = crossfade_bytes[split_point:]
                del crossfade_bytes
                bytes_written += len(crossfade_first)
                # store second half BEFORE yielding first half to prevent data loss
                # if the generator is interrupted after the yield (e.g., player disconnect
                # causing the FFMpeg stdin feeder to be cancelled)
                self._crossfade_data[queue_item.queue_id] = CrossfadeData(
                    data=crossfade_second,
                    fade_in_size=len(buffer),
                    pcm_format=pcm_format,
                    queue_item_id=next_queue_item.queue_item_id,
                )
                crossfade_elapsed = asyncio.get_event_loop().time() - crossfade_start_time
                self.logger.debug(
                    "Stored crossfade data for queue %s"
                    " - next queue_item_id: %s (preparation took %.1fs)",
                    queue.display_name,
                    next_queue_item.queue_item_id,
                    crossfade_elapsed,
                )
                yield crossfade_first
            except Exception as err:
                # crossfade failed, fall back to just yielding the fade_out_data
                self.logger.warning(
                    "Crossfade failed for queue %s: %s",
                    queue.display_name,
                    err,
                )
                next_queue_item = None
                for pcm_slice in iter_pcm_slices(fade_out_data, pcm_format, 1000):
                    yield pcm_slice
                    await asyncio.sleep(0)
                bytes_written += len(fade_out_data)
                del fade_out_data
        # make sure the buffer gets cleaned up
        del tail_window
        # a capacity reselection inside the stream replaces the queue item's details,
        # so rebind before the writebacks land on an orphaned object
        streamdetails = queue_item.streamdetails or streamdetails
        # update duration details based on the actual pcm data we sent
        # this also accounts for crossfade and silence stripping
        seconds_streamed = bytes_written / pcm_format.pcm_sample_size
        streamdetails.seconds_streamed = seconds_streamed
        streamdetails.duration = int(streamdetails.seek_position + seconds_streamed)
        # propagate accurate duration to queue_item so UI displays it
        queue_item.duration = streamdetails.duration
        self.logger.debug(
            "Finished Streaming queue track: %s (%s) on queue %s "
            "- crossfade data prepared for next track: %s",
            streamdetails.uri,
            queue_item.name,
            queue.display_name,
            (
                next_queue_item.name
                if next_queue_item and queue_item.queue_id in self._crossfade_handover
                else "N/A"
            ),
        )

    async def get_queue_flow_stream(  # noqa: C901, PLR0912
        self,
        queue: PlayerQueue,
        start_queue_item: QueueItem,
        pcm_format: AudioFormat,
        protocol_player: Player | None = None,
        consumer_connected: Callable[[], bool] | None = None,
    ) -> AsyncGenerator[bytes]:
        """
        Get a flow stream of all tracks in the queue as raw PCM audio.

        yields chunks of exactly 1 second of audio in the given pcm_format. Every item
        plays in that format; the stream ends before a radio station or a live source.

        :param protocol_player: The protocol player actually consuming the flow stream.
            Must be the same player that was used to select ``pcm_format`` so
            restart decisions are made against the correct supported sample rates
            and flow mode configuration. Falls back to the queue's player when omitted.
        :param consumer_connected: Reports whether the consumer of this stream is still
            connected; once it reports False, the stream ends before its next item and
            does not report the queue completed.
        """
        # ruff: noqa: PLR0915
        assert pcm_format.content_type.is_pcm()
        queue_track = None
        last_fadeout_part: bytes = b""
        last_streamdetails: StreamDetails | None = None
        last_queue_track: QueueItem | None = None
        last_play_log_entry: PlayLogEntry | None = None
        # Snapshot the queue's current session_id. PlayerQueues rotates this on
        # every new stream session, so if a newer producer takes over the queue
        # (rapid track switch, sync-group reform, dynamic leader handoff) the
        # snapshot will no longer match and we exit cleanly on the next yield or
        # playlog append — preventing two producers from writing to the same
        # pq_data.flow_mode_stream_log.
        pq_data = self.mass.player_queues.queue_data(queue.queue_id)
        flow_session_id = session_id or pq_data.session_id
        if flow_session_id is None or pq_data.session_id != flow_session_id:
            self.logger.debug(
                "Ignoring stale flow stream for queue %s (session %s, active %s)",
                queue.display_name,
                flow_session_id,
                pq_data.session_id,
            )
            return
        queue.flow_mode = True

        def _consumer_left() -> bool:
            """Return True once the consumer of this stream has disconnected."""
            if consumer_connected is None or consumer_connected():
                return False
            self.logger.debug(
                "Flow stream for queue %s lost its consumer - exiting", queue.display_name
            )
            return True

        # without a consumer, leave the session's play log to the producers still playing it
        if _consumer_left():
            return
        # A session can also be handed a second producer, which the session check does not
        # catch: players such as DLNA renderers sometimes open the same flow url twice to
        # probe the audio. Append to the list published here rather than to whatever the
        # queue currently holds, so the entries of a producer that has since been replaced
        # end up in a list nobody reads instead of interleaving with the live one's.
        flow_log = _FlowLog()
        replaced_log = pq_data.flow_mode_stream_log
        pq_data.flow_mode_stream_log = flow_log
        if not start_queue_item:
            # this can happen in some (edge case) race conditions
            return
        pcm_sample_size = pcm_format.pcm_sample_size
        if start_queue_item.media_type != MediaType.TRACK:
            # no crossfade on non-tracks
            crossfade_mode = CrossfadeMode.DISABLED
            standard_crossfade_duration = 0
        else:
            smart_fades_mode = await self.mass.config.get_player_config_value(
                queue.queue_id, CONF_SMART_FADES_MODE, return_type=SmartFadesMode
            )
            standard_crossfade_duration = self.mass.config.get_raw_player_config_value(
                queue.queue_id, CONF_CROSSFADE_DURATION, 10
            )
        # smart crossfade requires a large buffer for beat analysis
        if (
            smart_fades_mode == SmartFadesMode.SMART_CROSSFADE
            and self.mass.config.get_raw_core_config_value(
                "streams", CONF_BUFFER_SIZE, CONF_BUFFER_SIZE_DEFAULT
            )
            == BufferSize.MINIMAL
        ):
            smart_fades_mode = SmartFadesMode.STANDARD_CROSSFADE
        self.logger.info(
            "Start Queue Flow stream for Queue %s - crossfade: %s %s",
            queue.display_name,
            crossfade_mode,
            f"({standard_crossfade_duration}s)"
            if crossfade_mode == CrossfadeMode.STANDARD_CROSSFADE
            else "",
        )
        total_bytes_sent = 0
        total_chunks_received = 0

        def _superseded() -> bool:
            """Return True if a newer stream session has taken over this queue."""
            return pq_data.session_id != flow_session_id

        queue_exhausted = False
        incoming_prefetcher = _IncomingFadePrefetcher(self, pcm_format, flow_session_id)
        # this stream's claim on the track it selected, which no other stream can take away
        flow_claim = _ItemClaim(f"flow stream of {queue.display_name}", flow_session_id)
        try:
            while True:
                # bail out early if a newer producer has taken over this queue,
                # so we don't append another entry to a stream log we no longer own
                if _superseded():
                    self.logger.debug(
                        "Flow stream for queue %s superseded (session %s -> %s) "
                        "- exiting before next track",
                        queue.display_name,
                        flow_session_id,
                        pq_data.session_id,
                    )
                    return
                # a consumer that left is only noticed when audio is written to it, which never
                # happens while items produce no audio: end here, without walking the rest of
                # the queue or reporting it completed
                if _consumer_left():
                    return
                # get (next) queue item to stream
                if queue_track is None:
                    queue_track = start_queue_item
                else:
                    try:
                        queue_track = await self.mass.player_queues.load_next_queue_item(
                            queue.queue_id, queue_track.queue_item_id
                        )
                    except QueueEmpty:
                        queue_exhausted = True
                        break
                    # the consumer may have left while the next item was loading
                    if _consumer_left():
                        return

                if self._flow_stream_needs_restart(queue_track):
                    break

            if queue_track.media_type == MediaType.RADIO:
                # radio streams should not be played in flow mode
                # break out of the flow stream and let the queue controller
                # restart playback using the single item stream
                self.logger.info(
                    "Radio item %s (%s) encountered in flow stream for queue %s "
                    "- breaking out to single item stream",
                    queue_track.queue_item_id,
                    queue_track.name,
                    queue.display_name,
                )
                break

            if queue_track.streamdetails is None:
                self.logger.error(
                    "No StreamDetails for queue item %s (%s) on queue %s - skipping track",
                    queue_track.queue_item_id,
                    queue_track.name,
                    queue.display_name,
                )
                continue
            # a realtime source delivers at playback pace, so it has no audio to spare
            # for an overlap in either direction
            item_crossfade_mode = (
                CrossfadeMode.DISABLED if queue_track.streamdetails.is_realtime else crossfade_mode
            )
            if flow_session_id is not None:
                self.mass.streams.audio_processing.update_item_context(
                    queue_id=queue.queue_id,
                    session_id=flow_session_id,
                    queue_item_id=queue_track.queue_item_id,
                    queue_processing=AudioQueueProcessing(
                        pcm_format=pcm_format,
                        playback_speed=cast(
                            "float",
                            queue_track.extra_attributes.get("playback_speed", 1.0),
                        ),
                        crossfade_mode=item_crossfade_mode,
                        overlay_active=overlay_active(queue),
                    ),
                    alters_audio=queue_track.streamdetails.fade_in,
                )

            self.logger.debug(
                "Start Streaming queue track: %s (%s) for queue %s",
                queue_track.streamdetails.uri,
                queue_track.name,
                queue.display_name,
            )
            # last chance to bail before mutating the stream log: a newer producer
            # may have taken over while we were awaiting load_next_queue_item
            if _superseded():
                self.logger.debug(
                    "Flow stream for queue %s superseded - exiting before playlog append",
                    queue.display_name,
                )
                return
            # append to play log so the queue controller can work out which track is playing
            play_log_entry = PlayLogEntry(queue_track.queue_item_id)
            queue.flow_mode_stream_log.append(play_log_entry)
            # calculate crossfade buffer size
            crossfade_buffer_duration = (
                SMART_CROSSFADE_DURATION
                if item_crossfade_mode == CrossfadeMode.SMART_CROSSFADE
                else standard_crossfade_duration
            )
            crossfade_buffer_duration = min(
                crossfade_buffer_duration,
                int(queue_track.streamdetails.duration / 2)
                if queue_track.streamdetails.duration
                else crossfade_buffer_duration,
            )
            # skip crossfade if buffer would be too small to be meaningful
            if crossfade_buffer_duration < MIN_CROSSFADE_FALLBACK_DURATION:
                crossfade_buffer_duration = 0
            # Ensure crossfade buffer size is aligned to frame boundaries
            # Frame size = bytes_per_sample * channels
            bytes_per_sample = pcm_format.bit_depth // 8
            frame_size = bytes_per_sample * pcm_format.channels
            crossfade_buffer_size = int(pcm_format.pcm_sample_size * crossfade_buffer_duration)
            # Round down to nearest frame boundary
            crossfade_buffer_size = (crossfade_buffer_size // frame_size) * frame_size

            bytes_written = 0
            crossfade_buffer = b""
            warmup_bytes = 0
            first_chunk_received = False
            holdback_armed = False

            async for chunk in self.get_queue_item_stream(
                queue_track,
                pcm_format=pcm_format,
                seek_position=queue_track.streamdetails.seek_position,
                playback_speed=cast(
                    "float", queue_track.extra_attributes.get("playback_speed", 1.0)
                ),
                raise_on_error=False,
                session_id=flow_session_id,
                prepared_buffer=incoming_audio_buffer,
            ):
                # if a newer producer has taken over this queue, stop sending
                # audio and exit cleanly before the outer-loop end-of-track
                # bookkeeping mutates seconds_streamed / duration on the log
                if _superseded():
                    self.logger.debug(
                        "Flow stream for queue %s superseded - exiting before playlog append",
                        queue.display_name,
                    )
                    return
                total_chunks_received += 1
                if not first_chunk_received:
                    first_chunk_received = True
                    # inform the queue that the track is now loaded in the buffer
                    # so the next track can be preloaded
                    self.mass.player_queues.track_loaded_in_buffer(
                        queue.queue_id, queue_track.queue_item_id
                    )

                if item_crossfade_mode == CrossfadeMode.DISABLED:
                    # no cross/smart fade: yield chunks directly without intermediate buffer
                    yield chunk
                    bytes_written += len(chunk)
                    del chunk
                    continue

                # Warmup: yield chunks directly until we have streamed
                # crossfade_buffer_size worth of audio, so playback starts
                # immediately instead of waiting for the full buffer to fill.
                # Skip warmup when crossfade data from the previous track
                # is pending, as we need a full buffer for the mix.
                if warmup_bytes < crossfade_buffer_size and not last_fadeout_part:
                    yield chunk
                    warmup_bytes += len(chunk)
                    bytes_written += len(chunk)
                    del chunk
                    continue

                if not last_fadeout_part and not holdback_armed:
                    holdback_armed = self._crossfade_holdback_allowed(
                        queue_track.streamdetails,
                        crossfade_buffer_duration,
                        track_playback_speed,
                    )
                    if not holdback_armed:
                        # holding audio back now would only shrink the player's lead
                        yield chunk
                        bytes_written += len(chunk)
                        del chunk
                        continue

                # smart fades enabled: accumulate chunks in crossfade buffer
                crossfade_buffer += chunk
                del chunk
                if len(crossfade_buffer) < crossfade_buffer_size:
                    continue
                # handle crossfade of previous track and new track
                if last_fadeout_part and last_streamdetails:
                    fadein_part = crossfade_buffer[:crossfade_buffer_size]
                    remaining_bytes = crossfade_buffer[crossfade_buffer_size:]
                    try:
                        crossfade_part = await self.smart_fades_mixer.mix(
                            fade_in_part=fadein_part,
                            fade_out_part=last_fadeout_part,
                            fade_in_streamdetails=queue_track.streamdetails,
                            fade_out_streamdetails=last_streamdetails,
                            pcm_format=pcm_format,
                            standard_crossfade_duration=standard_crossfade_duration,
                            mode=smart_fades_mode,
                        )
                    except Exception as mix_err:
                        self.logger.warning(
                            "Crossfade mixer failed for %s, falling back to simple concat: %s",
                            queue_track.name,
                            mix_err,
                        )
                        yield last_fadeout_part
                        bytes_written += len(last_fadeout_part)
                        crossfade_part = b""
                        remaining_bytes = crossfade_buffer
                    if crossfade_part:
                        crossfade_part_len = len(crossfade_part)
                        bytes_written += int(crossfade_part_len / 2)
                        if last_play_log_entry:
                            assert last_play_log_entry.seconds_streamed is not None
                            last_play_log_entry.seconds_streamed += (
                                crossfade_part_len / 2 / pcm_sample_size
                            )
                        yield crossfade_part
                        del crossfade_part
                    if remaining_bytes:
                        for pcm_slice in iter_pcm_slices(remaining_bytes, pcm_format, 1000):
                            yield pcm_slice
                            await asyncio.sleep(0)
                        bytes_written += len(remaining_bytes)
                        del remaining_bytes
                    last_fadeout_part = b""
                    last_streamdetails = None
                    crossfade_buffer = b""
                    warmup_bytes = 0

                # yield everything above the crossfade buffer size
                while len(crossfade_buffer) > crossfade_buffer_size:
                    yield crossfade_buffer[:pcm_sample_size]
                    bytes_written += pcm_sample_size
                    crossfade_buffer = crossfade_buffer[pcm_sample_size:]

            # A source error after partial audio must not look like a completed item.
            # Progress reporting skips items with stream_error, so the item is not
            # marked played; move on to the next queue item like the zero-audio path.
            if first_chunk_received and queue_track.streamdetails.stream_error:
                if _superseded():
                    return
                self.logger.warning(
                    "Track %s (%s) on queue %s aborted by a stream error - skipping",
                    queue_track.name,
                    queue_track.streamdetails.uri,
                    queue.display_name,
                )
                # the audio sent so far will still play out; keep the play log entry
                # honest about how much of this item was actually streamed
                play_log_entry.seconds_streamed = bytes_written / pcm_sample_size
                if last_fadeout_part:
                    # crossfade into this item never happened — undo the eager seek_position
                    queue_track.streamdetails.seek_position = raw_seek_position
                continue

            #### HANDLE END OF TRACK
            if not first_chunk_received:
                self.logger.warning(
                    "Track %s (%s) on queue %s produced no audio data - skipping",
                    queue_track.name,
                    queue_track.streamdetails.uri if queue_track.streamdetails else "unknown",
                    queue.display_name,
                )
                queue_track.streamdetails.stream_error = True
                play_log_entry.seconds_streamed = 0
                if last_fadeout_part:
                    queue_track.streamdetails.seek_position = raw_seek_position
                continue
            if last_fadeout_part:
                # edge case: we did not get enough data to make the crossfade
                yield last_fadeout_part
                bytes_written += len(last_fadeout_part)
                last_fadeout_part = b""
            # a fade needs enough of the outgoing track to overlap with; a holdback that
            # armed late (or not at all) leaves less than that
            min_fade_out_size = int(pcm_sample_size * MIN_CROSSFADE_FALLBACK_DURATION)
            if len(crossfade_buffer) >= min_fade_out_size and self.crossfade_allowed(
                queue_track,
                crossfade_mode=item_crossfade_mode,
                player_id=queue.queue_id,
                flow_mode=True,
            ):
                last_fadeout_part = crossfade_buffer[-crossfade_buffer_size:]
                last_streamdetails = queue_track.streamdetails
                last_play_log_entry = play_log_entry
                remaining_bytes = crossfade_buffer[:-crossfade_buffer_size]
                if remaining_bytes:
                    for pcm_slice in iter_pcm_slices(remaining_bytes, pcm_format, 1000):
                        yield pcm_slice
                        await asyncio.sleep(0)
                    bytes_written += len(remaining_bytes)
                del remaining_bytes
            elif item_crossfade_mode != CrossfadeMode.DISABLED and crossfade_buffer:
                bytes_written += len(crossfade_buffer)
                for pcm_slice in iter_pcm_slices(crossfade_buffer, pcm_format, 1000):
                    yield pcm_slice
                    await asyncio.sleep(0)
            crossfade_buffer = b""

            # update duration details based on the actual pcm data we sent
            # this also accounts for crossfade and silence stripping
            seconds_streamed = bytes_written / pcm_sample_size
            queue_track.streamdetails.seconds_streamed = seconds_streamed
            queue_track.streamdetails.duration = int(
                queue_track.streamdetails.seek_position + seconds_streamed
            )
            # propagate accurate duration to queue_item so UI displays it
            queue_track.duration = queue_track.streamdetails.duration
            play_log_entry.seconds_streamed = seconds_streamed
            # an externally aborted source ends in a clean EOF mid-track, so the
            # streamed length must not be written back as the item's duration
            source_buffer = queue_track.streamdetails.buffer
            source_aborted = source_buffer is not None and source_buffer.cancelled
            if not source_aborted:
                # the held-back crossfade tail still counts as this track's media-time
                tail_seconds = len(last_fadeout_part) / pcm_sample_size
                # streamdetails.duration is in media-time; seconds_streamed is stream-time
                # (post-atempo), so we scale by the track's playback_speed to recover media-time.
                queue_track.streamdetails.duration = int(
                    queue_track.streamdetails.seek_position
                    + (seconds_streamed + tail_seconds) * track_playback_speed
                )
                # propagate accurate duration to queue_item so UI displays it
                queue_track.duration = queue_track.streamdetails.duration
                play_log_entry.duration = queue_track.streamdetails.duration
            if last_play_log_entry is play_log_entry and last_fadeout_part:
                # Pre-count the full crossfade tail so the queue index calculation
                # doesn't undercount while waiting for the next track's crossfade mix.
                # This will be corrected to crossfade_total/2 once the mix completes.
                assert play_log_entry.seconds_streamed is not None
                play_log_entry.seconds_streamed += len(last_fadeout_part) / pcm_sample_size
            total_bytes_sent += bytes_written
            self.logger.debug(
                "Finished Streaming queue track: %s (%s) on queue %s",
                queue_track.streamdetails.uri,
                queue_track.name,
                queue.display_name,
            )
        #### HANDLE END OF QUEUE FLOW STREAM
        # skip end-of-queue bookkeeping if a newer producer has superseded us;
        # the new producer owns queue_buffer_completed and the play log now
        if _superseded():
            self.logger.debug(
                "Flow stream for queue %s superseded - skipping end-of-queue handling",
                queue.display_name,
            )
            return
        # the queue did not play out on a consumer that left, so it is not reported completed
        if _consumer_left():
            return
        # end of queue flow: make sure we yield the last_fadeout_part
        if last_fadeout_part:
            for pcm_slice in iter_pcm_slices(last_fadeout_part, pcm_format, 1000):
                yield pcm_slice
                await asyncio.sleep(0)
            # correct seconds streamed - the duration already includes the tail
            last_part_seconds = len(last_fadeout_part) / pcm_sample_size
            streamdetails = last_streamdetails
            assert streamdetails is not None
            streamdetails.seconds_streamed = (
                streamdetails.seconds_streamed or 0
            ) + last_part_seconds
            streamdetails.duration = int((streamdetails.duration or 0) + last_part_seconds)
            last_fadeout_part = b""
        total_bytes_sent += bytes_written
        self.logger.info("Finished Queue Flow stream for Queue %s", queue.display_name)
        # only signal completion if we are still the active producer — a later
        # producer would (incorrectly) see this as its own completion otherwise
        if not _superseded():
            # inform the queue controller that all audio data has been generated
            # so it can handle the case where new items were added after the flow stream ended
            self.mass.player_queues.queue_buffer_completed(queue.queue_id, queue_exhausted)

    async def get_overlay_mixed_stream(
        self,
        queue: PlayerQueue,
        audio_input: AsyncGenerator[bytes],
        pcm_format: AudioFormat,
    ) -> AsyncGenerator[bytes]:
        """
        Mix the queue's audio overlay (looping sound effect) into the given PCM stream.

        The mixed output has the exact same PCM format, duration and chunking as the
        input stream. If the overlay source can not be resolved, the original stream
        is passed through unchanged so playback is never interrupted.

        :param queue: The PlayerQueue holding the overlay source and volume.
        :param audio_input: The audio stream (raw PCM in ``pcm_format``) to mix into.
        :param pcm_format: PCM format of both the input and the mixed output.
        """
        overlay = await self._resolve_overlay_input(queue)
        if overlay is None:
            # overlay source unavailable: degrade gracefully to music-only
            async for chunk in audio_input:
                yield chunk
            return
        overlay_input, pass_fds, verify_ssl = overlay
        try:
            async for chunk in get_ffmpeg_overlay_stream(
                audio_input=audio_input,
                overlay_input=overlay_input,
                pcm_format=pcm_format,
                overlay_volume=queue.overlay_volume,
                chunk_size=pcm_format.pcm_sample_size,
                pass_fds=pass_fds,
                verify_ssl=verify_ssl,
            ):
                yield chunk
        finally:
            for fd in pass_fds:
                os.close(fd)

    def crossfade_allowed(
        self,
        queue_item: QueueItem,
        crossfade_mode: CrossfadeMode,
        protocol_id: str | None = None,
        flow_mode: bool = False,
        next_queue_item: QueueItem | None = None,
        sample_rate: int | None = None,
        next_sample_rate: int | None = None,
    ) -> bool:
        """
        Return whether a queue item may be mixed into the item after it.

        :param queue_item: The queue item that ends.
        :param crossfade_mode: The crossfade mode of the queue.
        :param protocol_id: The protocol that plays the item streams; not needed for a flow
            stream.
        :param flow_mode: Whether the items play on one flow stream.
        :param next_queue_item: The item that follows, when it is loaded already.
        :param sample_rate: PCM sample rate of the outgoing item, when known.
        :param next_sample_rate: PCM sample rate of the incoming item, when known.
        """
        if queue_item.streamdetails and (tail_overlap := queue_item.streamdetails.tail_overlap):
            # a declared overlap plays only into the track it was planned against
            next_item = next_queue_item or self.mass.player_queues.get_next_item(
                queue_item.queue_id, queue_item.queue_item_id
            )
            if (
                next_item is None
                or next_item.queue_item_id != tail_overlap.next_queue_item_id
                or next_item.media_type != MediaType.TRACK
            ):
                self.logger.debug(
                    "Skipping the tail overlap of %s: the next item is not the track it was "
                    "planned against",
                    queue_item.name,
                )
                return False
            if not self._may_mix_across_sample_rates(
                protocol_id, flow_mode, sample_rate, next_sample_rate
            ):
                self.logger.info(
                    "Skipping the tail overlap of %s: the player does not play gapless across "
                    "different sample rates (%s vs %s)",
                    queue_item.name,
                    sample_rate,
                    next_sample_rate,
                )
                return False
            if not self._player_has_next_item(protocol_id, flow_mode, next_item):
                self.logger.debug(
                    "Skipping the tail overlap of %s: the player has not received %s yet",
                    queue_item.name,
                    next_item.name,
                )
                return False
            return True
        if crossfade_mode == CrossfadeMode.DISABLED:
            return False
        if not (self.mass.player_queues.get(queue_item.queue_id)):
            return False  # just a guard
        if queue_item.media_type != MediaType.TRACK:
            self.logger.debug("Skipping crossfade: current item is not a track")
            return False
        # check if the next item is part of the same album
        next_item = next_queue_item or self.mass.player_queues.get_next_item(
            queue_item.queue_id, queue_item.queue_item_id
        )
        if not next_item:
            # there is no next item!
            return False
        # check if next item is a track
        if next_item.media_type != MediaType.TRACK:
            self.logger.debug("Skipping crossfade: next item is not a track")
            return False
        allow_same_album = self.mass.config.get_raw_core_config_value(
            "streams", CONF_ALLOW_CROSSFADE_SAME_ALBUM, False
        )
        if not allow_same_album and self._same_album(queue_item, next_item):
            # in general, crossfade is not desired for tracks of the same (gapless) album
            # because we have no accurate way to determine if the album is gapless or not,
            # for now we just never crossfade between tracks of the same album
            self.logger.debug("Skipping crossfade: next item is part of the same album")
            return False

        # check if we're allowed to crossfade on different sample rates
        if not self._may_mix_across_sample_rates(
            protocol_id, flow_mode, sample_rate, next_sample_rate
        ):
            self.logger.debug(
                "Skipping crossfade: player(protocol) does not support gapless playback "
                "with different sample rates (%s vs %s)",
                sample_rate,
                next_sample_rate,
            )
            return False

        if not self._player_has_next_item(protocol_id, flow_mode, next_item):
            self.logger.debug(
                "Skipping crossfade: the player has not received %s as its next item yet",
                next_item.name,
            )
            return False

        return True

    def clear_crossfade_handover(self, queue_id: str) -> None:
        """
        Clear any pending crossfade data for a queue.

        :param queue_id: The queue ID to clear crossfade data for.
        """
        if (stale := self._crossfade_handover.pop(queue_id, None)) is not None:
            self.logger.debug("Clearing crossfade data for queue %s", queue_id)
            if stale.stream is not None:
                self.mass.create_task(stale.close())
        # and release anything waiting on a fade this queue will never finish mixing
        if pending := self._crossfade_pending.pop(queue_id, None):
            pending[1].set()

    # --- Private methods ---

    @asynccontextmanager
    async def _connect_radio_stream(self, url: str, **kwargs: Any) -> AsyncGenerator[Any]:
        """
        Connect to a radio stream URL with fallback for legacy SSL/TLS configurations.

        Some radio servers use outdated TLS configurations that reject modern
        cipher suites. Since radio streams are public broadcast content,
        relaxing cipher requirements is acceptable.

        :param url: The radio stream URL to connect to.
        :param kwargs: Additional keyword arguments passed to aiohttp get().
        """
        request_url = encoded_request_url(url)
        try:
            async with self.mass.http_session_no_ssl.get(request_url, **kwargs) as resp:
                yield resp
        except ClientConnectorSSLError:
            self.logger.info(
                "SSL handshake failed for %s, retrying with permissive cipher configuration", url
            )
            insecure_ssl_context = ssl_util.client_context_no_verify(
                ssl_util.SSLCipherList.INSECURE
            )
            async with self.mass.http_session_no_ssl.get(
                request_url, ssl=insecure_ssl_context, **kwargs
            ) as resp:
                yield resp

    async def _get_hls_radio_start(self, media_playlist_url: str) -> tuple[int, float | None]:
        """
        Return the segments behind the live edge an HLS radio stream starts and their seconds.

        The seconds are None when the playlist gave no usable segment durations.

        :param media_playlist_url: The url of the media playlist of the stream.
        """
        try:
            async with self.mass.http_session_no_ssl.get(
                encoded_request_url(media_playlist_url),
                headers=HTTP_HEADERS,
                timeout=ClientTimeout(total=HLS_RADIO_PLAYLIST_TIMEOUT),
            ) as resp:
                resp.raise_for_status()
                playlist = (await resp.read()).decode("utf-8", errors="replace")
        except (aiohttp.ClientError, TimeoutError) as err:
            self.logger.debug("Could not read the HLS radio playlist: %s", err)
            return HLS_RADIO_MIN_START_SEGMENTS, None
        durations = [float(value) for value in _EXTINF_DURATION.findall(playlist)]
        if not any(durations):
            return HLS_RADIO_MIN_START_SEGMENTS, None
        needed = _segments_for_seconds(durations, HLS_RADIO_LIVE_START_SECONDS)
        # ffmpeg starts at the first segment of a playlist that is shorter than this
        segments = min(max(needed, HLS_RADIO_MIN_START_SEGMENTS), len(durations))
        return segments, sum(durations[-segments:])

    async def _update_hls_radio_metadata(
        self,
        streamdetails: StreamDetails,
        elapsed_time: int,
    ) -> None:
        """
        Update HLS radio stream metadata by fetching the playlist.

        Fetches the HLS playlist and extracts metadata from EXTINF lines.

        :param streamdetails: StreamDetails object to update with metadata
        :param elapsed_time: Current playback position in seconds (unused for live radio)
        """
        mass = self.mass
        try:
            # Get the actual media playlist URL from cache or resolve it
            # We cache the media_playlist_url in streamdetails.data to avoid re-resolving
            if streamdetails.data is None:
                streamdetails.data = {}
            media_playlist_url = streamdetails.data.get("hls_media_playlist_url")
            if not media_playlist_url:
                try:
                    assert isinstance(streamdetails.path, str)  # for type checking
                    substream = await self.get_hls_substream(streamdetails.path)
                    media_playlist_url = substream.path
                    streamdetails.data["hls_media_playlist_url"] = media_playlist_url
                except Exception as err:  # noqa: BLE001 - metadata polling must never break playback
                    self.logger.warning(
                        "Failed to resolve HLS substream for metadata monitoring: %s", err
                    )
                    return

            # Fetch the media playlist
            timeout = ClientTimeout(total=0, connect=10, sock_read=30)
            async with mass.http_session_no_ssl.get(media_playlist_url, timeout=timeout) as resp:
                resp.raise_for_status()
                playlist_content = await resp.text()

            # The audio stays as far behind the live edge as the stream started, so the
            # metadata of what plays now is that far back in the playlist
            lines = playlist_content.strip().split("\n")
            entries = [line for line in lines if line.startswith("#EXTINF:")]
            if not entries:
                return
            line = entries[-1]
            start_seconds = streamdetails.data.get(STREAMDETAILS_HLS_START_SECONDS_KEY)
            if start_seconds:
                durations = [float(value) for value in _EXTINF_DURATION.findall("\n".join(entries))]
                if len(durations) == len(entries):
                    line = entries[-_segments_for_seconds(durations, start_seconds)]

                    # Build stream title from title and artist
                    title = metadata.get("title", "")
                    artist = metadata.get("artist", "")

                    if title or artist:
                        # Format as "Artist - Title"
                        if artist and title:
                            stream_title = f"{artist} - {title}"
                        elif title:
                            stream_title = title
                        else:
                            stream_title = artist

                        # Clean the stream title
                        cleaned_title = clean_stream_title(stream_title)

                        # Only update if changed
                        if cleaned_title != streamdetails.stream_title and cleaned_title:
                            self.logger.log(
                                VERBOSE_LOG_LEVEL, "HLS Radio metadata updated: %s", cleaned_title
                            )
                            streamdetails.stream_title = cleaned_title

                    # Only check the most recent EXTINF
                    break

        except Exception as err:
            self.logger.debug("Error fetching HLS metadata: %s", err)

    @staticmethod
    def _normalize_reconnecting_urls(url: str | list[MultiPartPath]) -> list[str]:
        """Normalize a single URL or a sequence into a non-empty list."""
        if isinstance(url, str):
            return [url]
        if not url:
            msg = "Radio stream requires at least one URL"
            raise InvalidDataError(msg)
        return [part.path for part in url]

    async def _resolve_overlay_input(
        self, queue: PlayerQueue
    ) -> tuple[str, tuple[int, ...], bool] | None:
        """
        Resolve the queue's overlay source to the input for ffmpeg.

        Returns the input, the descriptors it needs and whether its certificate must be verified.

        Returns None (with a warning logged) when the source can not be resolved,
        so the caller can degrade to music-only playback. The caller closes the descriptors.
        """
        if not (mapping := queue.overlay_source):
            return None
        try:
            provider = self.mass.get_provider(mapping.provider)
            if provider is None:
                raise MediaNotFoundError(f"Provider {mapping.provider} is not available")  # noqa: TRY301 - handled by except below
            stream_prov = cast("AudioStreamMixin", provider)
            with request_priority(RequestPriority.HIGH):
                streamdetails = await stream_prov.get_stream_details(
                    mapping.item_id, MediaType.SOUND_EFFECT
                )
        except Exception as err:  # noqa: BLE001 - provider code, playback goes on without the overlay
            self.logger.warning(
                "Audio overlay source %s is unavailable (%s) - continuing without overlay",
                mapping.uri,
                str(err) or err.__class__.__name__,
            )
            return None
        if streamdetails.stream_type not in (StreamType.LOCAL_FILE, StreamType.HTTP) or not (
            isinstance(streamdetails.path, str)
        ):
            self.logger.warning(
                "Audio overlay source %s uses unsupported stream type %s "
                "- continuing without overlay",
                mapping.uri,
                streamdetails.stream_type,
            )
            return None
        if streamdetails.stream_type == StreamType.LOCAL_FILE and not await aiofiles.os.path.isfile(
            streamdetails.path
        ):
            # guard against stale sources: feeding a missing file to the mixer would
            # kill the whole (music) stream instead of just the overlay
            self.logger.warning(
                "Audio overlay source %s does not exist - continuing without overlay",
                streamdetails.path,
            )
            return None
        try:
            inputs, pass_fds = await self.open_local_files(streamdetails, [streamdetails.path])
        except AudioError as err:
            self.logger.warning(
                "Audio overlay source %s can not be read (%s) - continuing without overlay",
                mapping.uri,
                err,
            )
            return None
        return inputs[0], pass_fds, streamdetails.verify_ssl

    async def _add_remote_mp3_input_args(
        self,
        streamdetails: StreamDetails,
        audio_source: str | AsyncGenerator[bytes],
        extra_input_args: list[str],
        *,
        seeking: bool,
    ) -> None:
        """
        Add the ffmpeg input args that speed up starting or seeking a remote MP3.

        Skips a leading ID3 tag and, on a seek, lets ffmpeg jump by byte offset.
        Leaves the args alone for anything that is not a plain remote MP3.

        :param streamdetails: Details of the stream being launched.
        :param audio_source: The resolved ffmpeg input.
        :param extra_input_args: The ffmpeg input args collected so far, extended in place.
        :param seeking: Whether this launch seeks into the stream.
        """
        if (
            streamdetails.stream_type != StreamType.HTTP
            or not isinstance(audio_source, str)
            or not audio_source.startswith("http")
            # a provider-set input format brings its own -i, or the input is fetched by POST
            or "-f" in extra_input_args
            or "-post_data" in extra_input_args
        ):
            return
        audio_format = arriving_audio_format(streamdetails)
        mp3_types = (ContentType.MP3, ContentType.MPEG)
        is_mp3 = audio_format.content_type in mp3_types or (
            # the probe itself rejects an unknown format that turns out not to be MPEG audio
            audio_format.content_type == ContentType.UNKNOWN
            and audio_format.codec_type in (*mp3_types, ContentType.UNKNOWN)
        )
        if not is_mp3:
            return
        headers = ffmpeg_http_headers(extra_input_args)
        cache_key = (audio_source, frozenset(headers.items()))
        cached = self._mp3_seek_hints.get(cache_key)
        if cached is not None and (cached[1] is None or cached[1] > time.monotonic()):
            hints = cached[0]
            self._mp3_seek_hints.move_to_end(cache_key)
        else:
            probed = await probe_mp3_seek_hints(self.mass.http_session, audio_source, headers)
            retry_at: float | None = None
            if probed is None:
                self.logger.debug("Could not probe %s for seek hints", streamdetails.uri)
                retry_at = time.monotonic() + MP3_SEEK_PROBE_RETRY_SECONDS
            hints = probed or NO_SEEK_HINTS
            self._mp3_seek_hints[cache_key] = (hints, retry_at)
            self._mp3_seek_hints.move_to_end(cache_key)
            while len(self._mp3_seek_hints) > MP3_SEEK_HINTS_CACHE_SIZE:
                self._mp3_seek_hints.popitem(last=False)
        if hints.skip_bytes:
            self.logger.debug(
                "Skipping %s bytes of ID3 tag in %s", hints.skip_bytes, streamdetails.uri
            )
            extra_input_args += ["-skip_initial_bytes", str(hints.skip_bytes)]
        if seeking and hints.fastseek:
            # seeks by bitrate or the Xing TOC instead of decoding up to the position: exact for
            # CBR, while VBR lands seconds off with a TOC and can be minutes off without one
            add_input_fflag(extra_input_args, "+fastseek")
