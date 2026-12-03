"""Various helpers for audio streaming and manipulation."""

from __future__ import annotations

import logging
import re
import struct
import urllib.parse
from collections.abc import AsyncGenerator, Iterator
from io import BytesIO
from math import isfinite
from typing import TYPE_CHECKING, Final

from music_assistant_models.enums import (
    ContentType,
    MediaType,
    PlayerFeature,
    PlayerType,
    VolumeNormalizationMode,
)
from music_assistant_models.errors import InvalidDataError
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.streamdetails import MultiPartPath

from music_assistant.constants import (
    MASS_LOGGER_NAME,
    MASS_USER_AGENT,
    VERBOSE_LOG_LEVEL,
)
from music_assistant.helpers.json import JSON_DECODE_EXCEPTIONS, json_loads

from .ffmpeg import DEFAULT_MP3_BIT_RATE, get_ffmpeg_stream
from .process import AsyncProcess, communicate

if TYPE_CHECKING:
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.mass import MusicAssistant
    from music_assistant.models.player_protocol import PlayerProtocol

LOGGER = logging.getLogger(f"{MASS_LOGGER_NAME}.helpers.audio")

HTTP_HEADERS = {"User-Agent": MASS_USER_AGENT}
HTTP_HEADERS_ICY = {**HTTP_HEADERS, "Icy-MetaData": "1"}

SLOW_PROVIDERS = ("tidal", "ytmusic", "apple_music")

_CONTROL_CHARS_RE: Final = re.compile(r"[\x00-\x1f\x7f]")

# Mapping of audio format identifiers to their correct IANA MIME types
# where the format name differs from the MIME subtype.
# Strict DLNA/UPnP devices reject non-standard MIME types (e.g. audio/mp3).
_MIME_TYPE_OVERRIDES: Final[dict[str, str]] = {
    "mp3": "audio/mpeg",
}

DSD_CONTENT_TYPES: Final[frozenset[ContentType]] = frozenset(
    {
        ContentType.DSF,
        ContentType.DSD_LSBF,
        ContentType.DSD_MSBF,
        ContentType.DSD_LSBF_PLANAR,
        ContentType.DSD_MSBF_PLANAR,
    }
)


def get_mime_type(format_str: str) -> str:
    """
    Get the proper IANA MIME type for a given audio format string.

    :param format_str: The audio format string (e.g. "mp3", "flac",
        "pcm;codec=pcm;rate=44100;bitrate=16;channels=2").
    """
    base_format = format_str.split(";")[0]
    if override := _MIME_TYPE_OVERRIDES.get(base_format):
        return override
    return f"audio/{format_str}"


def parse_pcm_info(content_type: str) -> tuple[int, int, int]:
    """
    Parse PCM info from a codec/content_type string.

    :param content_type: Content type string like "pcm;codec=pcm;rate=44100;bitrate=16;channels=2".
    """
    params = (
        dict(urllib.parse.parse_qsl(content_type.replace(";", "&"))) if ";" in content_type else {}
    )
    sample_rate = int(params.get("rate", 44100))
    sample_size = int(params.get("bitrate", 16))
    channels = int(params.get("channels", 2))
    return (sample_rate, sample_size, channels)


CACHE_CATEGORY_RESOLVED_RADIO_URL: Final[int] = 100
CACHE_PROVIDER: Final[str] = "audio"


def iter_pcm_slices(
    audio: bytes,
    pcm_format: AudioFormat,
    target_duration_ms: int = 100,
) -> Iterator[bytes]:
    """
    Yield frame-aligned PCM slices of approximately ``target_duration_ms``.

    Large PCM buffers (e.g. crossfade segments or full-track reads) are split
    into fixed-size sub-chunks so that downstream consumers get predictable
    chunk sizes for buffering, write-timeout management, and ring-buffer
    bookkeeping.

    :param audio: Raw PCM bytes to slice.
    :param pcm_format: Format description (sample rate, bit depth, channels).
    :param target_duration_ms: Desired slice length in milliseconds (default 100).
    """
    if not audio:
        return
    bytes_per_sample = max(1, pcm_format.bit_depth // 8)
    frame_size = bytes_per_sample * pcm_format.channels
    if frame_size <= 0:
        yield audio
        return
    samples_per_slice = max(1, round((target_duration_ms / 1000) * pcm_format.sample_rate))
    slice_size = max(frame_size, samples_per_slice * frame_size)
    offset = 0
    audio_len = len(audio)
    while offset < audio_len:
        end = min(audio_len, offset + slice_size)
        # Align to frame boundary unless this is the tail of the buffer.
        if end < audio_len:
            aligned_end = end - (end % frame_size)
            if aligned_end <= offset:
                aligned_end = min(audio_len, offset + frame_size)
            end = aligned_end
        yield audio[offset:end]
        offset = end


def align_audio_to_frame_boundary(audio_data: bytes, pcm_format: AudioFormat) -> bytes:
    """
    Align audio data to frame boundaries by truncating incomplete frames.

    :param audio_data: Raw PCM audio data to align.
    :param pcm_format: AudioFormat of the audio data.
    """
    bytes_per_sample = pcm_format.bit_depth // 8
    frame_size = bytes_per_sample * pcm_format.channels
    valid_bytes = (len(audio_data) // frame_size) * frame_size
    if valid_bytes != len(audio_data):
        LOGGER.debug(
            "Truncating %d bytes from audio buffer to align to frame boundary",
            len(audio_data) - valid_bytes,
        )
        return audio_data[:valid_bytes]
    return audio_data


async def strip_silence(
    audio_data: bytes,
    pcm_format: AudioFormat,
    reverse: bool = False,
) -> bytes:
    """
    Strip silence from begin or end of pcm audio using ffmpeg.

    :param audio_data: Raw PCM audio data.
    :param pcm_format: AudioFormat of the audio data.
    :param reverse: If True, strip from end instead of beginning.
    """
    args = ["ffmpeg", "-hide_banner", "-loglevel", "quiet"]
    args += [
        "-acodec",
        pcm_format.content_type.name.lower(),
        "-f",
        pcm_format.content_type.value,
        "-ac",
        str(pcm_format.channels),
        "-ar",
        str(pcm_format.sample_rate),
        "-i",
        "-",
    ]
    if reverse:
        args += [
            "-af",
            "areverse,atrim=start=0.2,silenceremove=start_periods=1"
            ":start_silence=0.1:start_threshold=0.02,areverse",
        ]
    else:
        args += [
            "-af",
            "atrim=start=0.2,silenceremove=start_periods=1:start_silence=0.1:start_threshold=0.02",
        ]
    args += ["-f", pcm_format.content_type.value, "-"]
    _returncode, stripped_data, _stderr = await communicate(args, audio_data)

    bytes_stripped = len(audio_data) - len(stripped_data)
    if LOGGER.isEnabledFor(VERBOSE_LOG_LEVEL):
        seconds_stripped = round(bytes_stripped / pcm_format.pcm_sample_size, 2)
        location = "end" if reverse else "begin"
        LOGGER.log(
            VERBOSE_LOG_LEVEL,
            "stripped %s seconds of silence from %s of pcm audio. bytes stripped: %s",
            seconds_stripped,
            location,
            bytes_stripped,
        )
    return stripped_data


def get_player_dsp_details(
    mass: MusicAssistant, player: Player, group_preventing_dsp: bool = False
) -> DSPDetails:
    """Return DSP details of single a player.

    This will however not check if the queried player is part of a group.
    The caller is responsible for passing the result of is_grouping_preventing_dsp of
    the leader/PlayerGroup as the group_preventing_dsp argument in such cases.
    """
    dsp_config = mass.config.get_player_dsp_config(player.player_id)
    dsp_state = DSPState.ENABLED if dsp_config.enabled else DSPState.DISABLED
    if dsp_state == DSPState.ENABLED and (
        group_preventing_dsp or is_grouping_preventing_dsp(player)
    ):
        dsp_state = DSPState.DISABLED_BY_UNSUPPORTED_GROUP
        dsp_config = DSPConfig(enabled=False)
    elif dsp_state == DSPState.DISABLED:
        # DSP is disabled by the user, remove all filters
        dsp_config = DSPConfig(enabled=False)

    # remove disabled filters
    dsp_config.filters = [x for x in dsp_config.filters if x.enabled]

    output_limiter = is_output_limiter_enabled(mass, player)
    return DSPDetails(
        state=dsp_state,
        input_gain=dsp_config.input_gain,
        filters=dsp_config.filters,
        output_gain=dsp_config.output_gain,
        output_limiter=output_limiter,
        output_format=player.extra_data.get("output_format", None),
    )


def get_stream_dsp_details(
    mass: MusicAssistant,
    queue_id: str,
) -> dict[str, DSPDetails]:
    """Return DSP details of all players playing this queue, keyed by player_id."""
    player = mass.players.get(queue_id)
    dsp: dict[str, DSPDetails] = {}
    assert player is not None  # for type checking
    group_preventing_dsp = is_grouping_preventing_dsp(player)
    output_format = None
    is_external_group = False

    if player.type == PlayerType.GROUP and isinstance(player, SyncGroupPlayer):
        if group_preventing_dsp:
            if sync_leader := player.sync_leader:
                output_format = sync_leader.extra_data.get("output_format", None)
    else:
        # We only add real players (so skip the PlayerGroups as they only sync containing players)
        details = get_player_dsp_details(mass, player)
        dsp[player.player_id] = details
        if group_preventing_dsp:
            # The leader is responsible for sending the (combined) audio stream, so get
            # the output format from the leader.
            output_format = player.extra_data.get("output_format", None)
        is_external_group = player.type in (PlayerType.GROUP, PlayerType.STEREO_PAIR)

    # We don't enumerate all group members in case this group is externally created
    # (e.g. a Chromecast group from the Google Home app)
    if player and player.group_members and not is_external_group:
        # grouped playback, get DSP details for each player in the group
        for child_id in player.group_members:
            # skip if we already have the details (so if it's the group leader)
            if child_id in dsp:
                continue
            if child_player := mass.players.get(child_id):
                dsp[child_id] = get_player_dsp_details(
                    mass, child_player, group_preventing_dsp=group_preventing_dsp
                )
                if group_preventing_dsp:
                    # Use the correct format from the group leader, since
                    # this player is part of a group that does not support
                    # multi device DSP processing.
                    dsp[child_id].output_format = output_format
    return dsp


async def get_stream_details(
    mass: MusicAssistant,
    queue_item: QueueItem,
    seek_position: int = 0,
    fade_in: bool = False,
    prefer_album_loudness: bool = False,
) -> StreamDetails:
    """
    Get streamdetails for the given QueueItem.

    This is called just-in-time when a PlayerQueue wants a MediaItem to be played.
    Do not try to request streamdetails too much in advance as this is expiring data.
    """
    streamdetails: StreamDetails | None = None
    time_start = time.time()
    LOGGER.debug("Getting streamdetails for %s", queue_item.uri)
    if seek_position and (queue_item.media_type == MediaType.RADIO or not queue_item.duration):
        LOGGER.warning("seeking is not possible on duration-less streams!")
        seek_position = 0

    if not queue_item.media_item and not queue_item.streamdetails:
        # in case of a non-media item queue item, the streamdetails should already be provided
        # this should not happen, but guard it just in case
        raise MediaNotFoundError(
            f"Unable to retrieve streamdetails for {queue_item.name} ({queue_item.uri})"
        )
    buffer: AudioBuffer | None = None
    if queue_item.streamdetails and (
        (queue_item.streamdetails.created_at + queue_item.streamdetails.expiration) > time.time()
        or ((buffer := queue_item.streamdetails.buffer) and buffer.is_valid(seek_position))
    ):
        # already got a fresh/unused (or unexpired) streamdetails
        streamdetails = queue_item.streamdetails
    else:
        # need to (re)create streamdetails
        # retrieve streamdetails from provider

        media_item = queue_item.media_item
        assert media_item is not None  # for type checking
        preferred_providers: list[str] = []
        if (
            (queue := mass.player_queues.get(queue_item.queue_id))
            and queue.userid
            and (playback_user := await mass.webserver.auth.get_user(queue.userid))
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
                    LOGGER.debug(f"Skipping unavailable {prov_media}")
                    continue
                if (
                    not allow_other_provider
                    and prov_media.provider_instance not in preferred_providers
                ):
                    continue
                # guard that provider is available
                music_prov = mass.get_provider(prov_media.provider_instance)
                if TYPE_CHECKING:  # avoid circular import
                    assert isinstance(music_prov, MusicProvider)
                if not music_prov:
                    LOGGER.debug(f"Skipping {prov_media} - provider not available")
                    continue  # provider not available ?
                # get streamdetails from provider
                try:
                    BYPASS_THROTTLER.set(True)
                    streamdetails = await music_prov.get_stream_details(
                        prov_media.item_id, media_item.media_type
                    )
                except MusicAssistantError as err:
                    LOGGER.warning(str(err))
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
        ):
            assert isinstance(streamdetails.path, str)  # for type checking
            resolved_url, stream_type = await resolve_radio_stream(mass, streamdetails.path)
            streamdetails.path = resolved_url
            streamdetails.stream_type = stream_type
        # handle volume normalization details
        if result := await mass.music.get_loudness(
            streamdetails.item_id,
            streamdetails.provider,
            media_type=queue_item.media_type,
        ):
            streamdetails.loudness = result[0]
            streamdetails.loudness_album = result[1]

    # set queue_id on the streamdetails so we know what is being streamed
    streamdetails.queue_id = queue_item.queue_id
    # handle skip/fade_in details
    streamdetails.seek_position = seek_position
    streamdetails.fade_in = fade_in
    if not streamdetails.duration:
        streamdetails.duration = queue_item.duration
    streamdetails.prefer_album_loudness = prefer_album_loudness
    player_settings = await mass.config.get_player_config(streamdetails.queue_id)
    core_config = await mass.config.get_core_config("streams")
    conf_volume_normalization_target = float(
        str(player_settings.get_value(CONF_VOLUME_NORMALIZATION_TARGET, -17))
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
        LOGGER.warning(
            "Invalid volume normalization target configured for player %s, "
            "resetting to default of %s dB",
            streamdetails.queue_id,
            CONF_ENTRY_VOLUME_NORMALIZATION_TARGET.default_value,
        )
    streamdetails.target_loudness = conf_volume_normalization_target
    streamdetails.volume_normalization_mode = _get_normalization_mode(
        core_config, player_settings, streamdetails
    )

    # attach the DSP details of all group members
    streamdetails.dsp = get_stream_dsp_details(mass, streamdetails.queue_id)

    LOGGER.debug(
        "retrieved streamdetails for %s in %s milliseconds",
        queue_item.uri,
        int((time.time() - time_start) * 1000),
    )
    return streamdetails


async def get_buffered_media_stream(
    mass: MusicAssistant,
    streamdetails: StreamDetails,
    pcm_format: AudioFormat,
    seek_position: int = 0,
    filter_params: list[str] | None = None,
) -> AsyncGenerator[bytes, None]:
    """Get audio stream for given media details as raw PCM with buffering."""
    LOGGER.log(
        VERBOSE_LOG_LEVEL,
        "buffered_media_stream: Starting for %s (seek: %s)",
        streamdetails.uri,
        seek_position,
    )

    # checksum based on filter_params
    checksum = f"{filter_params}"

    async def fill_buffer_task() -> None:
        """Background task to fill the audio buffer."""
        chunk_count = 0
        status = "running"
        try:
            async for chunk in get_media_stream(
                mass, streamdetails, pcm_format, seek_position=0, filter_params=filter_params
            ):
                chunk_count += 1
                await audio_buffer.put(chunk)
                # Yield to event loop to prevent blocking warnings
                await asyncio.sleep(0)
            # Only set EOF if we completed successfully
            await audio_buffer.set_eof()
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception:
            status = "aborted with error"
            raise
        finally:
            LOGGER.log(
                VERBOSE_LOG_LEVEL,
                "fill_buffer_task: %s (%s chunks) for %s",
                status,
                chunk_count,
                streamdetails.uri,
            )

    # check for existing buffer and reuse if possible
    existing_buffer: AudioBuffer | None = streamdetails.buffer
    if existing_buffer is not None:
        if not existing_buffer.is_valid(checksum, seek_position):
            LOGGER.log(
                VERBOSE_LOG_LEVEL,
                "buffered_media_stream: Existing buffer invalid for %s (seek: %s, discarded: %s)",
                streamdetails.uri,
                seek_position,
                existing_buffer._discarded_chunks,
            )
            await existing_buffer.clear()
            streamdetails.buffer = None
            existing_buffer = None
        else:
            LOGGER.debug(
                "buffered_media_stream: Reusing existing buffer for %s - "
                "available: %ss, seek: %s, discarded: %s",
                streamdetails.uri,
                existing_buffer.seconds_available,
                seek_position,
                existing_buffer._discarded_chunks,
            )
            audio_buffer = existing_buffer

    if not existing_buffer and seek_position > 60:
        # If seeking into the track and no valid buffer exists,
        # just start a normal stream without buffering,
        # otherwise we would need to fill the buffer up to the seek position first
        # which is not efficient.
        LOGGER.debug(
            "buffered_media_stream: No existing buffer and seek >60s for %s, "
            "starting normal (unbuffered) stream",
            streamdetails.uri,
        )
        async for chunk in get_media_stream(
            mass,
            streamdetails,
            pcm_format,
            seek_position=seek_position,
            filter_params=filter_params,
        ):
            yield chunk
        return

    if not existing_buffer:
        # create new audio buffer and start fill task
        LOGGER.debug(
            "buffered_media_stream: Creating new buffer for %s",
            streamdetails.uri,
        )
        audio_buffer = AudioBuffer(pcm_format, checksum)
        streamdetails.buffer = audio_buffer
        task = mass.loop.create_task(fill_buffer_task())
        audio_buffer.attach_producer_task(task)

    # special case: pcm format mismatch, resample on the fly
    # this may happen in some special situations such as crossfading
    # and its a bit of a waste to throw away the existing buffer
    if audio_buffer.pcm_format != pcm_format:
        LOGGER.info(
            "buffered_media_stream: pcm format mismatch, resampling on the fly for %s - "
            "buffer format: %s - requested format: %s",
            streamdetails.uri,
            audio_buffer.pcm_format,
            pcm_format,
        )
        async for chunk in get_ffmpeg_stream(
            audio_input=audio_buffer.iter(seek_position=seek_position),
            input_format=audio_buffer.pcm_format,
            output_format=pcm_format,
        ):
            yield chunk
        return

    # yield data from the buffer
    chunk_count = 0
    try:
        async for chunk in audio_buffer.iter(seek_position=seek_position):
            chunk_count += 1
            yield chunk
    finally:
        LOGGER.log(
            VERBOSE_LOG_LEVEL,
            "buffered_media_stream: Completed, yielded %s chunks",
            chunk_count,
        )


async def get_media_stream(
    mass: MusicAssistant,
    streamdetails: StreamDetails,
    pcm_format: AudioFormat,
    seek_position: int = 0,
    filter_params: list[str] | None = None,
) -> AsyncGenerator[bytes, None]:
    """Get audio stream for given media details as raw PCM."""
    logger = LOGGER.getChild("media_stream")
    logger.log(VERBOSE_LOG_LEVEL, "Starting media stream for %s", streamdetails.uri)
    extra_input_args = streamdetails.extra_input_args or []

    # work out audio source for these streamdetails
    audio_source: str | AsyncGenerator[bytes, None]
    stream_type = streamdetails.stream_type
    if stream_type == StreamType.CUSTOM:
        music_prov = mass.get_provider(streamdetails.provider)
        if TYPE_CHECKING:  # avoid circular import
            assert isinstance(music_prov, MusicProvider)
        audio_source = music_prov.get_audio_stream(
            streamdetails,
            seek_position=seek_position if streamdetails.can_seek else 0,
        )
        seek_position = 0 if streamdetails.can_seek else seek_position
    elif stream_type == StreamType.ICY:
        assert isinstance(streamdetails.path, str)  # for type checking
        audio_source = get_icy_radio_stream(mass, streamdetails.path, streamdetails)
        seek_position = 0  # seeking not possible on radio streams
    elif stream_type == StreamType.HLS:
        assert isinstance(streamdetails.path, str)  # for type checking
        substream = await get_hls_substream(mass, streamdetails.path)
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
            audio_source = get_multi_file_stream(mass, streamdetails, seek_position)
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
    ffmpeg_proc = FFMpeg(
        audio_input=audio_source,
        input_format=streamdetails.audio_format,
        output_format=pcm_format,
        filter_params=filter_params,
        extra_input_args=extra_input_args,
        collect_log_history=True,
        loglevel="debug" if LOGGER.isEnabledFor(VERBOSE_LOG_LEVEL) else "info",
    )

    try:
        await ffmpeg_proc.start()
        assert ffmpeg_proc.proc is not None  # for type checking
        logger.debug(
            "Started media stream for %s - using streamtype: %s - pcm format: %s - ffmpeg PID: %s",
            streamdetails.uri,
            streamdetails.stream_type,
            pcm_format.content_type.value,
            ffmpeg_proc.proc.pid,
        )
        stream_start = mass.loop.time()

        chunk_size = get_chunksize(pcm_format, 1)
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
            bytes_sent += len(chunk)

        # end of audio/track reached
        logger.log(VERBOSE_LOG_LEVEL, "End of stream reached.")
        # wait until stderr also completed reading
        await ffmpeg_proc.wait_with_timeout(5)
        if ffmpeg_proc.returncode not in (0, None):
            log_trail = "\n".join(list(ffmpeg_proc.log_history)[-5:])
            raise AudioError(f"FFMpeg exited with code {ffmpeg_proc.returncode}: {log_trail}")
        if bytes_sent == 0:
            # edge case: no audio data was received at all
            raise AudioError("No audio was received")
        finished = True
    except (Exception, GeneratorExit, asyncio.CancelledError) as err:
        if isinstance(err, asyncio.CancelledError | GeneratorExit):
            # we were cancelled, just raise
            cancelled = True
            raise
        # dump the last 10 lines of the log in case of an unclean exit
        logger.warning("\n".join(list(ffmpeg_proc.log_history)[-10:]))
        raise AudioError(f"Error while streaming: {err}") from err
    finally:
        # always ensure close is called which also handles all cleanup
        await ffmpeg_proc.close()
        # determine how many seconds we've received
        # for pcm output we can calculate this easily
        seconds_received = bytes_sent / pcm_format.pcm_sample_size if bytes_sent else 0
        # store accurate duration
        if finished and not seek_position and seconds_received:
            streamdetails.duration = int(seconds_received)

        logger.log(
            VERBOSE_LOG_LEVEL,
            "stream %s (with code %s) for %s",
            "cancelled" if cancelled else "finished" if finished else "aborted",
            ffmpeg_proc.returncode,
            streamdetails.uri,
        )

        # parse loudnorm data if we have that collected (and enabled)
        if (
            (streamdetails.loudness is None or finished)
            and streamdetails.volume_normalization_mode == VolumeNormalizationMode.DYNAMIC
            and (finished or (seconds_received >= 300))
        ):
            # if dynamic volume normalization is enabled
            # the loudnorm filter will output the measurement in the log,
            # so we can use that directly instead of analyzing the audio
            logger.log(VERBOSE_LOG_LEVEL, "Collecting loudness measurement...")
            if loudness_details := parse_loudnorm(" ".join(ffmpeg_proc.log_history)):
                logger.debug(
                    "Loudness measurement for %s: %s dB",
                    streamdetails.uri,
                    loudness_details,
                )
                mass.create_task(
                    mass.music.set_loudness(
                        streamdetails.item_id,
                        streamdetails.provider,
                        loudness_details,
                        media_type=streamdetails.media_type,
                    )
                )


def create_wave_header(
    samplerate: int = 44100,
    channels: int = 2,
    bitspersample: int = 16,
    duration: int | None = None,
) -> bytes:
    """Generate a wave header from given params."""
    file = BytesIO()

    # Generate format chunk
    format_chunk_spec = b"<4sLHHLLHH"
    format_chunk = struct.pack(
        format_chunk_spec,
        b"fmt ",  # Chunk id
        16,  # Size of this chunk (excluding chunk id and this field)
        1,  # Audio format, 1 for PCM
        channels,  # Number of channels
        int(samplerate),  # Samplerate, 44100, 48000, etc.
        int(samplerate * channels * (bitspersample / 8)),  # Byterate
        int(channels * (bitspersample / 8)),  # Blockalign
        bitspersample,  # 16 bits for two byte samples, etc.
    )
    # Generate data chunk
    data_chunk_spec = b"<4sL"
    if duration is None:
        # use max value possible
        datasize = 4254768000  # = 6,7 hours at 44100/16
    else:
        # calculate from duration
        numsamples = samplerate * duration
        datasize = int(numsamples * channels * (bitspersample / 8))
    data_chunk = struct.pack(
        data_chunk_spec,
        b"data",  # Chunk id
        int(datasize),  # Chunk size (excluding chunk id and this field)
    )
    sum_items = [
        # "WAVE" string following size field
        4,
        # "fmt " + chunk size field + chunk size
        struct.calcsize(format_chunk_spec),
        # Size of data chunk spec + data size
        struct.calcsize(data_chunk_spec) + datasize,
    ]
    # Generate main header
    all_chunks_size = int(sum(sum_items))
    main_header_spec = b"<4sL4s"
    main_header = struct.pack(main_header_spec, b"RIFF", all_chunks_size, b"WAVE")
    # Write all the contents in
    file.write(main_header)
    file.write(format_chunk)
    file.write(data_chunk)

    return file.getvalue()


def create_streaming_wave_header(audio_format: AudioFormat, data_size: int | None = None) -> bytes:
    """
    Generate the wave header of a stream.

    :param audio_format: The PCM format the audio behind the header is in.
    :param data_size: Size of that audio in bytes, or None when it is not known up front.
    """
    channels = audio_format.channels
    sample_rate = audio_format.sample_rate
    bits_per_sample = audio_format.bit_depth
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    # RIFF size & data size both set to 0xFFFFFFFF so clients honoring the WAV
    # length fields don't cut the stream off (create_wave_header hardcodes ~6.7h).
    riff_size = data_chunk_size = 0xFFFFFFFF
    if data_size is not None:
        # a size these fields can not hold leaves them as they are
        riff_size = min(WAVE_HEADER_SIZE - 8 + data_size, riff_size)
        data_chunk_size = min(data_size, data_chunk_size)
    return (
        b"RIFF"
        + struct.pack("<L", riff_size)
        + b"WAVE"
        + b"fmt "
        + struct.pack(
            "<LHHLLHH", 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample
        )
        + b"data"
        + struct.pack("<L", data_chunk_size)
    )


def parse_extinf_metadata(extinf_line: str) -> dict[str, str]:
    """
    Parse metadata from HLS EXTINF line.

    Extracts structured metadata like title="...", artist="..." from EXTINF lines.
    Common in iHeartRadio and other commercial radio HLS streams.

    :param extinf_line: The EXTINF line containing metadata
    """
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
        async with mass.http_session_no_ssl.get(
            url, headers=HTTP_HEADERS_ICY, allow_redirects=True, timeout=timeout
        ) as resp:
            headers = resp.headers
            resp.raise_for_status()
            if not resp.headers:
                raise InvalidDataError("no headers found")
        if headers.get("icy-metaint") is not None:
            stream_type = StreamType.ICY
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
                substreams = await fetch_playlist(mass, url)
                if not any(x for x in substreams if x.length):
                    for line in substreams:
                        if not line.is_url:
                            continue
                        # unfold first url of playlist
                        return await resolve_radio_stream(mass, line.path)
                    raise InvalidDataError("No content found in playlist")
            except IsHLSPlaylist:
                stream_type = StreamType.HLS

    # Pattern to match key="value" pairs in the EXTINF line
    # Handles nested quotes by matching everything until the closing quote
    pattern = r'(\w+)="([^"]*)"'

    matches = re.findall(pattern, extinf_line)
    for key, value in matches:
        metadata[key.lower()] = value


async def get_icy_radio_stream(
    mass: MusicAssistant, url: str, streamdetails: StreamDetails
) -> AsyncGenerator[bytes, None]:
    """Get (radio) audio stream from HTTP, including ICY metadata retrieval."""
    timeout = ClientTimeout(total=None, connect=30, sock_read=5 * 60)
    LOGGER.debug("Start streaming radio with ICY metadata from url %s", url)
    async with mass.http_session_no_ssl.get(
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
                LOGGER.log(
                    VERBOSE_LOG_LEVEL,
                    "ICY Radio streamtitle original: %s",
                    stream_title,
                )
                LOGGER.log(
                    VERBOSE_LOG_LEVEL,
                    "ICY Radio streamtitle cleaned: %s",
                    cleaned_stream_title,
                )
                streamdetails.stream_title = cleaned_stream_title


async def get_hls_substream(
    mass: MusicAssistant,
    url: str,
) -> PlaylistItem:
    """Select the (highest quality) HLS substream for given HLS playlist/URL."""
    timeout = ClientTimeout(total=None, connect=30, sock_read=5 * 60)
    # fetch master playlist and select (best) child playlist
    # https://datatracker.ietf.org/doc/html/draft-pantos-http-live-streaming-19#section-10
    async with mass.http_session_no_ssl.get(
        url, allow_redirects=True, headers=HTTP_HEADERS, timeout=timeout
    ) as resp:
        resp.raise_for_status()
        raw_data = await resp.read()
        encoding = resp.charset or await detect_charset(raw_data)
        master_m3u_data = raw_data.decode(encoding)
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
    if not substream.path.startswith("http"):
        # path is relative, stitch it together
        base_path = url.rsplit("/", 1)[0]
        substream.path = base_path + "/" + substream.path
    return substream


async def get_http_stream(
    mass: MusicAssistant,
    url: str,
    streamdetails: StreamDetails,
    seek_position: int = 0,
    verify_ssl: bool = True,
) -> AsyncGenerator[bytes, None]:
    """Get audio stream from HTTP."""
    LOGGER.debug("Start HTTP stream for %s (seek_position %s)", streamdetails.uri, seek_position)
    if seek_position:
        assert streamdetails.duration, "Duration required for seek requests"
    http_session = mass.http_session if verify_ssl else mass.http_session_no_ssl
    # try to get filesize with a head request
    seek_supported = streamdetails.can_seek
    if seek_position or not streamdetails.size:
        async with http_session.head(url, allow_redirects=True, headers=HTTP_HEADERS) as resp:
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
        in (
            ContentType.UNKNOWN,
            ContentType.M4A,
            ContentType.M4B,
        )
    ):
        LOGGER.warning(
            "Seeking in %s (%s) not possible.",
            streamdetails.uri,
            streamdetails.audio_format.output_format_str,
        )
        seek_position = 0
        streamdetails.seek_position = 0

    # start the streaming from http
    bytes_received = 0
    async with http_session.get(
        url, allow_redirects=True, headers=headers, timeout=timeout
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
    LOGGER.debug(
        "Finished HTTP stream for %s (transferred %s/%s bytes)",
        streamdetails.uri,
        bytes_received,
        streamdetails.size,
    )


async def get_file_stream(
    mass: MusicAssistant,  # noqa: ARG001
    filename: str,
    streamdetails: StreamDetails,
    seek_position: int = 0,
) -> AsyncGenerator[bytes, None]:
    """Get audio stream from local accessible file."""
    if seek_position:
        assert streamdetails.duration, "Duration required for seek requests"
    if not streamdetails.size:
        stat = await asyncio.to_thread(os.stat, filename)
        streamdetails.size = stat.st_size

    # seeking an unknown or container format is not supported due to the (moov) headers
    if seek_position and (
        streamdetails.audio_format.content_type
        in (
            ContentType.UNKNOWN,
            ContentType.M4A,
            ContentType.M4B,
            ContentType.MP4,
        )
    ):
        LOGGER.warning(
            "Seeking in %s (%s) not possible.",
            streamdetails.uri,
            streamdetails.audio_format.output_format_str,
        )
        seek_position = 0
        streamdetails.seek_position = 0

    chunk_size = get_chunksize(streamdetails.audio_format)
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


def get_parts_from_position(
    parts: list[MultiPartPath],
    seek_position: int,
) -> tuple[list[MultiPartPath], int]:
    """
    Get the remaining parts list from a timestamp.

    Arguments:
    parts: The list of  parts
    seek_position: The seeking position in seconds of the tracklist

    Returns:
        In a tuple, A list of  parts, starting with the one at the requested
        seek position and the position in seconds to seek to in the first
        track.
    """
    skipped_duration = 0.0
    for i, part in enumerate(parts):
        if not isinstance(part, MultiPartPath):
            raise InvalidDataError("Multi-file streamdetails requires a list of MultiPartPath")
        if part.duration is None:
            return parts, seek_position
        if skipped_duration + part.duration < seek_position:
            skipped_duration += part.duration
            continue

        position = seek_position - skipped_duration

        # Seeking in some parts is inaccurate, making the seek to a chapter land on the end of
        # the previous track. If we're within 2 second of the end, skip the current track
        if position + 2 >= part.duration:
            LOGGER.debug(
                "Skipping to the next part due to seek position being at the end: %s",
                position,
            )
            if i + 1 < len(parts):
                return parts[i + 1 :], 0
            return parts[i:], int(position)  # last part, cannot skip

        return parts[i:], int(position)

    raise IndexError(f"Could not find any candidate part for position {seek_position}")


async def get_silence(
    duration: int,
    output_format: AudioFormat,
) -> AsyncGenerator[bytes]:
    """Create stream of silence, encoded to format of choice."""
    if output_format.content_type.is_pcm():
        # pcm = just zeros
        for _ in range(duration):
            yield b"\0" * int(output_format.sample_rate * (output_format.bit_depth / 8) * 2)
        return
    if output_format.content_type == ContentType.WAV:
        # wav silence = wave header + zero's
        yield create_wave_header(
            samplerate=output_format.sample_rate,
            channels=2,
            bitspersample=output_format.bit_depth,
            duration=duration,
        )
        for _ in range(duration):
            yield b"\0" * int(output_format.sample_rate * (output_format.bit_depth / 8) * 2)
        return
    # use ffmpeg for all other encodings
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "quiet",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={output_format.sample_rate}:cl={'stereo'}",
        "-t",
        str(duration),
        "-f",
        output_format.output_format_str,
        "-",
    ]
    async with AsyncProcess(args, stdout=True) as ffmpeg_proc:
        async for chunk in ffmpeg_proc.iter_chunked():
            yield chunk


async def resample_pcm_audio(
    input_audio: bytes | AsyncGenerator[bytes],
    input_format: AudioFormat,
    output_format: AudioFormat,
    chunk_size: int | None = None,
) -> AsyncGenerator[bytes]:
    """
    Resample PCM audio from input_format to output_format using ffmpeg.

    Yields chunks of resampled audio as they become available.

    :param input_audio: Raw PCM audio data or async generator of PCM chunks.
    :param input_format: AudioFormat of the input audio.
    :param output_format: Desired AudioFormat for the output audio.
    :param chunk_size: Output chunk size in bytes. Defaults to 1 second of output PCM.
    """
    if chunk_size is None:
        chunk_size = output_format.pcm_sample_size

    async def _as_generator() -> AsyncGenerator[bytes]:
        if isinstance(input_audio, bytes):
            yield input_audio
        else:
            async for chunk in input_audio:
                yield chunk

    if input_format == output_format:
        buffer = b""
        async for chunk in _as_generator():
            buffer += chunk
            while len(buffer) >= chunk_size:
                yield buffer[:chunk_size]
                buffer = buffer[chunk_size:]
        if buffer:
            yield buffer
        return

    async for chunk in get_ffmpeg_stream(
        audio_input=_as_generator(),
        input_format=input_format,
        output_format=output_format,
        chunk_size=chunk_size,
    ):
        yield chunk


def calculate_content_length(
    fmt: AudioFormat,
    seconds: float = 1,
) -> int:
    """
    Calculate the estimated encoded size in bytes for a given format and duration.

    For CBR lossy formats (MP3/AAC), the estimate is near-exact.
    For lossless formats (FLAC), the estimate uses an empirical average
    compression ratio and may differ from actual size by up to ~15%.
    For uncompressed formats (PCM/WAV), the result is exact.

    :param fmt: The audio format to estimate size for.
    :param seconds: Duration in seconds.
    """
    # whole frames: a length with a fraction of a second would else end inside one
    pcm_size = int(fmt.sample_rate * seconds) * (fmt.bit_depth // 8) * fmt.channels
    if fmt.content_type.is_pcm():
        return pcm_size
    if fmt.content_type == ContentType.WAV:
        return WAVE_HEADER_SIZE + pcm_size
    if fmt.content_type in (ContentType.AIFF, ContentType.DSF):
        return pcm_size
    if fmt.bit_rate and fmt.bit_rate < 10000:
        return int(((fmt.bit_rate * 1000) / 8) * seconds)
    if fmt.content_type in (ContentType.FLAC, ContentType.WAVPACK, ContentType.ALAC):
        # FLAC compression_level 0: empirical ratio ~74.7% of PCM
        # Source: https://z-issue.com/wp/flac-compression-level-comparison/
        # Real-world variance: 65-85% depending on audio content.
        return int(pcm_size * 0.747)
    if fmt.content_type == ContentType.MP3:
        return int(((DEFAULT_MP3_BIT_RATE * 1000) / 8) * seconds)
    if fmt.content_type == ContentType.OGG:
        return int((320000 / 8) * seconds)
    if fmt.content_type in (ContentType.AAC, ContentType.M4A):
        # CBR 256kbps as set in get_ffmpeg_args
        return int((256000 / 8) * seconds)
    return int((320000 / 8) * seconds)


# Bump whenever an encoder setting in get_ffmpeg_args, or the header get_ffmpeg_stream
# writes, moves the encoded size. The content-length cache holds measured bytes, so a
# stale entry announces a body we no longer produce. Older entries are never read again
# and expire on their own.
OUTPUT_ENCODING_REVISION: Final[int] = 3


def get_output_format_key(fmt: AudioFormat) -> str:
    """
    Get a stable key representing the output encoding parameters.

    :param fmt: The output audio format.
    """
    return (
        f"{fmt.content_type.value}_{fmt.sample_rate}_{fmt.bit_depth}"
        f"_{fmt.channels}_r{OUTPUT_ENCODING_REVISION}"
    )


CONTENT_LENGTH_CACHE_CATEGORY = 50
CONTENT_LENGTH_CACHE_PROVIDER = "audio"
CONTENT_LENGTH_CACHE_EXPIRATION = 365 * 86400  # 1 year


async def get_content_length(
    mass: MusicAssistant,
    uri: str,
    output_format: AudioFormat,
    seconds: float,
) -> int:
    """
    Get the estimated encoded size, using cached actual measurement when available.

    After a track has been fully streamed, its actual content size and duration
    are cached. On subsequent plays this gives a near-exact content_length:
    - Exact when the requested duration matches the cached duration.
    - Very accurate when the duration differs (derived bytes-per-second).

    Falls back to the static estimate from calculate_content_length() if no cache entry exists.

    :param mass: The MusicAssistant instance (for cache access).
    :param uri: The media URI (e.g. "qobuz://track/12345").
    :param output_format: The output audio format.
    :param seconds: Duration in seconds to estimate.
    """
    cache_key = f"{uri}/{get_output_format_key(output_format)}"
    cached: dict[str, float] | None = await mass.cache.get(
        cache_key,
        provider=CONTENT_LENGTH_CACHE_PROVIDER,
        category=CONTENT_LENGTH_CACHE_CATEGORY,
    )
    if cached is not None:
        cached_size = cached["size"]
        cached_duration = cached["duration"]
        if abs(seconds - cached_duration) < 1:
            # same duration: return the exact cached size
            return int(cached_size)
        # different duration: derive bytes-per-second from the cached measurement
        return int((cached_size / cached_duration) * seconds)
    return calculate_content_length(output_format, seconds)


async def store_content_length_in_cache(
    mass: MusicAssistant,
    uri: str,
    output_format: AudioFormat,
    content_size: int,
    seconds_streamed: float,
) -> None:
    """
    Store the actual content size after a track has been fully streamed.

    :param mass: The MusicAssistant instance (for cache access).
    :param uri: The media URI (e.g. "qobuz://track/12345").
    :param output_format: The output audio format used for encoding.
    :param content_size: Total encoded bytes sent to the player.
    :param seconds_streamed: Duration of audio streamed in seconds.
    """
    if seconds_streamed < 10 or content_size < 1000:
        return
    cache_key = f"{uri}/{get_output_format_key(output_format)}"
    await mass.cache.set(
        cache_key,
        {"size": content_size, "duration": seconds_streamed},
        expiration=CONTENT_LENGTH_CACHE_EXPIRATION,
        provider=CONTENT_LENGTH_CACHE_PROVIDER,
        category=CONTENT_LENGTH_CACHE_CATEGORY,
        persistent=True,
    )


PROBED_DURATION_CACHE_CATEGORY = 51
PROBED_DURATION_CACHE_PROVIDER = "audio"
PROBED_DURATION_CACHE_EXPIRATION = 365 * 86400  # 1 year


async def get_probed_duration(mass: MusicAssistant, uri: str) -> float | None:
    """
    Get the duration determined during an earlier playback of the given item, if any.

    Use for items whose provider does not report a duration, such as podcast episodes
    from a feed without itunes:duration.

    :param mass: The MusicAssistant instance (for cache access).
    :param uri: The media item URI (e.g. "overcast--1://podcast_episode/abc").
    :return: The duration in seconds, or None if the item was never played.
    """
    duration: float | None = await mass.cache.get(
        uri,
        provider=PROBED_DURATION_CACHE_PROVIDER,
        category=PROBED_DURATION_CACHE_CATEGORY,
    )
    return duration


async def store_probed_duration(mass: MusicAssistant, uri: str, duration: float) -> None:
    """
    Store the duration of an item that was determined while streaming it.

    A duration below a second is ignored.

    :param mass: The MusicAssistant instance (for cache access).
    :param uri: The media item URI (e.g. "overcast--1://podcast_episode/abc").
    :param duration: The duration in seconds.
    """
    if duration < 1:
        return
    await mass.cache.set(
        uri,
        duration,
        expiration=PROBED_DURATION_CACHE_EXPIRATION,
        provider=PROBED_DURATION_CACHE_PROVIDER,
        category=PROBED_DURATION_CACHE_CATEGORY,
        persistent=True,
    )


MEASURED_DURATION_CACHE_CATEGORY = 52
MEASURED_DURATION_CACHE_PROVIDER = "audio"
MEASURED_DURATION_CACHE_EXPIRATION = 365 * 86400  # 1 year


async def get_measured_duration(mass: MusicAssistant, uri: str) -> float | None:
    """
    Get the exact length an earlier stream measured for the audio of a provider's item, if any.

    Use for the length of the audio that plays: the one a source reports of itself can be
    rounded, a little off or missing.

    :param mass: The MusicAssistant instance (for cache access).
    :param uri: The uri of the provider's own item (e.g. "spotify--1://track/abc").
    :return: The length in seconds, or None if no length was measured for the item.
    """
    duration: float | None = await mass.cache.get(
        uri,
        provider=MEASURED_DURATION_CACHE_PROVIDER,
        category=MEASURED_DURATION_CACHE_CATEGORY,
    )
    return duration


async def store_measured_duration(mass: MusicAssistant, uri: str, duration: float) -> None:
    """
    Store the exact length of the audio of a provider's item, measured by decoding it to its end.

    A length that is stored already is not written again.

    :param mass: The MusicAssistant instance (for cache access).
    :param uri: The uri of the provider's own item (e.g. "spotify--1://track/abc").
    :param duration: The length in seconds.
    """
    if await get_measured_duration(mass, uri) == duration:
        return
    await mass.cache.set(
        uri,
        duration,
        expiration=MEASURED_DURATION_CACHE_EXPIRATION,
        provider=MEASURED_DURATION_CACHE_PROVIDER,
        category=MEASURED_DURATION_CACHE_CATEGORY,
    )


def arriving_audio_format(streamdetails: StreamDetails) -> AudioFormat:
    """
    Return the format the audio actually arrives in.

    ``audio_format`` is what the source claims, which is meant for display and
    may describe something the provider decoded on our behalf. Every decision
    about the bytes themselves - what to hand ffmpeg, what a buffer holds, what
    depth to carry - has to follow this instead, or real audio gets truncated or
    reinterpreted.

    :param streamdetails: The stream the audio belongs to.
    """
    return streamdetails.decoded_audio_format or streamdetails.audio_format


def pcm_container_bit_depth(bit_depth: int) -> int:
    """
    Return the PCM sample bit depth that matches ``ContentType.from_bit_depth``.

    :param bit_depth: The bit depth of the source, e.g. 8 for probed DSD.
    """
    return bit_depth if bit_depth in (16, 24) else 32


def get_bit_rate(fmt: AudioFormat) -> int:
    """Get the (estimated) bit rate for a given AudioFormat, if known."""
    if fmt.bit_rate:
        return int(fmt.bit_rate / 1000) if fmt.bit_rate >= 10000 else fmt.bit_rate
    return int((calculate_content_length(fmt, seconds=1) / 1000) * 8)


def resolve_output_player_ids(
    mass: MusicAssistant,
    protocol_ids: Iterable[str],
) -> set[str]:
    """
    Resolve output destinations a device protocol reports to their user-facing player identifiers.

    :param mass: Music Assistant instance.
    :param protocol_ids: Ids as a device protocol reports them (its group members): an id
        names a protocol first, a player only when no protocol has it.
    :return: Deduplicated user-facing player identifiers.
    """
    resolved_ids: set[str] = set()
    for protocol_id in protocol_ids:
        player = mass.players.get_player_by_protocol(protocol_id)
        resolved_ids.add(player.player_id if player else protocol_id)
    return resolved_ids


def is_grouping_preventing_dsp(player: PlayerProtocol) -> bool:
    """
    Check if grouping is preventing DSP from being applied to this leader/PlayerGroup.

    If this returns True, no DSP should be applied to the player.
    This function will not check if the Player is in a group, the caller should do that first.

    :param player: The protocol that renders the audio of the player.
    """
    # We require the caller to handle non-leader cases themselves since synced_to
    # can be unreliable in some edge cases
    multi_device_dsp_supported = PlayerFeature.MULTI_DEVICE_DSP in player.supported_features
    # a protocol that leads no group reports no members, or only itself
    members = player.group_members
    child_count = 0 if members == [player.protocol_id] else len(members)

    is_multiple_devices: bool
    if player.provider.domain == "player_group":
        # PlayerGroups have no leader, so having a child count of 1 means
        # the group actually contains only a single player.
        is_multiple_devices = child_count > 1
    elif player.type == PlayerType.GROUP:
        # This is an group player external to Music Assistant.
        is_multiple_devices = True
    else:
        is_multiple_devices = child_count > 0
    return is_multiple_devices and not multi_device_dsp_supported


def parse_loudnorm(raw_stderr: bytes | str) -> float | None:
    """Parse Loudness measurement from ffmpeg stderr output."""
    stderr_data = raw_stderr.decode() if isinstance(raw_stderr, bytes) else raw_stderr
    # the report is the last thing the filter logs, and ffmpeg prints it as a block of its
    # own below the marker line, so the object is delimited rather than on a known line.
    # the marker carries the filter's position in the chain, which is only zero when
    # loudnorm runs on its own
    marker = stderr_data.rfind("[Parsed_loudnorm_")
    if marker < 0:
        return None
    start = stderr_data.find("{", marker)
    if start < 0 or (end := stderr_data.find("}", start)) < 0:
        return None
    try:
        loudness_data = json_loads(stderr_data[start : end + 1])
        measurement = float(loudness_data["input_i"])
    except (*JSON_DECODE_EXCEPTIONS, KeyError, ValueError):
        return None
    # digital silence reads as -inf, which is a report that the clip has no level rather
    # than a level to correct against
    return measurement if isfinite(measurement) else None


def get_normalization_mode(
    preference: VolumeNormalizationMode,
    volume_normalization_enabled: bool,
    streamdetails: StreamDetails,
    source_normalized: bool = False,
) -> VolumeNormalizationMode:
    """
    Get the volume normalization mode for a given queue and stream.

    :param preference: The configured normalization preference for the stream's media type
        (tracks or radio), from the streams core config.
    :param volume_normalization_enabled: Whether normalization is enabled for the queue, already
        resolved from the per-queue setting and its global (queue controller) fallback.
    :param streamdetails: The stream to evaluate.
    :param source_normalized: Whether the provider already delivers this audio at a
        loudness target of its own.
    """
    if not volume_normalization_enabled:
        # disabled for this queue
        return VolumeNormalizationMode.DISABLED
    if streamdetails.media_type == MediaType.AUDIO_SOURCE:
        # live/realtime: upstream producer owns loudness, no measurement to converge on
        return VolumeNormalizationMode.DISABLED
    if source_normalized:
        # the source owns loudness here too: correcting a level it already set would
        # mean normalizing twice, against a measurement of its own output. SOURCE says
        # that out loud - the audio is levelled, just not by us
        return VolumeNormalizationMode.SOURCE
    if streamdetails.media_type == MediaType.SOUND_EFFECT:
        # never measured, and the dynamic fallback compresses short clips
        return VolumeNormalizationMode.DISABLED
    if streamdetails.target_loudness is None:
        # no target loudness set, disable normalization
        return VolumeNormalizationMode.DISABLED

    # handle no measurement available but fallback to dynamic mode is allowed
    if streamdetails.loudness is None and preference == VolumeNormalizationMode.FALLBACK_DYNAMIC:
        return VolumeNormalizationMode.DYNAMIC

    # handle no measurement available and no fallback allowed
    if streamdetails.loudness is None and preference == VolumeNormalizationMode.MEASUREMENT_ONLY:
        return VolumeNormalizationMode.DISABLED

    # handle no measurement available and fallback to fixed gain is allowed
    if streamdetails.loudness is None and preference == VolumeNormalizationMode.FALLBACK_FIXED_GAIN:
        return VolumeNormalizationMode.FIXED_GAIN

    # handle measurement available - chosen mode is measurement
    if streamdetails.loudness is not None and preference not in (
        VolumeNormalizationMode.DISABLED,
        VolumeNormalizationMode.FIXED_GAIN,
        VolumeNormalizationMode.DYNAMIC,
    ):
        return VolumeNormalizationMode.MEASUREMENT_ONLY

    # simply return the preference
    return preference


async def _relay_to_queue(
    inner: AsyncGenerator[bytes], queue: asyncio.Queue[bytes | Exception | None]
) -> None:
    """
    Put the chunks of a stream on a queue, followed by None at its end or the error it raised.

    :param inner: The stream to relay.
    :param queue: The queue its consumer reads from.
    """
    try:
        async with aclosing(inner) as managed_inner:
            async for chunk in managed_inner:
                await queue.put(chunk)
    except (Exception, asyncio.CancelledError) as err:
        task = asyncio.current_task()
        assert task is not None
        # Cancellation must not wait for a queue the closing consumer no longer drains.
        if task.cancelling():
            raise
        # A source-raised cancellation is a clean end, matching FFmpeg feeder semantics.
        await queue.put(None if isinstance(err, asyncio.CancelledError) else err)
    else:
        await queue.put(None)
