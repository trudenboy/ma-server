"""Constants for the Streams Controller."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Final, cast

from music_assistant_models.enums import ContentType, MediaType, VolumeNormalizationMode

from music_assistant.constants import (
    CONF_CROSSFADE_DURATION,
    CONF_ENTRY_CROSSFADE_DURATION,
    CONF_PLAYER_QUEUES,
    DB_TABLE_AUDIO_ANALYSIS,
    DB_TABLE_AUDIO_ANALYSIS_FAILURES,
    DB_TABLE_SETTINGS,
)
from music_assistant.helpers.util import get_total_system_memory, meets_memory_target

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant

# What the volume normalization preference falls back to: Automatic.
DEFAULT_VOLUME_NORMALIZATION_MODE: Final = VolumeNormalizationMode.FALLBACK_DYNAMIC

# Modes that are only ever an outcome, never something to ask for: DYNAMIC is Automatic
# playing an item at a gain from an estimate, SOURCE is set by a source that levels its
# own audio and UNKNOWN is what an unrecognised value deserializes to. None is offered as
# a preference, and one that reaches the config anyway is not honoured as one - it would
# otherwise be handed straight back as the mode to apply, which for SOURCE also means
# claiming a source levelled the audio.
OUTCOME_ONLY_NORMALIZATION_MODES: Final = (
    VolumeNormalizationMode.DYNAMIC,
    VolumeNormalizationMode.SOURCE,
    VolumeNormalizationMode.UNKNOWN,
)

# Ceiling of the limiter that catches peaks a positive normalization gain pushes past full scale.
NORMALIZATION_LIMITER_CEILING_DB: Final = -2.0

# Seconds the first audio of an item waits at most for its loudness estimate once its buffer is
# ready. Without the estimate by then, the item starts at the fixed gain.
LOUDNESS_ESTIMATE_WAIT_SECONDS: Final = 0.25

# The one correction Automatic volume normalization may make to the gain of an item while it
# plays: how fast it moves the gain, in dB per second of audio.
NORMALIZATION_CORRECTION_RATE_DB: Final = 0.2
# How far the running loudness measurement must be off the estimate before it corrects the gain.
NORMALIZATION_CORRECTION_MIN_DB: Final = 1.5
# Seconds of music measured before the running measurement may turn the gain down. It reads
# too low in the first minute, so it never turns music up.
NORMALIZATION_CORRECTION_MUSIC_SECONDS: Final = 60
# Seconds of a station, an episode or an audiobook measured before the running measurement may
# correct the gain, either way.
NORMALIZATION_CORRECTION_SPOKEN_SECONDS: Final = 45


class BufferMode(StrEnum):
    """Buffer mode determines buffer behavior."""

    SEEKABLE = "seekable"
    ROLLING = "rolling"


class BufferSize(StrEnum):
    """Buffer size presets for configuration."""

    MINIMAL = "minimal"
    BALANCED = "balanced"
    MAXIMUM = "maximum"


# Calculate total system memory once at module load time
TOTAL_SYSTEM_MEMORY_GB: Final[float] = get_total_system_memory()

# RAM thresholds for the buffer-size presets, as NOMINAL targets. Both are checked via
# meets_memory_target(), which absorbs the gap between a host's nominal size and what it
# reports (kernel MemTotal reservation plus any integrated-GPU carve-out), so a "4GB" box
# (reporting ~3.8GB) and an "8GB" box (reporting ~7.4GB) both qualify for their tier.
BALANCED_MIN_RAM_GB: Final[float] = 4.0
MAXIMUM_MIN_RAM_GB: Final[float] = 8.0

# Buffer size in seconds for each preset
BUFFER_SIZE_MAP: Final[dict[str, int]] = {
    BufferSize.MINIMAL: 60,
    BufferSize.BALANCED: 300,
    BufferSize.MAXIMUM: 1200,
}

# DSD retains high-rate F32 PCM. Bound each buffer's payload as well as its duration;
# current and next-track buffers can coexist on the hosts eligible for each preset.
DSD_BUFFER_MAX_BYTES: Final[dict[str, int]] = {
    BufferSize.MINIMAL: 64 * 1024 * 1024,
    BufferSize.BALANCED: 128 * 1024 * 1024,
    BufferSize.MAXIMUM: 256 * 1024 * 1024,
}

# Buffer size for radio streams (short rolling buffer)
RADIO_BUFFER_SIZE: Final[int] = 15

# Generic artwork some radio platforms send in the ICY 'StreamUrl' field when a track has
# no cover of its own; treated as no image so the artwork lookup and station image apply.
ICY_PLACEHOLDER_IMAGE_URLS: Final[frozenset[str]] = frozenset(
    {"https://broadcaster.live365.com/static/assets/img/blankart.jpg"}
)


# Ceiling on how fast stream output is handed to a player: a head start, then playback
# speed. Music Assistant serves audio for listening, not for collecting: pulling a whole
# catalogue takes as long as listening to it would.
# Do not remove this pacing to "fix" slow buffering. See the usage policy.
class PacingProfile(StrEnum):
    """Pace at which a stream's output is handed to a player."""

    # every stream but the two below: the flow stream, universal group streams and single
    # tracks, including sources that hand their audio over just-in-time (radio and a Spotify
    # music provider track on its Soloist backend; Spotify Connect is an AUDIO_SOURCE and
    # takes LOW_LATENCY). A pace at playback speed leaves what such a source banks ahead on
    # the server for its end-of-track crossfade, and keeps a player that never stops reading
    # (the flow stream) from running ever further ahead, which some receivers do not survive.
    # The burst is the cushion a player holds: at a session start, at a track boundary for a
    # player that fetches each track only once the previous download completes (Sonos), and
    # after a stall, which ffmpeg makes up at once by itself. It is sized for receivers that
    # need a deep one: a Samsung Music Frame restarts its Cast service on 6 s.
    REALTIME = "realtime"
    # a single track for a player that must hold a whole opening chunk before it plays
    # gapless, see Player.needs_gapless_burst
    GAPLESS_BURST = "gapless_burst"
    # live AudioSource streams, where whatever the burst hands over sits in the
    # player's buffer as listening delay
    LOW_LATENCY = "low_latency"


_PACING: Final[dict[PacingProfile, tuple[str, str]]] = {
    PacingProfile.REALTIME: ("1.0", "10"),
    PacingProfile.GAPLESS_BURST: ("1.1", "60"),
    PacingProfile.LOW_LATENCY: ("1.0", "1"),
}


# A realtime source that allows a single stream (Spotify's soloist backend) delivers audio
# at playback pace and holds that slot until the item ends, so the next item's session only
# starts once this one is over. A session that begins on such an item with little left to
# play reaches that boundary with almost nothing buffered, and the player can drop out in
# the ~1.5 s the restart leaves silent: a Sonos Era 100 dies with 25 s left, survives with
# 45 s, and a banked 5 s lead played nine 30 s tracks in a row cleanly. So bank this many
# seconds before serving the first item of a session when it has less than
# REALTIME_COLD_START_MAX_REMAINING seconds left.
REALTIME_COLD_START_BANK: Final[int] = 5
REALTIME_COLD_START_MAX_REMAINING: Final[int] = 60


def output_pacing_args(profile: PacingProfile = PacingProfile.REALTIME) -> list[str]:
    """Return the ffmpeg pacing arguments for a stream handed to a player."""
    readrate, burst = _PACING[profile]
    return ["-readrate", readrate, "-readrate_initial_burst", burst]


# Seconds of audio a stream of unknown size declares as its length to a player that requires
# one: a length it never reaches, so the player keeps playing until the stream ends.
DECLARED_STREAM_LENGTH_SECONDS: Final[int] = 12 * 3600

# Longest time to keep a stream response open after its last audio byte: the flow stream
# at the end of a queue, and a single item stream to a player that requires a length.
# Players buffer ahead of what they actually render; some of them drop that buffer the
# moment the connection is closed, cutting off the end of the audio. Holding the (idle)
# connection open until they played it out avoids that. What a player holds is about its
# head start, as the stream goes out at playback speed after it.
STREAM_MAX_LEAD_OUT_SECONDS: Final[int] = 300


# Configuration keys
CONF_BUFFER_SIZE: Final[str] = "buffer_size"


def get_available_buffer_sizes() -> list[BufferSize]:
    """
    Return the buffer-size presets allowed for this host's RAM.

    Minimal is always available; Balanced needs ~4GB and Maximum ~8GB (both within the
    reporting tolerance). When total memory is unknown (0.0, e.g. Windows) all presets are
    offered (fail open).
    """
    if TOTAL_SYSTEM_MEMORY_GB == 0.0:
        return [BufferSize.MINIMAL, BufferSize.BALANCED, BufferSize.MAXIMUM]
    sizes = [BufferSize.MINIMAL]
    if meets_memory_target(TOTAL_SYSTEM_MEMORY_GB, BALANCED_MIN_RAM_GB):
        sizes.append(BufferSize.BALANCED)
    if meets_memory_target(TOTAL_SYSTEM_MEMORY_GB, MAXIMUM_MIN_RAM_GB):
        sizes.append(BufferSize.MAXIMUM)
    return sizes


def get_standard_crossfade_duration(mass: MusicAssistant) -> int:
    """
    Return the configured duration of a standard crossfade, in seconds.

    :param mass: The Music Assistant instance to read the setting from.
    """
    return cast(
        "int",
        mass.config.get_raw_core_config_value(
            CONF_PLAYER_QUEUES,
            CONF_CROSSFADE_DURATION,
            CONF_ENTRY_CROSSFADE_DURATION.default_value,
        ),
    )


def _get_default_buffer_size() -> str:
    # Unknown memory (0.0) picks the conservative Minimal default, unlike the
    # available-presets list which fails open — meets_memory_target() also fails open,
    # so the 0.0 case is handled explicitly here before consulting it.
    if TOTAL_SYSTEM_MEMORY_GB == 0.0:
        return BufferSize.MINIMAL
    if meets_memory_target(TOTAL_SYSTEM_MEMORY_GB, MAXIMUM_MIN_RAM_GB):
        return BufferSize.MAXIMUM
    if meets_memory_target(TOTAL_SYSTEM_MEMORY_GB, BALANCED_MIN_RAM_GB):
        return BufferSize.BALANCED
    return BufferSize.MINIMAL


CONF_BUFFER_SIZE_DEFAULT: Final[str] = _get_default_buffer_size()
CONF_ALLOW_CROSSFADE_SAME_ALBUM: Final[str] = "allow_crossfade_same_album"
CONF_SMART_FADES_LOG_LEVEL: Final[str] = "smart_fades_log_level"
CONF_STREAM_SOURCE_MODE: Final[str] = "stream_source_mode"
CONF_UPGRADE_BELOW_QUALITY: Final[str] = "upgrade_below_quality"

# Shortest declared tail overlap (voice over) worth mixing; below this the boundary
# is a plain cut.
MIN_VOICE_OVER_DURATION: Final[float] = 1.0
# Seconds over which the music under a voice over ramps back to full level once the
# voice has ended.
VOICE_OVER_RAMP: Final[float] = 0.4

# Maximum wait for a provider source-stream slot before a speculative attempt gives up.
STREAM_SLOT_WAIT_TIMEOUT: Final[float] = 5.0

# Seconds before the end of a queue item at which the item after it is prepared.
NEXT_ITEM_LEAD_SECONDS: Final[int] = 60

# Seconds an AudioBuffer may go unread before it releases its audio. The queue's pause timeout
# is capped below this, as a paused player could not continue on a released buffer.
BUFFER_INACTIVITY_TIMEOUT: Final[int] = 300

# Total capacity budget when an actual playback start retries/reselects provider mappings.
STREAM_SLOT_PLAYBACK_WAIT_TIMEOUT: Final[float] = 15.0

# Maximum time spent searching other streaming providers for a copy of a track: when every
# known candidate is at its stream limit, and for a better copy (search_better_copy).
STREAM_SLOT_MATCH_TIMEOUT: Final[float] = 5.0

# Maximum time spent searching other streaming providers for a track its own sources list
# as unplayable, as nothing plays without a match.
UNPLAYABLE_TRACK_MATCH_TIMEOUT: Final[float] = 10.0

# Seconds of audio a forward seek may lie beyond what the producer has made and still wait
# on the same buffer (not for a realtime source). Beyond this, the stream is re-fetched at
# the seek position.
SEEK_WAIT_THRESHOLD: Final[int] = 20

# Seconds of already-played audio a seekable buffer keeps within its window, so a skip
# back is served without refetching.
PLAYED_AUDIO_RETENTION: Final[int] = 60

# Seconds a player that closed a stream it plays gets to ask for it again, before its
# queue restarts where it plays now.
LOST_STREAM_GRACE: Final[int] = 15

# Seconds a polled player gets to report the state its poll found before that decision.
# Providers report it from their own update path, which may poll the device once more.
LOST_STREAM_POLL_SETTLE: Final[int] = 5

# Streams webserver default port
DEFAULT_PORT: Final[int] = 8097

# Cache constants for resolved radio URLs
CACHE_CATEGORY_RESOLVED_RADIO_URL: Final[int] = 100
CACHE_PROVIDER: Final[str] = "audio"
# A provider that found no match for a track is not searched for it again until
# its cache entry expires.
CACHE_CATEGORY_NO_TRACK_MATCH: Final[int] = 101
NO_TRACK_MATCH_EXPIRATION: Final[int] = 7 * 24 * 3600

# The codecs a radio station, podcast episode or audiobook is known to hold lossy audio
# in. A container that can also hold lossless audio (Ogg, MP4) is none of them.
LOSSY_SOURCE_CODECS: Final[frozenset[ContentType]] = frozenset(
    {
        ContentType.MP3,
        ContentType.MPEG,
        ContentType.MP2,
        ContentType.AAC,
        ContentType.OPUS,
        ContentType.VORBIS,
    }
)

# StreamDetails.data key providers set to opt into the in-band title handoff.
STREAMDETAILS_INBAND_TITLE_HANDOFF_KEY: Final[str] = "inband_title_handoff"
# StreamDetails.data key with the in-band title (ICY or chained Ogg) the listener hears now,
# for a provider that opted in to show what plays itself (StreamDetails.stream_title is a
# derived view whose setter would overwrite it).
STREAMDETAILS_INBAND_TITLE_KEY: Final[str] = "inband_stream_title"
# StreamDetails.data key where the streams controller records the cleaned title a radio
# station sent last; the stream metadata shows a tidied form of it, which cannot tell a
# repeated title from a new one.
STREAMDETAILS_STATION_TITLE_KEY: Final[str] = "station_stream_title"
# StreamDetails.data key where the streams controller records how many seconds behind the
# live edge an HLS radio stream started (None when its playlist gave no segment durations),
# so the title shown follows what the listener hears.
STREAMDETAILS_HLS_START_SECONDS_KEY: Final[str] = "hls_start_seconds"

# The analysis tables live in their own SQLite file, on a connection of their own.
AA_DB_FILENAME: Final[str] = "audio_analysis.db"
AA_DB_SCHEMA_VERSION: Final[int] = 1
AA_TABLE_ANALYSIS: Final[str] = DB_TABLE_AUDIO_ANALYSIS
AA_TABLE_FAILURES: Final[str] = DB_TABLE_AUDIO_ANALYSIS_FAILURES
AA_TABLE_SETTINGS: Final[str] = DB_TABLE_SETTINGS
# which album, artists or podcast a played item belongs to, for its loudness estimate
AA_TABLE_RELATIONS: Final[str] = "audio_analysis_relations"
