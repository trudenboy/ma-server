"""
Controller to stream audio to players.

The streams controller hosts a basic, unprotected HTTP-only webserver
purely to stream audio packets to players.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress
from dataclasses import dataclass
from ipaddress import ip_address
from math import ceil
from typing import TYPE_CHECKING, cast

from aiofiles.os import wrap
from aiohttp import web
from mashumaro import DataClassDictMixin
from music_assistant_models.audio_processing import AudioQueueProcessing
from music_assistant_models.auth import Scope
from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption, ConfigValueType
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    CrossfadeMode,
    MediaType,
    PlaybackState,
    PlayerFeature,
    StreamType,
    VolumeNormalizationMode,
)
from music_assistant_models.errors import AudioError, InvalidDataError, ProviderUnavailableError
from music_assistant_models.media_items import AudioFormat

from music_assistant.constants import (
    ANNOUNCE_ALERT_FILE,
    CONF_BIND_IP,
    CONF_BIND_PORT,
    CONF_CROSSFADE_MODE,
    CONF_ENTRY_ENABLE_ICY_METADATA,
    CONF_ENTRY_LOG_LEVEL,
    CONF_ENTRY_VOLUME_NORMALIZATION_TARGET,
    CONF_LOG_LEVEL,
    CONF_PUBLISH_IP,
    CONF_VALUE_AUTO,
    CONF_VOLUME_NORMALIZATION_FIXED_GAIN_RADIO,
    CONF_VOLUME_NORMALIZATION_FIXED_GAIN_TRACKS,
    CONF_VOLUME_NORMALIZATION_RADIO,
    CONF_VOLUME_NORMALIZATION_TRACKS,
    DEFAULT_STREAM_HEADERS,
    ICY_HEADERS,
    VERBOSE_LOG_LEVEL,
    WILDCARD_BIND_IPS,
)
from music_assistant.controllers.player_queues.constants import FLOW_PLAYED_OUT_MARGIN
from music_assistant.controllers.players.helpers import AnnounceData
from music_assistant.controllers.streams.audio import StreamsAudio
from music_assistant.controllers.streams.constants import (
    CONF_ALLOW_CROSSFADE_SAME_ALBUM,
    CONF_BUFFER_SIZE,
    CONF_BUFFER_SIZE_DEFAULT,
    CONF_SMART_FADES_LOG_LEVEL,
    CONF_STREAM_SOURCE_MODE,
    CONF_UPGRADE_BELOW_QUALITY,
    DEFAULT_PORT,
    get_available_buffer_sizes,
    get_standard_crossfade_duration,
    output_pacing_args,
)
from music_assistant.controllers.streams.smart_fades.analyzer import SmartFadesAnalyzer
from music_assistant.helpers.audio import (
    audio_source_head_start,
    calculate_content_length,
    create_streaming_wave_header,
    get_mime_type,
    pcm_container_bit_depth,
)
from music_assistant.helpers.ffmpeg import (
    CACHE_ATTR_FFMPEG_VERSION,
    CACHE_ATTR_LIBSOXR_PRESENT,
    check_ffmpeg_version,
    get_ffmpeg_stream,
)
from music_assistant.helpers.ffmpeg import LOGGER as FFMPEG_LOGGER
from music_assistant.helpers.throttle_retry import (
    RequestPriority,
    request_priority,
    set_request_priority,
)
from music_assistant.helpers.util import (
    format_ip_for_url,
    get_ip_addresses,
    get_publish_ip_candidates,
    get_source_ip_for_target,
    sanitize_http_header_value,
)
from music_assistant.helpers.webserver import Webserver, redact_sensitive_headers
from music_assistant.models.core_controller import CoreController
from music_assistant.models.music_provider import MusicProvider
from music_assistant.models.plugin import PluginProvider, PluginSource
from music_assistant.models.smart_fades import SmartFadesMode
from music_assistant.providers.universal_group.constants import UGP_PREFIX
from music_assistant.providers.universal_group.player import UniversalGroupPlayer

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator

    from music_assistant_models.config_entries import CoreConfig
    from music_assistant_models.player import PlayerMedia

    from music_assistant.controllers.player_queues.state import PlayerQueueData
    from music_assistant.controllers.players.audio_sources import AudioSourceSession
    from music_assistant.helpers.json import SerializableType
    from music_assistant.mass import MusicAssistant
    from music_assistant.models.player_protocol import PlayerProtocol


isfile = wrap(os.path.isfile)

# request-scoped key under which a per-item stream request records the queue item it resolved to
_REQUEST_QUEUE_ITEM_ID = "queue_item_id"

# the codecs a queue item can be handed to a player in, as a file and as an HLS stream
_DELIVERY_CODECS: dict[Delivery, tuple[ContentType, ...]] = {
    Delivery.FILE: FILE_CODECS,
    Delivery.HLS: HLS_CODECS,
}

# the headers of every part of an HLS stream, which has a length of its own. A Cast receiver
# fetches the parts from the web page of its app, which only reads what allows its origin
_HLS_HEADERS = {
    "Server": DEFAULT_STREAM_HEADERS["Server"],
    "Cache-Control": "no-cache",
    "Access-Control-Allow-Origin": "*",
}

# the parts of the HLS stream of an item: its playlist, its init segment and its segments
_HLS_PART_PATTERN = (
    f"{re.escape(PLAYLIST_NAME)}|{re.escape(INIT_SEGMENT_NAME)}|\\d+{re.escape(SEGMENT_SUFFIX)}"
)


class StreamsController(CoreController):
    """Controller to stream audio to players."""

    domain: str = "streams"

    def __init__(self, mass: MusicAssistant) -> None:
        """Initialize instance."""
        super().__init__(mass)
        self._server = Webserver(self.logger, enable_dynamic_routes=True)
        self.register_dynamic_route = self._server.register_dynamic_route
        self.unregister_dynamic_route = self._server.unregister_dynamic_route
        self.manifest.name = "Streamserver"
        self.manifest.description = (
            "Music Assistant's core controller that is responsible for "
            "streaming audio to players on the local network."
        )
        self.manifest.icon = "cast-audio"
        self.announcement_renderer = AnnouncementRenderer()
        self.live_announcements = LiveAnnouncementManager(mass, self.logger)
        self._bind_ip: str = "0.0.0.0"  # noqa: S104 - listen on all interfaces by default
        self._base_url: str = ""
        # the address and port players are handed, set in setup
        self.publish_ip: str
        self.publish_port: int
        self._configured_publish_ip: str | None = None
        # every address players may reach this host on, best candidate first; publish_ip is
        # the first of them and the network fingerprint watches the whole list for changes
        self._publish_addresses: list[str] = []
        # the network as it was at the previous setup, to spot a runtime change
        self._network_fingerprint: tuple[str, str, int, tuple[str, ...]] | None = None
        self.audio = StreamsAudio(mass)
        self._smart_fades_analyzer = SmartFadesAnalyzer(self)

    def output_stream_active(self) -> bool:
        """Return whether a queue stream (single item or flow) is actively serving a player."""
        return self._active_output_streams > 0

    async def get_diagnostics(self) -> dict[str, Any]:
        """Return diagnostics info for this controller to include in diagnostics reports."""
        return {
            "active_output_streams": self._active_output_streams,
            "active_announcements": len(self.announcements),
        }

    def output_stream_active(self) -> bool:
        """Return whether a queue stream (single item or flow) is actively serving a player."""
        return self._active_output_streams > 0

    async def get_diagnostics(self) -> dict[str, SerializableType]:
        """Return diagnostics info for this controller to include in diagnostics reports."""
        return {
            "ffmpeg_version": get_global_cache_value(CACHE_ATTR_FFMPEG_VERSION),
            "libsoxr_support": get_global_cache_value(CACHE_ATTR_LIBSOXR_PRESENT),
            "active_output_streams": self._active_output_streams,
            "active_announcements": self.announcement_renderer.active_announcements,
            "active_announcement_renders": self.announcement_renderer.active_renders,
            "active_live_announcements": self.live_announcements.active_sessions,
            "publish_ip_configured": self._configured_publish_ip is not None,
        }

    @property
    def base_url(self) -> str:
        """Return the base_url for the streamserver."""
        return self._base_url

    @property
    def bind_ip(self) -> str:
        """Return the IP address this streamserver is bound to."""
        return self._bind_ip

    @property
    def smart_fades_analyzer(self) -> SmartFadesAnalyzer:
        """Return the SmartFadesAnalyzer instance."""
        return self._smart_fades_analyzer

    async def get_config_entries(
        self, action: str | None = None, values: dict[str, ConfigValueType] | None = None
    ) -> tuple[ConfigEntry, ...]:
        """Return all Config Entries for this core module (if any)."""
        ip_addresses = await get_ip_addresses(include_ipv6=True)
        return (
            ConfigEntry(
                key=CONF_BUFFER_SIZE,
                type=ConfigEntryType.STRING,
                default_value=CONF_BUFFER_SIZE_DEFAULT,
                label="Audio buffer size",
                description="Controls how much audio is buffered in memory. "
                "A larger buffer improves playback stability and seeking "
                "but uses more memory.\n\n"
                "- **Minimal**: Small buffer, "
                "recommended for memory-constrained devices.\n"
                "- **Balanced**: Moderate buffer, "
                "good balance for most systems.\n"
                "- **Maximum**: Large buffer, "
                "best performance for systems with plenty of memory.",
                # Only offer presets the host's RAM can sustain (Balanced >= 4GB,
                # Maximum >= 7GB); see get_available_buffer_sizes.
                options=[
                    ConfigValueOption(size.value.title(), size.value)
                    for size in get_available_buffer_sizes()
                ],
                required=False,
                category="playback",
            ),
            ConfigEntry(
                key=CONF_VOLUME_NORMALIZATION_RADIO,
                type=ConfigEntryType.STRING,
                default_value=DEFAULT_VOLUME_NORMALIZATION_MODE,
                options=_volume_normalization_preference_options(),
                category="volume_normalization",
                advanced=True,
            ),
            ConfigEntry(
                key=CONF_VOLUME_NORMALIZATION_TRACKS,
                type=ConfigEntryType.STRING,
                default_value=DEFAULT_VOLUME_NORMALIZATION_MODE,
                options=_volume_normalization_preference_options(),
                category="volume_normalization",
                advanced=True,
            ),
            ConfigEntry(
                key=CONF_VOLUME_NORMALIZATION_FIXED_GAIN_RADIO,
                type=ConfigEntryType.FLOAT,
                range=(-20, 10),
                default_value=-6,
                category="volume_normalization",
                advanced=True,
            ),
            ConfigEntry(
                key=CONF_VOLUME_NORMALIZATION_FIXED_GAIN_TRACKS,
                type=ConfigEntryType.FLOAT,
                range=(-20, 10),
                default_value=-6,
                category="volume_normalization",
                advanced=True,
            ),
            CONF_ENTRY_VOLUME_NORMALIZATION_TARGET,
            ConfigEntry(
                key=CONF_ALLOW_CROSSFADE_SAME_ALBUM,
                type=ConfigEntryType.BOOLEAN,
                default_value=False,
                category="crossfade",
                advanced=True,
            ),
            ConfigEntry(
                key=CONF_STREAM_SOURCE_MODE,
                type=ConfigEntryType.STRING,
                default_value=StreamSourceMode.BEST_QUALITY,
                options=[ConfigValueOption(mode.value) for mode in StreamSourceMode],
                category="source_selection",
            ),
            ConfigEntry(
                key=CONF_UPGRADE_BELOW_QUALITY,
                type=ConfigEntryType.STRING,
                default_value=UpgradeQuality.OFF,
                options=[ConfigValueOption(quality.value) for quality in UpgradeQuality],
                category="source_selection",
            ),
            ConfigEntry(
                key=CONF_PUBLISH_IP,
                type=ConfigEntryType.STRING,
                default_value=CONF_VALUE_AUTO,
                required=False,
                category="generic",
                advanced=True,
                requires_reload=True,
                validate=_is_valid_publish_ip,
            ),
            ConfigEntry(
                key=CONF_BIND_PORT,
                type=ConfigEntryType.INTEGER,
                default_value=DEFAULT_PORT,
                category="generic",
                advanced=True,
                requires_reload=True,
            ),
            ConfigEntry(
                key=CONF_BIND_IP,
                type=ConfigEntryType.STRING,
                default_value="0.0.0.0",
                options=[ConfigValueOption(x, x) for x in {"0.0.0.0", "::", *ip_addresses}],
                label="Bind to IP/interface",
                description="Start the stream server on this specific interface. \n"
                "Use 0.0.0.0 or :: to bind to all interfaces, which is the default. \n"
                "This is an advanced setting that should normally "
                "not be adjusted in regular setups.",
                category="generic",
                advanced=True,
                required=False,
                requires_reload=True,
            ),
            ConfigEntry(
                key=CONF_SMART_FADES_LOG_LEVEL,
                type=ConfigEntryType.STRING,
                options=CONF_ENTRY_LOG_LEVEL.options,
                default_value="GLOBAL",
                category="generic",
                advanced=True,
            ),
        )

    async def setup(self, config: CoreConfig) -> None:
        """Async initialize of module."""
        # initialize the audio sub-controller (needs mass.streams to be set)
        self.audio.setup()
        # copy log level to audio/ffmpeg loggers
        self.audio.logger.setLevel(self.logger.level)
        FFMPEG_LOGGER.setLevel(self.logger.level)
        self._setup_smart_fades_logger(config)
        # perform check for ffmpeg version
        await check_ffmpeg_version()
        # start the webserver
        self.publish_port = config.get_value(CONF_BIND_PORT, DEFAULT_PORT)
        self.publish_ip = config.get_value(CONF_PUBLISH_IP)
        self._bind_ip = bind_ip = str(config.get_value(CONF_BIND_IP))
        # print a big fat message in the log where the streamserver is running
        # because this is a common source of issues for people with more complex setups
        self.logger.log(
            logging.INFO if self.mass.config.onboard_done else logging.WARNING,
            "\n\n################################################################################\n"
            "Starting streamserver on  %s:%s\n"
            "This is the IP address that is communicated to players.\n"
            "If this is incorrect, audio will not play!\n"
            "See the documentation how to configure the publish IP for the Streamserver\n"
            "in Settings --> Core modules --> Streamserver\n"
            "################################################################################\n",
            self.publish_ip,
            self.publish_port,
        )
        raw_publish_ip = self.mass.config.get_raw_core_config_value(self.domain, CONF_PUBLISH_IP)
        if not _is_valid_publish_ip(raw_publish_ip):
            # config parsing already swapped the invalid stored value for auto; reset the
            # stored value too, so the setting reads back as auto and this warns only once
            self.logger.warning(
                "Published IP address %r in the streams settings is not an IP address, "
                "resetting it to auto",
                raw_publish_ip,
            )
            self.mass.config.set_raw_core_config_value(
                self.domain, CONF_PUBLISH_IP, CONF_VALUE_AUTO
            )
        publish_candidates = await get_publish_ip_candidates(include_ipv6=True)
        bind_ip = str(config.get_value(CONF_BIND_IP))
        self._resolve_publish_state(bind_ip, publish_candidates)
        await self._server.setup(
            bind_ip=bind_ip,
            bind_port=self.publish_port,
            static_routes=[
                (
                    "*",
                    "/flow/{session_id}/{queue_id}/{queue_item_id}/{player_id}.{fmt}",
                    self.serve_queue_flow_stream,
                ),
                (
                    "*",
                    "/flow/{session_id}/{queue_id}/{queue_item_id}/{player_id}.{fmt}"
                    f"/{{hls_part:{_HLS_PART_PATTERN}}}",
                    self.serve_queue_flow_stream,
                ),
                (
                    "*",
                    "/single/{session_id}/{queue_id}/{queue_item_id}/{player_id}.{fmt}",
                    self.serve_queue_item_stream,
                ),
                (
                    "*",
                    "/single/{session_id}/{queue_id}/pos/{queue_index:\\d+}/{player_id}.{fmt}",
                    self.serve_queue_item_stream,
                ),
                ("*", "/announcement/{player_id}.{fmt}", self.serve_announcement_stream),
                (
                    "*",
                    "/pluginsource/{plugin_source}/{player_id}.{fmt}",
                    self.serve_plugin_source_stream,
                ),
                ("GET", "/info", self._handle_info_request),
                ("OPTIONS", "/info", self._handle_info_preflight),
            ],
        )
        # adopt what the server actually bound to: a configured port of 0 is only resolved
        # by the OS at bind time and an unavailable bind IP falls back to all interfaces
        self.publish_port = cast("int", self._server.port)
        self._resolve_publish_state(self._server.bind_ip or DEFAULT_HOST, publish_candidates)
        # print a big fat message in the log where the streamserver is running
        # because this is a common source of issues for people with more complex setups
        self.logger.log(
            logging.INFO if self.mass.config.onboard_done else logging.WARNING,
            "\n\n################################################################################\n"
            "Started streamserver on %s:%s\n"
            "This is the IP address that is communicated to players.\n"
            "If this is incorrect, audio will not play!\n"
            "See the documentation for how to configure the publish IP for the Streamserver\n"
            "in Settings --> System --> Network\n"
            "################################################################################\n",
            self.publish_ip,
            self.publish_port,
        )
        await self._reload_network_dependent_providers()

    async def post_setup(self) -> None:
        """Handle logic after all core controllers have been set up."""
        # the music library migrations have moved any legacy analysis rows over by now
        await self._audio_analysis.setup_database()
        self.mass.create_task(self._audio_analysis.seed_related_loudness())
        # the inbound half of a live announcement rides on the webserver: it is the only
        # one of the two servers that authenticates (and that browsers reach over https)
        self.live_announcements.setup()

    async def close(self) -> None:
        """Cleanup on exit."""
        await self._server.close()

    async def update_config(self, config: CoreConfig, changed_keys: set[str]) -> None:
        """Handle logic when the config is updated."""
        await super().update_config(config, changed_keys)
        if changed_keys & {f"values/{CONF_SMART_FADES_LOG_LEVEL}", f"values/{CONF_LOG_LEVEL}"}:
            self._setup_derived_loggers(config)

    async def resolve_stream_url(
        self, player_id: str, media: PlayerMedia, queue_index: int | None = None
    ) -> str:
        """
        Resolve the stream URL for the given PlayerMedia.

        :param player_id: The (protocol) player ID requesting the stream.
        :param media: The PlayerMedia object for which to resolve the stream URL.
        :param queue_index: Address the queue item by this queue position instead of its id,
            for a player that plays out of a cached copy of the queue: the URL then plays
            whatever the queue holds at that position when the player fetches it.
        :return: The resolved stream URL as a string: for a stream that goes out as an HLS
            stream (see `item_delivery`), the URL of its playlist.
        """
        if media.media_type == MediaType.ANNOUNCEMENT:
            return media.uri
        if media.media_type == MediaType.PLUGIN_SOURCE:
            if media.custom_data and (source_id := media.custom_data.get("source_id")):
                plugin_source = self.mass.players.get_plugin_source(source_id)
                if plugin_source:
                    return await self.get_plugin_source_url(plugin_source, player_id)
            return media.uri
        protocol_player = self.mass.players.get_player(player_id)
        conf_output_codec = cast(
            "str",
            protocol_player.config.get_value(CONF_OUTPUT_CODEC, default="flac")
            if protocol_player
            else "flac",
        )
        output_codec = ContentType.try_parse(conf_output_codec)
        fmt = output_codec.value
        # handle raw pcm without exact format specifiers
        if output_codec.is_pcm() and ";" not in fmt:
            fmt += f";codec=pcm;rate={44100};bitrate={16};channels={2}"
        if media.media_type == MediaType.AUDIO_SOURCE and not media.queue_item_id:
            # a source playing on a player, rather than an item in a queue
            if not media.source_id or not media.queue_session_id:
                raise InvalidDataError("Can not resolve stream URL: Invalid PlayerMedia data")
            stream_url = (
                f"{self.base_url}/source/{media.queue_session_id}"
                f"/{media.source_id}/{player_id}.{fmt}"
            )
            if self._streams_as_hls(protocol_player, output_codec):
                stream_url += f"/{PLAYLIST_NAME}"
            return stream_url
        session_id = media.queue_session_id
        queue_item_id = media.queue_item_id
        if not session_id or not queue_item_id:
            raise InvalidDataError("Can not resolve stream URL: Invalid PlayerMedia data")
        queue_id = media.source_id
        queue = self.mass.player_queues.get(queue_id) if queue_id else None
        crossfade_needs_flow_mode = (
            # if the player(queue) has crossfade enabled but the player(protocol) does not support
            # gapless playback, we need to enforce flow mode
            queue_id
            and (queue_player := self.mass.players.get_player(queue_id))
            and queue_player.config.get_value(CONF_SMART_FADES_MODE) != SmartFadesMode.DISABLED
            and protocol_player
            and not protocol_player.supports_feature(PlayerFeature.GAPLESS_PLAYBACK)
        )
        # the audio overlay is mixed into the queue's continuous (flow) stream;
        # per-item requests would restart the overlay at every track boundary
        overlay_needs_flow_mode = queue is not None and overlay_active(queue)
        # Determine flow_mode based on the actual player's capabilities.
        # This is done here (just-in-time) because the player's protocol determines this
        flow_mode = (
            protocol_player is not None
            and (protocol_player.flow_mode or crossfade_needs_flow_mode)
            and media.media_type not in (MediaType.RADIO, MediaType.PLUGIN_SOURCE)
        )
        if queue_index is not None and not flow_mode:
            return (
                f"{self.base_url}/single/{session_id}/{queue_id}/pos/{queue_index}"
                f"/{player_id}.{fmt}"
            )
        base_path = "flow" if flow_mode else "single"
        return f"{self._server.base_url}/{base_path}/{session_id}/{queue_id}/{queue_item_id}/{player_id}.{fmt}"  # noqa: E501

    async def get_plugin_source_url(self, plugin_source: PluginSource, player_id: str) -> str:
        """Get the url for the Plugin Source stream/proxy."""
        if plugin_source.audio_format.content_type.is_pcm():
            fmt = ContentType.WAV.value
        else:
            fmt = plugin_source.audio_format.content_type.value
        return f"{self._server.base_url}/pluginsource/{plugin_source.id}/{player_id}.{fmt}"

    def update_source_queue_options(
        self,
        queue_id: str,
        source_id: str,
        provider: str,
        *,
        shuffle_enabled: bool | None,
        repeat_mode: RepeatMode | None,
    ) -> None:
        """
        Mirror a live session's shuffle/repeat state onto the consuming queue.

        Used by plugin providers whose AudioSource declares queue capabilities
        (e.g. Spotify Connect) to reflect session-side option changes into the
        normal PlayerQueue view. A None value (and RepeatMode.UNKNOWN) leaves
        that option untouched.

        The update is rejected silently unless the queue's current item is an
        AudioSource owned by ``provider`` with ``item_id == source_id``.

        :param queue_id: The queue whose options should receive the update.
        :param source_id: The AudioSource.item_id emitting this update.
        :param provider: The provider instance id emitting this update.
        :param shuffle_enabled: The session's shuffle state, or None to skip.
        :param repeat_mode: The session's repeat mode, or None to skip.
        """
        queue = self.mass.player_queues.get(queue_id)
        if queue is None:
            return
        media_item = queue.current_item.media_item if queue.current_item else None
        # options are queue-scoped, so the identity anchor is the queue item's media
        # item — unlike stream metadata this must also accept the source-selection
        # window where the item's streamdetails do not exist yet (the provider replays
        # the session's cached options right when it claims the queue)
        if (
            media_item is None
            or media_item.media_type != MediaType.AUDIO_SOURCE
            or media_item.provider != provider
            or media_item.item_id != source_id
        ):
            self.logger.debug(
                "Rejected queue options update for queue %s from provider %s source %s",
                queue_id,
                provider,
                source_id,
            )
            return
        if repeat_mode == RepeatMode.UNKNOWN:
            # an unknown mode is not a report
            repeat_mode = None
        changed = False
        if shuffle_enabled is not None and queue.shuffle_enabled != shuffle_enabled:
            # apply through the queue controller so any MA-owned tail behind the
            # session is (un)shuffled along with the flag; scheduled as a task
            # because this callback is synchronous — the task re-validates the
            # delegation under the player lock before applying
            self.mass.create_task(
                self.mass.player_queues._apply_mirrored_shuffle(
                    queue_id, source_id, provider, shuffle_enabled
                )
            )
        if repeat_mode is not None and queue.repeat_mode != repeat_mode:
            queue.repeat_mode = repeat_mode
            changed = True
        if changed:
            self.mass.player_queues.signal_update(queue_id)

    def close_superseded_item_streams(self, queue_id: str, current_session_id: str | None) -> None:
        """
        Abort open per-item responses of sessions the queue has moved past.

        :param queue_id: The queue whose open responses to check.
        :param current_session_id: The session that owns playback now; every open
            response of another session is aborted.
        """
        for session_id, request in list(self._open_item_streams.get(queue_id) or []):
            if session_id == current_session_id:
                continue
            # aborted rather than closed: a graceful close waits for the very send
            # buffer the player stopped reading, which is what kept this alive
            if (transport := request.transport) is not None:
                transport.abort()

    def restart_lost_stream(self, stream_url: str) -> bool:
        """
        Restart the queue of a stream a player gave up on, at the position that plays now.

        For a player that reports a playback error on a stream it was playing. Only the flow
        stream of the queue's current session restarts, within the queue's restart limit.

        :param stream_url: The URL of the stream the player gave up on.
        :return: Whether the queue restarts.
        """
        flow_url_prefix = f"{self.base_url}/flow/"
        if not stream_url.startswith(flow_url_prefix):
            return False
        # <session_id>/<queue_id>/<queue_item_id>/<player_id>.<fmt>
        url_parts = stream_url.removeprefix(flow_url_prefix).split("/")
        if len(url_parts) != 4:
            return False
        session_id, queue_id = url_parts[:2]
        return self.mass.player_queues.restart_lost_flow_stream(queue_id, session_id)

    def close_superseded_item_streams(self, queue_id: str, current_session_id: str | None) -> None:
        """
        Abort open per-item responses of sessions the queue has moved past.

        :param queue_id: The queue whose open responses to check.
        :param current_session_id: The session that owns playback now; every open
            response of another session is aborted.
        """
        for session_id, request in list(self._open_item_streams.get(queue_id) or []):
            if session_id == current_session_id:
                continue
            # aborted rather than closed: a graceful close waits for the very send
            # buffer the player stopped reading, which is what kept this alive
            if (transport := request.transport) is not None:
                transport.abort()

    def requested_item_ids(self, queue_id: str, session_id: str) -> set[str]:
        """
        Return the ids of the queue items that players have an open GET request for.

        A requested item can still be waiting for its first audio.

        :param queue_id: The queue whose stream requests to look at.
        :param session_id: The playback session the requests must belong to.
        """
        return self._requested_item_ids(queue_id, session_id)

    def served_to_end(self, queue_id: str, session_id: str, queue_item_id: str) -> bool:
        """
        Return whether all of the audio of a queue item went out to a player in a playback session.

        :param queue_id: The queue the item belongs to.
        :param session_id: The playback session the item was streamed in.
        :param queue_item_id: The queue item.
        """
        record = self._items_served_to_end.get(queue_id)
        return record is not None and record[0] == session_id and queue_item_id in record[1]

    def restart_lost_stream(self, stream_url: str) -> bool:
        """
        Restart the queue of a stream a player gave up on, at the position that plays now.

        For a player that reports a playback error on a stream it was playing. Only the flow
        stream of the queue's current session restarts, within the queue's restart limit.

        :param stream_url: The URL of the stream the player gave up on.
        :return: Whether the queue restarts.
        """
        flow_url_prefix = f"{self.base_url}/flow/"
        if not stream_url.startswith(flow_url_prefix):
            return False
        # <session_id>/<queue_id>/<queue_item_id>/<player_id>.<fmt>, with the playlist of an
        # HLS stream under it
        url_parts = (
            stream_url.removeprefix(flow_url_prefix).removesuffix(f"/{PLAYLIST_NAME}").split("/")
        )
        if len(url_parts) != 4:
            return False
        session_id, queue_id = url_parts[:2]
        return self.mass.player_queues.restart_lost_flow_stream(queue_id, session_id)

    def item_delivery(
        self,
        player: PlayerProtocol,
        queue_item: QueueItem,
        output_codec: ContentType | None = None,
        requested_format: AudioFormat | None = None,
        settles: bool = True,
    ) -> Delivery:
        """
        Return how the single item stream of a queue item is handed to a player.

        A file and an HLS stream (`Delivery.HLS`) have a declared length and answer requests
        for a part of them, so the player can pause, resume and seek by itself. The item goes
        out in the first of those the player takes its codec in (`PlayerProtocol.deliveries_for`)
        that it can, else as a stream without a length (`Delivery.STREAM`): a live HLS stream
        for a player that takes the codec only as HLS. What the first request for the audio of
        an item is answered with stands for the rest of the playback session of its queue. An
        item that goes out as a file or an HLS stream plays without the fade-in of a resume.

        :param player: The player that fetches the stream.
        :param queue_item: The queue item the stream carries.
        :param output_codec: The codec the stream is encoded in for the player, None for
            the codec the item is streamed in to it.
        :param requested_format: The format a request for the item is answered in, for the
            route that answers it. Whoever asks without one, before that request, gets the
            answer the request for its audio is expected to get: a podcast episode whose
            source is not open yet counts as one whose source tells its length.
        :param settles: Whether that request is one for the audio of the item. A probe
            settles nothing.
        """
        if queue_item.media_type not in FILE_MEDIA_TYPES:
            return Delivery.STREAM
        if output_codec is None:
            output_codec = self._item_codec(player, queue_item)
        deliveries = [
            delivery
            for delivery in player.deliveries_for(output_codec)
            if delivery != Delivery.STREAM and output_codec in _DELIVERY_CODECS[delivery]
        ]
        if not deliveries or not (queue := self.mass.player_queues.get(queue_item.queue_id)):
            return Delivery.STREAM
        if self._plays_again_with_its_mixes(queue, queue_item):
            # asked every time: the item plays again within the session its answer stands for
            choice = Delivery.STREAM
        else:
            stored = self._delivery_choice(queue_item.queue_id, queue_item.queue_item_id)
            if stored is not None:
                return stored if stored in deliveries else Delivery.STREAM
            choice = next(
                (
                    delivery
                    for delivery in deliveries
                    if self._can_deliver(
                        delivery, player, queue, queue_item, output_codec, requested_format
                    )
                ),
                Delivery.STREAM,
            )
        if settles and requested_format is not None:
            self._settle_delivery(queue_item.queue_id, queue_item.queue_item_id, choice)
            if choice != Delivery.STREAM and queue_item.streamdetails is not None:
                # the player reads the item from many positions, each of which would fade in
                queue_item.streamdetails.fade_in = False
        return choice

    def serves_as_file(
        self,
        player: PlayerProtocol,
        queue_item: QueueItem,
        output_codec: ContentType | None = None,
        requested_format: AudioFormat | None = None,
        settles: bool = True,
    ) -> bool:
        """
        Return whether the single item stream of a queue item is served to a player as a file.

        See `item_delivery`.

        :param player: The player that fetches the stream.
        :param queue_item: The queue item the stream carries.
        :param output_codec: The codec the stream is encoded in for the player, None for
            the codec the item is streamed in to it.
        :param requested_format: The format a request for the item is answered in, for the
            route that answers it.
        :param settles: Whether that request is one for the audio of the item.
        """
        return (
            self.item_delivery(player, queue_item, output_codec, requested_format, settles)
            == Delivery.FILE
        )

    def serves_in_parts(self, player: PlayerProtocol, queue_item: QueueItem) -> bool:
        """
        Return whether a queue item is served to a player in parts it asks for itself.

        That is as a file or as an HLS stream with its length (see `item_delivery`): the
        player can pause, resume and seek in the item by itself.

        :param player: The player that fetches the stream.
        :param queue_item: The queue item the stream carries.
        """
        return self.item_delivery(player, queue_item) != Delivery.STREAM

    def pauses_in_place(self, player: PlayerProtocol, queue_item: QueueItem) -> bool:
        """
        Return whether a player resumes a queue item by itself after a pause.

        That is an item served in parts (see `serves_in_parts`), and a track, podcast episode
        or audiobook that goes out as a live HLS stream, which waits for its player. A radio
        station or live source runs on while its player pauses: a pause there is a stop.

        :param player: The player that fetches the stream.
        :param queue_item: The queue item the stream carries.
        """
        if queue_item.media_type not in FILE_MEDIA_TYPES:
            return False
        codec = self._item_codec(player, queue_item)
        delivery = self.item_delivery(player, queue_item, codec)
        return delivery != Delivery.STREAM or self._streams_as_hls(player, codec)

    def stream_url_serves_as_file(self, stream_url: str) -> bool:
        """
        Return whether a stream URL that is handed to a player is answered as a file.

        :param stream_url: A URL from `resolve_stream_url`.
        """
        single_url_prefix = f"{self.base_url}/single/"
        if not stream_url.startswith(single_url_prefix):
            return False
        # <session_id>/<queue_id>/<queue_item_id>/<player_id>.<fmt>, or with the item named
        # by its position in the queue: <session_id>/<queue_id>/pos/<index>/<player_id>.<fmt>
        url_parts = stream_url.removeprefix(single_url_prefix).split("/")
        item: str | int
        if len(url_parts) == 4:
            item = url_parts[2]
        elif len(url_parts) == 5 and url_parts[2] == "pos" and url_parts[3].isdecimal():
            item = int(url_parts[3])
        else:
            return False
        player_id, _, fmt = url_parts[-1].partition(".")
        player = self.mass.players.get_output_protocol(player_id)
        queue_item = self.mass.player_queues.get_item(url_parts[1], item)
        if player is None or queue_item is None:
            return False
        return self.serves_as_file(player, queue_item, ContentType.try_parse(fmt))

    def sent_in_parts(self, queue_id: str, queue_item_id: str) -> bool:
        """
        Return whether a queue item went out in parts the player asks for itself.

        That is as a file or as an HLS stream with its length, in the session its queue plays
        in now.

        :param queue_id: The queue the item is on.
        :param queue_item_id: The queue item.
        """
        return self._delivery_choice(queue_id, queue_item_id) in (Delivery.FILE, Delivery.HLS)

    def release_file_streams(self, queue_id: str, current_session_id: str | None) -> None:
        """
        Release the files, HLS streams and live HLS streams of a queue in past sessions.

        :param queue_id: The queue whose files, HLS streams and live HLS streams to release.
        :param current_session_id: The session that owns playback now, if any.
        """
        self._file_streams.release(queue_id, current_session_id)
        self._hls_streams.release(queue_id, current_session_id)
        self._live_hls_streams.release(queue_id, current_session_id)

    @_log_not_found
    async def serve_queue_item_stream(self, request: web.Request) -> web.StreamResponse:  # noqa: C901, PLR0912, PLR0915
        """Stream single queueitem audio to a player."""
        self._log_request(request)
        # what a stream request asks of a provider is playback
        set_request_priority(RequestPriority.HIGH)
        queue_id = request.match_info["queue_id"]
        player_id = request.match_info["player_id"]
        if not (queue := self.mass.player_queues.get(queue_id)):
            raise web.HTTPNotFound(reason=f"Unknown Queue: {queue_id}")
        session_id = request.match_info["session_id"]
        pq_data = self.mass.player_queues.queue_data(queue.queue_id)
        if pq_data.session_id is None or session_id != pq_data.session_id:
            raise web.HTTPNotFound(reason=f"Unknown (or invalid) session: {session_id}")
        if not (player := self.mass.players.get_output_protocol(player_id)):
            raise web.HTTPNotFound(reason=f"Unknown Player: {player_id}")
        queue_item_id = request.match_info["queue_item_id"]
        queue_item = self.mass.player_queues.get_item(queue_id, queue_item_id)
        if not queue_item:
            raise web.HTTPNotFound(reason=f"Unknown Queue item: {queue_item_id}")
        if not queue_item.streamdetails:
            try:
                queue_item.streamdetails = await self.audio.get_stream_details(
                    queue_item=queue_item
                )
            except Exception as e:
                self.logger.error(
                    "Failed to get streamdetails for QueueItem %s: %s", queue_item_id, e
                )
                queue_item.available = False
                raise web.HTTPNotFound(reason=f"No streamdetails for Queue item: {queue_item_id}")

        # pick output format based on the streamdetails and player capabilities
        pcm_format = await self.audio.select_pcm_format(
            player=player, streamdetails=queue_item.streamdetails, smartfades_enabled=True
        )
        output_format = await self.audio.get_output_format(
            output_format_str=request.match_info["fmt"],
            player=player,
            content_sample_rate=pcm_format.sample_rate,
            content_bit_depth=pcm_format.bit_depth,
        )
        hls_part = request.match_info.get("hls_part")

        # prepare request, add some DLNA/UPNP compatible headers
        # icy-name is sanitized to avoid a "Potential header injection attack" exception by aiohttp
        # see https://github.com/music-assistant/support/issues/4913
        headers = {
            **DEFAULT_STREAM_HEADERS,
            "icy-name": queue_item.name.replace("\n", " ").replace("\r", " ").replace("\t", " "),
            "contentFeatures.dlna.org": "DLNA.ORG_OP=01;DLNA.ORG_FLAGS=01500000000000000000000000000000",  # noqa: E501
            "Accept-Ranges": "none",
            "Content-Type": get_mime_type(output_format.output_format_str),
        }

        resp = web.StreamResponse(status=200, reason="OK", headers=headers)
        resp.content_type = get_mime_type(output_format.output_format_str)
        http_profile = await self.mass.config.get_player_config_value(
            player_id, CONF_HTTP_PROFILE, default="default", return_type=str
        )
        if http_profile == "forced_content_length" and not queue_item.duration:
            # just set an insane high content length to make sure the player keeps playing
            resp.content_length = calculate_content_length(output_format, 12 * 3600)
        elif http_profile == "forced_content_length" and queue_item.duration:
            # estimate content length based on effective duration
            # account for seek position (e.g., crossfade from previous track)
            seek_pos = queue_item.streamdetails.seek_position if queue_item.streamdetails else 0
            effective_duration = max(queue_item.duration - seek_pos, 1)
            # use cached actual bytes-per-second if available (from a previous stream)
            resp.content_length = await get_content_length(
                self.mass, queue_item.uri, output_format, effective_duration
            )
        elif http_profile == "chunked":
            resp.enable_chunked_encoding()

        await resp.prepare(request)

        # return early if this is not a GET request
        if request.method != "GET":
            return resp

        if queue_item.media_type != MediaType.TRACK:
            # no crossfade on non-tracks
            smart_fades_mode = SmartFadesMode.DISABLED
        else:
            smart_fades_mode = await self.mass.config.get_player_config_value(
                queue.queue_id, CONF_SMART_FADES_MODE, return_type=SmartFadesMode
            )
            standard_crossfade_duration = self.mass.config.get_raw_player_config_value(
                queue.queue_id, CONF_CROSSFADE_DURATION, 10
            )
        if (
            smart_fades_mode != SmartFadesMode.DISABLED
            and PlayerFeature.GAPLESS_PLAYBACK not in player.state.supported_features
        ):
            self.logger.warning(
                "Crossfade disabled: Player %s does not support gapless playback, "
                "consider enabling flow mode to enable crossfade on this player.",
                player.state.name if player else "Unknown Player",
            )
            smart_fades_mode = SmartFadesMode.DISABLED

        if smart_fades_mode != SmartFadesMode.DISABLED:
            # crossfade is enabled, use special crossfaded single item stream
            # where the crossfade of the next track is present in the stream of
            # a single track. This only works if the player supports gapless playback!
            audio_input = self.audio.get_queue_item_stream_with_smartfade(
                player=player,
                queue_item=queue_item,
                pcm_format=pcm_format,
                smart_fades_mode=smart_fades_mode,
                standard_crossfade_duration=standard_crossfade_duration,
            )
        else:
            # no crossfade, just a regular single item stream
            audio_input = self.audio.get_queue_item_stream(
                queue_item=queue_item,
                pcm_format=pcm_format,
                seek_position=queue_item.streamdetails.seek_position,
                playback_speed=cast(
                    "float", queue_item.extra_attributes.get("playback_speed", 1.0)
                ),
            )
        # stream the audio
        # this final ffmpeg process in the chain will convert the raw, lossless PCM audio into
        # the desired output format for the player including any player specific filter params
        # such as channels mixing, DSP, resampling and, only if needed, encoding to lossy formats
        first_chunk_received = False
        bytes_sent = 0
        async for chunk in get_ffmpeg_stream(
            audio_input=audio_input,
            input_format=pcm_format,
            output_format=output_format,
            filter_params=self.audio.get_player_filter_params(
                player_id=player.player_id, input_format=pcm_format, output_format=output_format
            ),
        ):
            try:
                await resp.write(chunk)
                bytes_sent += len(chunk)
                if not first_chunk_received:
                    first_chunk_received = True
                    # inform the queue that the track is now loaded in the buffer
                    # so for example the next track can be enqueued
                    self.mass.player_queues.track_loaded_in_buffer(
                        queue_item.queue_id, queue_item.queue_item_id
                    )
            except (BrokenPipeError, ConnectionResetError, ConnectionError) as err:
                if (
                    first_chunk_received
                    and not player.stop_called
                    and queue_item.streamdetails.duration  # ignore for radio streams
                ):
                    # Player disconnected (unexpected) after receiving at least some data
                    # This could indicate buffering issues, network problems,
                    # or player-specific issues.
                    self.logger.warning(
                        "Player %s disconnected prematurely from stream for %s (%s) - "
                        "error: %s, sent %d bytes, content_length=%s",
                        queue.display_name,
                        queue_item.name,
                        queue_item.uri,
                        err.__class__.__name__,
                        bytes_sent,
                        resp.content_length,
                    )
                break
        if queue_item.streamdetails.stream_error:
            self.logger.error(
                "Error streaming QueueItem %s (%s) to %s",
                queue_item.name,
                queue_item.uri,
                queue.display_name,
            )
        elif (
            bytes_sent > 0
            and queue_item.streamdetails
            and queue_item.streamdetails.seconds_streamed
        ):
            # cache the actual encoded bytes-per-second for this URI + output format
            # so future content_length estimates are near-exact
            self.mass.create_task(
                store_content_length_in_cache(
                    self.mass,
                    queue_item.uri,
                    output_format,
                    bytes_sent,
                    queue_item.streamdetails.seconds_streamed,
                )
            )
        return resp

    @_log_not_found
    async def serve_audio_source_stream(self, request: web.Request) -> web.StreamResponse:  # noqa: PLR0915
        """Stream a live AudioSource playing on a player."""
        self._log_request(request)
        # what a stream request asks of a provider is playback
        set_request_priority(RequestPriority.HIGH)
        session, player, prov = self._resolve_audio_source_request(request)
        if "hls_part" in request.match_info:
            return await self._serve_live_source(request, session, player)
        playback_session_id = session.playback_session_id
        # the session's own player, never the url's: the consuming player differs for
        # protocol and group members, and the claim belongs to the owner
        source_player_id = session.player_id

        # A renderer probing with HEAD must not trigger the selection side effects
        # on_source_selected fires (stopping the previous player, redirecting a
        # disallowed switch), so answer it without touching the plugin.
        if request.method != "GET":
            return await self._serve_audio_source_head(request, session, player)

        stream_session_id = uuid4().hex
        # wire the provider in before awaiting the hook: a plugin that claims the
        # source and then raises must still get its release
        claimed = False
        serving = False
        try:
            try:
                claimed = True
                await prov.on_source_selected(
                    # deliberately the owner for both: providers store this id to stop
                    # or re-target the player later, and the url's player can be an
                    # ephemeral protocol bridge whose id is invalid by then
                    session.source_id,
                    source_player_id,
                    source_player_id,
                    stream_session_id,
                )
                if not self.mass.players.claim_audio_source_session(
                    session, playback_session_id, stream_session_id
                ):
                    raise web.HTTPNotFound(reason="AudioSource session was superseded")
            except RuntimeError as err:
                # the plugin refuses this player (e.g. it just redirected playback
                # elsewhere); a 404 makes the renderer drop the connection instead of
                # retrying a 500 as transient
                self.logger.info(
                    "AudioSource %s aborted stream for player %s: %s",
                    session.source_id,
                    player.protocol_id,
                    err,
                )
                raise web.HTTPNotFound(reason=str(err)) from err

            if (streamdetails := session.streamdetails) is None:
                try:
                    streamdetails = await prov.get_stream_details(
                        session.source_id, MediaType.AUDIO_SOURCE
                    )
                except Exception as err:
                    self.logger.error(
                        "Failed to get streamdetails for AudioSource %s: %s",
                        session.source_id,
                        err,
                    )
                    raise web.HTTPNotFound(reason="Failed to get stream details") from err
                session.attach_streamdetails(streamdetails)

            resp, audio_bytes = await self._prepare_audio_source_stream(
                request=request,
                player=player,
                session=session,
                streamdetails=streamdetails,
                provider=prov,
                stream_session_id=stream_session_id,
            )
            serving = True
            self._active_output_streams += 1
            try:
                async with aclosing(audio_bytes):
                    async for chunk in audio_bytes:
                        if (
                            self.mass.players.get_audio_source_session(source_player_id)
                            is not session
                            or session.playback_session_id != playback_session_id
                            or session.stream_session_id != stream_session_id
                        ):
                            self.logger.debug(
                                "Ending stream for %s: a newer request took the source over",
                                session.source.name,
                            )
                            break
                        try:
                            await resp.write(chunk)
                        except BrokenPipeError, ConnectionResetError, ConnectionError:
                            break
            finally:
                self._active_output_streams -= 1
            return resp
        finally:
            if claimed:
                try:
                    await prov.on_source_unselected(
                        session.source_id, source_player_id, stream_session_id
                    )
                except Exception:
                    self.logger.warning(
                        "on_source_unselected raised for provider %s source %s player %s",
                        prov.instance_id,
                        session.source_id,
                        source_player_id,
                        exc_info=True,
                    )
            if not serving:
                self.mass.create_task(
                    self._release_unstarted_audio_source(session, playback_session_id),
                    task_name=f"release_unstarted_audio_source_{source_player_id}",
                )

    @_log_not_found
    async def serve_queue_flow_stream(self, request: web.Request) -> web.StreamResponse:  # noqa: PLR0915
        """Stream Queue Flow audio to player."""
        self._log_request(request)
        # what a stream request asks of a provider is playback
        set_request_priority(RequestPriority.HIGH)
        queue_id = request.match_info["queue_id"]
        player_id = request.match_info["player_id"]
        if not (queue := self.mass.player_queues.get(queue_id)):
            raise web.HTTPNotFound(reason=f"Unknown Queue: {queue_id}")
        session_id = request.match_info["session_id"]
        queue_data = self.mass.player_queues.queue_data(queue_id)
        if queue_data.session_id is None or session_id != queue_data.session_id:
            raise web.HTTPNotFound(reason=f"Unknown (or invalid) session: {session_id}")
        if not (player := self.mass.players.get_output_protocol(player_id)):
            raise web.HTTPNotFound(reason=f"Unknown Player: {player_id}")
        hls_part = request.match_info.get("hls_part")
        if (
            hls_part is not None
            and (live := self._live_hls_streams.get(player_id, _flow_key(request))) is not None
        ):
            # also once the flow stream ended: the player plays out the segments it holds
            return await self._serve_live_part(request, live)
        if self.mass.player_queues.flow_stream_finished(queue_id):
            # the session already streamed everything it had; a player that opens it again
            # (Sonos reconnects to a stream url that ended) would replay the current track
            self.logger.debug(
                "Denying flow stream request from %s: its session already streamed to the end",
                player.display_name,
            )
            if request.headers.get("Range") and (range_start := request.http_range.start):
                # a Cast receiver resumes a stream that closed short of its declared length;
                # a 404 makes it drop its buffer, a 416 lets it play out and finish
                raise web.HTTPRequestRangeNotSatisfiable(
                    headers={"Content-Range": f"bytes */{range_start}"}
                )
            raise web.HTTPNotFound(reason=f"Flow stream already finished: {session_id}")
        if (
            request.method == "GET"
            and request.headers.get("Range")
            and (range_start := request.http_range.start)
            and (flow_sent := self._flow_bytes_sent.get(player_id))
            and flow_sent[0] == request.path
            and range_start <= flow_sent[1]
            and self.mass.player_queues.restart_lost_flow_stream(queue_id, session_id)
        ):
            # the player lost its connection and asks to continue after the bytes it holds,
            # which a new stream can not do: the queue restarts it where it plays now
            raise web.HTTPRequestRangeNotSatisfiable(
                headers={"Content-Range": f"bytes */{range_start}"}
            )
        start_queue_item_id = request.match_info["queue_item_id"]
        start_queue_item = self._get_flow_start_item(queue, start_queue_item_id)
        if not start_queue_item:
            raise web.HTTPNotFound(reason=f"Unknown Queue item: {start_queue_item_id}")

        # select the highest possible PCM settings for this player
        flow_pcm_format = await self.audio.select_flow_format(player)

        # work out output format/details
        output_format = await self.audio.get_output_format(
            output_format_str=request.match_info["fmt"],
            player=player,
            content_sample_rate=flow_pcm_format.sample_rate,
            content_bit_depth=flow_pcm_format.bit_depth,
        )
        # work out ICY metadata support
        icy_preference = self.mass.config.get_protocol_value(
            player_id,
            CONF_ENTRY_ENABLE_ICY_METADATA.key,
            CONF_ENTRY_ENABLE_ICY_METADATA.default_value,
        )
        # use current item here and not buffered item, otherwise
        # the icy metadata will be too much ahead
        icy = (
            self._icy_framing(request, lambda: queue.current_item, full=icy_preference == "full")
            if icy_preference != "disabled"
            else None
        )

        # prepare request, add some DLNA/UPNP compatible headers.
        # icy-name (in DEFAULT_STREAM_HEADERS) is always present so players have a
        # readable stream name; the rest of the ICY/shoutcast metadata headers are
        # only advertised when the client actually requested ICY metadata, rather
        # than on every flow response.
        headers = {
            **DEFAULT_STREAM_HEADERS,
            **ICY_HEADERS,
            "contentFeatures.dlna.org": "DLNA.ORG_OP=01;DLNA.ORG_FLAGS=01700000000000000000000000000000",  # noqa: E501
            "Accept-Ranges": "none",
            "Content-Type": get_mime_type(output_format.output_format_str),
        }

        resp = web.StreamResponse(status=200, reason="OK", headers=headers)
        if player.requires_content_length:
            # just set an insane high content length to make sure the player keeps playing
            resp.content_length = calculate_content_length(output_format, 12 * 3600)

        await resp.prepare(request)

        # return early if this is not a GET request
        if request.method != "GET":
            return resp

        self._update_audio_processing_context(
            queue=queue,
            queue_item=start_queue_item,
            pcm_format=flow_pcm_format,
            overlay_enabled=mix_overlay,
            session_id=session_id,
        )

        # all checks passed, start streaming!
        # this final ffmpeg process in the chain will convert the raw, lossless PCM audio into
        # the desired output format for the player including any player specific filter params
        # such as channels mixing, DSP, resampling and, only if needed, encoding to lossy formats
        self.logger.debug("Start serving Queue flow audio stream for %s", queue.display_name)

        flow_stream = self.audio.get_queue_flow_stream(
            queue=queue,
            start_queue_item=start_queue_item,
            pcm_format=flow_pcm_format,
            session_id=session_id,
            consumer_connected=lambda: request.transport is not None,
        )
        if mix_overlay:
            flow_stream = self.audio.get_overlay_mixed_stream(queue, flow_stream, flow_pcm_format)
        audio_bytes = self._player_encode(
            flow_stream,
            player,
            flow_pcm_format,
            output_format,
            queue_id=queue_id,
            session_id=session_id,
            # we need to slowly feed the music to avoid the player stopping and later
            # restarting (or completely failing) the audio stream by keeping the buffer short.
            # this is reported to be an issue especially with Chromecast players.
            # see for example: https://github.com/music-assistant/support/issues/3717
            # allow buffer ahead of 6 seconds and read rest in realtime
            extra_input_args=["-readrate", "1.0", "-readrate_initial_burst", "6"],
            chunk_size=icy_meta_interval if enable_icy else calculate_content_length(output_format),
        ):
            try:
                await resp.write(chunk)
            except BrokenPipeError, ConnectionResetError, ConnectionError:
                # race condition
                break

                    if not enable_icy:
                        continue

            # if icy metadata is enabled, send the icy metadata after the chunk
            if (
                # use current item here and not buffered item, otherwise
                # the icy metadata will be too much ahead
                (current_item := queue.current_item)
                and current_item.streamdetails
                and current_item.streamdetails.stream_title
            ):
                try:
                    await resp.write(chunk)
                except BrokenPipeError, ConnectionResetError, ConnectionError:
                    # race condition
                    break

                if not enable_icy:
                    continue

                # if icy metadata is enabled, send the icy metadata after the chunk
                if (
                    # use current item here and not buffered item, otherwise
                    # the icy metadata will be too much ahead
                    (current_item := queue.current_item)
                    and current_item.streamdetails
                    and current_item.streamdetails.stream_title
                ):
                    title = current_item.streamdetails.stream_title
                elif queue and current_item and current_item.name:
                    title = current_item.name
                else:
                    title = "Music Assistant"
                metadata = f"StreamTitle='{title}';".encode()
                if icy_preference == "full" and current_item and current_item.image:
                    metadata += f"StreamURL='{current_item.image.path}'".encode()
                while len(metadata) % 16 != 0:
                    metadata += b"\x00"
                length = len(metadata)
                length_b = chr(int(length / 16)).encode()
                await resp.write(length_b + metadata)
        finally:
            self._active_output_streams -= 1
            if entries := self._open_item_streams.get(queue_id):
                with suppress(ValueError):
                    entries.remove(stream_entry)
                if not entries:
                    del self._open_item_streams[queue_id]

        return resp

    @_log_not_found
    async def serve_announcement_stream(self, request: web.Request) -> web.StreamResponse:
        """Stream announcement audio to a player."""
        self._log_request(request)
        # what a stream request asks of a provider is playback
        set_request_priority(RequestPriority.HIGH)
        player_id = request.match_info["player_id"]
        if not (player := self.mass.players.get_output_protocol(player_id)):
            raise web.HTTPNotFound(reason=f"Unknown Player: {player_id}")
        if not (announce_data := self.announcement_renderer.get_for_player(player_id)):
            raise web.HTTPNotFound(reason=f"No pending announcements for Player: {player_id}")

        # work out output format/details
        fmt = request.match_info["fmt"]
        audio_format = AudioFormat(content_type=ContentType.try_parse(fmt))

        fixed_content_length = self._announcement_requires_content_length(player_id, announce_data)

        # return early if this is not a GET request:
        # players often probe the url with a HEAD request before fetching it and
        # rendering the announcement for such a probe would run the entire (costly)
        # TTS/ffmpeg chain twice for a single announcement.
        if request.method != "GET":
            resp = web.StreamResponse(status=200, reason="OK", headers=DEFAULT_STREAM_HEADERS)
            resp.content_type = get_mime_type(audio_format.output_format_str)
            await resp.prepare(request)
            return resp

        if fixed_content_length:
            # given the fact that an announcement is just a short audio clip,
            # just send it over completely at once so we have a fixed content length
            data = bytearray()
            announcement_stream = self.get_announcement_stream(announce_data, audio_format)
            # aclosing guarantees the stream (and thus the ffmpeg process chain behind
            # it) is torn down immediately when the request is cancelled, instead of
            # lingering until garbage collection finalizes the abandoned generator.
            async with aclosing(announcement_stream):
                async for chunk in announcement_stream:
                    data += chunk
            return web.Response(
                body=bytes(data),
                content_type=get_mime_type(audio_format.output_format_str),
                headers=DEFAULT_STREAM_HEADERS,
            )

        resp = web.StreamResponse(status=200, reason="OK", headers=DEFAULT_STREAM_HEADERS)
        resp.content_type = get_mime_type(audio_format.output_format_str)
        await resp.prepare(request)

        # all checks passed, start streaming!
        self.logger.debug(
            "Start serving audio stream for Announcement %s to %s",
            announce_data["announcement_url"],
            player.display_name,
        )
        async for chunk in self.get_announcement_stream(
            announcement_url=announce_data["announcement_url"],
            output_format=audio_format,
            pre_announce=announce_data["pre_announce"],
            pre_announce_url=announce_data["pre_announce_url"],
        ):
            try:
                await resp.write(chunk)
            except BrokenPipeError, ConnectionResetError:
                break

        self.logger.debug(
            "Finished serving audio stream for Announcement %s to %s",
            announce_data["announcement_url"],
            player.display_name,
        )

        return resp

    async def serve_plugin_source_stream(self, request: web.Request) -> web.StreamResponse:
        """Stream PluginSource audio to a player."""
        self._log_request(request)
        plugin_source_id = request.match_info["plugin_source"]
        provider = cast("PluginProvider", self.mass.get_provider(plugin_source_id))
        if not provider:
            raise ProviderUnavailableError(f"Unknown PluginSource: {plugin_source_id}")
        # work out output format/details
        player_id = request.match_info["player_id"]
        player = self.mass.players.get_player(player_id)
        if not player:
            raise web.HTTPNotFound(reason=f"Unknown Player: {player_id}")
        plugin_source = provider.get_source()
        output_format = await self.audio.get_output_format(
            output_format_str=request.match_info["fmt"],
            player=player,
            content_sample_rate=plugin_source.audio_format.sample_rate,
            content_bit_depth=plugin_source.audio_format.bit_depth,
        )
        headers = {
            **DEFAULT_STREAM_HEADERS,
            "contentFeatures.dlna.org": "DLNA.ORG_OP=01;DLNA.ORG_FLAGS=01700000000000000000000000000000",  # noqa: E501
            "icy-name": plugin_source.name,
            "Accept-Ranges": "none",
            "Content-Type": get_mime_type(output_format.output_format_str),
        }

        resp = web.StreamResponse(status=200, reason="OK", headers=headers)
        resp.content_type = get_mime_type(output_format.output_format_str)
        http_profile = await self.mass.config.get_player_config_value(
            player_id, CONF_HTTP_PROFILE, default="default", return_type=str
        )
        if http_profile == "forced_content_length":
            # just set an insanely high content length to make sure the player keeps playing
            resp.content_length = calculate_content_length(output_format, 12 * 3600)
        elif http_profile == "chunked":
            resp.enable_chunked_encoding()

        await resp.prepare(request)

        # return early if this is not a GET request
        if request.method != "GET":
            return resp

        # all checks passed, start streaming!
        if not plugin_source.audio_format:
            raise InvalidDataError(f"No audio format for plugin source {plugin_source_id}")
        async for chunk in self.get_plugin_source_stream(
            plugin_source_id=plugin_source_id,
            output_format=output_format,
            player_id=player_id,
            player_filter_params=self.audio.get_player_filter_params(
                player_id, plugin_source.audio_format, output_format
            ),
        ):
            try:
                await resp.write(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionError):
                break
        return resp

    def get_command_url(self, player_or_queue_id: str, command: str) -> str:
        """Get the url for the special command stream."""
        return f"{self.base_url}/command/{player_or_queue_id}/{command}.mp3"

    def get_announcement_url(
        self,
        player_id: str,
        content_type: ContentType = ContentType.MP3,
    ) -> str:
        """
        Get the url that serves the announcement registered for the given player.

        :param player_id: The player the announcement is played on.
        :param content_type: The format to serve the announcement in.
        """
        # use stream server to host announcement on local network
        # this ensures playback on all players, including ones that do not
        # like https hosts and it also offers the pre-announce 'bell'
        return f"{self.base_url}/announcement/{player_id}.{content_type.value}"

    def get_stream(
        self,
        media: PlayerMedia,
        pcm_format: AudioFormat,
        player_id: str | None = None,
    ) -> AsyncGenerator[bytes]:
        """
        Get a stream of the given media as raw PCM audio.

        This is used as helper for player providers that can consume the raw PCM
        audio stream directly (e.g. AirPlay) and not rely on HTTP transport.

        :param media: The PlayerMedia to stream.
        :param pcm_format: The desired output PCM format.
        :param player_id: The player (protocol) that plays the stream. Its playback method
            setting decides whether a queue plays as one continuous (flow) stream, and it sets
            the crossfade and processing of the stream.
        :raises AudioError: If the media is a live source session that is no longer the one
            playing.
        """
        # select audio source
        if media.media_type == MediaType.ANNOUNCEMENT:
            # special case: stream announcement
            assert media.custom_data
            return self.get_announcement_stream(
                media.custom_data["announcement_url"],
                output_format=pcm_format,
                pre_announce=media.custom_data["pre_announce"],
                pre_announce_url=media.custom_data["pre_announce_url"],
            )
        if media.media_type == MediaType.PLUGIN_SOURCE:
            # special case: plugin source stream
            assert media.custom_data
            return self.get_plugin_source_stream(
                plugin_source_id=media.custom_data["source_id"],
                output_format=pcm_format,
                # need to pass player_id from the PlayerMedia object
                # because this could have been a group
                player_id=media.custom_data["player_id"],
            )
        if (
            media.source_id
            and (source_player := self.mass.players.get_player(media.source_id))
            and (source_protocol := source_player.own_protocol) is not None
            and (shared_stream := source_protocol.get_shared_stream(media, pcm_format))
        ):
            # special case: a member of a group that renders one stream for all its
            # members fetches that stream, which the protocol of the group tells apart
            # from the group fetching the stream of its own queue
            return shared_stream
        if session := self._get_live_audio_source_session(media):
            return self._get_audio_source_session_stream(
                session, pcm_format, player_id or session.player_id
            )
        if media.source_id and media.queue_item_id:
            # Queue stream request - flow mode follows the playback method setting
            # of the protocol
            protocol_player = (
                self.mass.players.get_output_protocol(player_id) if player_id else None
            )
            queue_id = media.source_id
            queue = self.mass.player_queues.get(queue_id)
            queue_session_id = media.queue_session_id
            crossfade_needs_flow_mode = (
                # if the player(queue) has crossfade enabled but the player(protocol)
                # does not support gapless playback, we need to enforce flow mode
                queue_id
                and (queue_player := self.mass.players.get_player(queue_id))
                and queue_player.config.get_value(CONF_SMART_FADES_MODE) != SmartFadesMode.DISABLED
                and protocol_player
                and not protocol_player.supports_feature(PlayerFeature.GAPLESS_PLAYBACK)
            )
            # the audio overlay is mixed into the queue's continuous (flow) stream;
            # per-item requests would restart the overlay at every track boundary
            overlay_needs_flow_mode = queue is not None and overlay_active(queue)
            flow_mode = (
                force_flow_mode
                or (protocol_player is not None and protocol_player.flow_mode)
                or crossfade_needs_flow_mode
                or overlay_needs_flow_mode
                or self._needs_flow_mode(queue_id, protocol_player)
            )
            if media.media_type == MediaType.RADIO:
                # flow_mode for radio is pointless
                flow_mode = False
            if flow_mode:
                # flow stream request
                assert queue
                start_queue_item = self._get_flow_start_item(queue, media.queue_item_id)
                assert start_queue_item
                flow_stream = self.audio.get_queue_flow_stream(
                    queue=queue,
                    start_queue_item=start_queue_item,
                    pcm_format=pcm_format,
                    protocol_player=protocol_player,
                )
                self._update_audio_processing_context(
                    queue=queue,
                    queue_item=start_queue_item,
                    pcm_format=pcm_format,
                    overlay_enabled=mix_overlay,
                    session_id=queue_session_id,
                )
                flow_stream = self.audio.get_queue_flow_stream(
                    queue=queue,
                    start_queue_item=start_queue_item,
                    pcm_format=pcm_format,
                    session_id=queue_session_id,
                )
                if mix_overlay:
                    flow_stream = self.audio.get_overlay_mixed_stream(
                        queue, flow_stream, pcm_format
                    )
                return self._count_as_output_stream(flow_stream)
            # single item stream (e.g. radio or non-flow mode)
            queue_item = self.mass.player_queues.get_item(media.source_id, media.queue_item_id)
            assert queue_item
            return self.audio.get_queue_item_stream(
                queue_item=queue_item,
                pcm_format=pcm_format,
                seek_position=(
                    int(queue_item.streamdetails.seek_position) if queue_item.streamdetails else 0
                ),
                playback_speed=cast(
                    "float", queue_item.extra_attributes.get("playback_speed", 1.0)
                ),
                session_id=queue_session_id,
            )
        # assume url or some other direct path
        # NOTE: this will fail if its an uri not playable by ffmpeg
        return get_ffmpeg_stream(
            audio_input=media.uri,
            input_format=AudioFormat(content_type=ContentType.try_parse(media.uri)),
            output_format=pcm_format,
        )

    async def open_audio_source_stream(
        self, media: PlayerMedia, consumer_player_id: str
    ) -> AudioSourceStream | None:
        """
        Select the live source ``media`` plays, so a raw PCM consumer can pick its format.

        The caller streams the result, or releases it with ``aclose`` when it does not.

        :param media: The media about to be played.
        :param consumer_player_id: The id of the output protocol that will consume the stream.
        :return: None when ``media`` is not a live source playing on a player.
        :raises AudioSourceRefusedError: When the plugin of the source refuses this consumer.
        """
        if not (session := self._get_live_audio_source_session(media)):
            return None
        return await self._open_audio_source_stream(session, consumer_player_id)

    async def get_preview_stream(
        self,
        provider_instance_id_or_domain: str,
        item_id: str,
        media_type: MediaType = MediaType.TRACK,
    ) -> AsyncGenerator[bytes]:
        """Create a 30 seconds preview audioclip for the given media item."""
        if not (music_prov := self.mass.get_provider(provider_instance_id_or_domain)):
            raise ProviderUnavailableError
        if TYPE_CHECKING:
            assert isinstance(music_prov, MusicProvider)

        if not await music_prov.get_item(media_type, item_id):
            msg = f"Item {item_id} not found in provider {provider_instance_id_or_domain}"
            raise InvalidDataError(msg)

        with request_priority(RequestPriority.HIGH):
            streamdetails = await music_prov.get_stream_details(item_id, media_type)
        pcm_format = AudioFormat(
            content_type=ContentType.from_bit_depth(streamdetails.audio_format.bit_depth),
            sample_rate=streamdetails.audio_format.sample_rate,
            bit_depth=pcm_container_bit_depth(streamdetails.audio_format.bit_depth),
            channels=streamdetails.audio_format.channels,
        )
        async for chunk in get_ffmpeg_stream(
            audio_input=self.audio.get_media_stream(
                streamdetails=streamdetails, pcm_format=pcm_format
            ),
            input_format=pcm_format,
            output_format=AudioFormat(content_type=ContentType.AAC),
            extra_input_args=["-t", "30"],
        ):
            yield chunk

    async def get_announcement_stream(
        self, announce_data: AnnounceData, output_format: AudioFormat
    ) -> AsyncGenerator[bytes]:
        """
        Get the audio of an announcement (pre-announce chime + announcement).

        Any number of consumers may stream the same announcement at once; its source is
        fetched and decoded only once. The audio stays available while the stream is
        held open.

        async def fetch_announcement() -> None:
            fmt = announcement_url.rsplit(".")[-1]
            try:
                async for chunk in get_ffmpeg_stream(
                    audio_input=announcement_url,
                    input_format=AudioFormat(content_type=ContentType.try_parse(fmt)),
                    output_format=pcm_format,
                    chunk_size=calculate_content_length(pcm_format, 1),
                ):
                    await announcement_data.put(chunk)
            except AudioError as err:
                self.logger.warning(
                    "Failed to fetch announcement audio from %s: %s", announcement_url, err
                )
            finally:
                await announcement_data.put(None)  # always signal end of stream

        self.mass.create_task(fetch_announcement())

        async def _announcement_stream() -> AsyncGenerator[bytes]:
            """Generate the PCM audio stream for the announcement + optional pre-announce."""
            if pre_announce:
                async for chunk in get_ffmpeg_stream(
                    audio_input=pre_announce_url,
                    input_format=AudioFormat(content_type=ContentType.try_parse(pre_announce_url)),
                    output_format=pcm_format,
                    chunk_size=calculate_content_length(pcm_format, 1),
                ):
                    yield chunk
        finally:
            await self.announcement_renderer.release(render)

    async def get_announcement_duration(
        self, announcement: PlayerMedia, timeout: float = DEFAULT_RENDER_TIMEOUT
    ) -> float | None:
        """
        Get the exact duration (in seconds) of an announcement, once it finished rendering.

        Waits for the audio to be rendered in full, so call this while the announcement
        plays rather than before handing it to a player. Returns None when the length can
        not be determined, e.g. the announcement is no longer playing or its source did
        not deliver in time.

        :param announcement: The announcement to return the duration for.
        :param timeout: Maximum time to wait for the audio to finish rendering.
        """
        if announcement.duration:
            return announcement.duration
        if not announcement.custom_data:
            return None
        render = self.announcement_renderer.get(cast("AnnounceData", announcement.custom_data))
        if render is None:
            return None
        duration = await render.wait_finished(timeout)
        return ceil(duration) if duration else None

    async def get_plugin_source_stream(
        self,
        plugin_source_id: str,
        output_format: AudioFormat,
        player_id: str,
        player_filter_params: list[str] | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Get the special plugin source stream."""
        plugin_prov = cast("PluginProvider", self.mass.get_provider(plugin_source_id))
        if not plugin_prov:
            raise ProviderUnavailableError(f"Unknown PluginSource: {plugin_source_id}")

        plugin_source = plugin_prov.get_source()
        self.logger.debug(
            "Start streaming PluginSource %s to %s using output format %s",
            plugin_source_id,
            player_id,
            output_format,
        )
        # this should already be set by the player controller, but just to be sure
        plugin_source.in_use_by = player_id

        try:
            async for chunk in get_ffmpeg_stream(
                audio_input=cast(
                    "str | AsyncGenerator[bytes, None]",
                    plugin_prov.get_audio_stream(player_id)
                    if plugin_source.stream_type == StreamType.CUSTOM
                    else plugin_source.path,
                ),
                input_format=plugin_source.audio_format,
                output_format=output_format,
                filter_params=player_filter_params,
                extra_input_args=["-y", "-re"],
            ):
                if plugin_source.in_use_by != player_id:
                    # another player took over or the stream ended, stop streaming
                    break
                yield chunk
        finally:
            self.logger.debug(
                "Finished streaming PluginSource %s to %s", plugin_source_id, player_id
            )
            await asyncio.sleep(1)  # prevent race conditions when selecting source
            if plugin_source.in_use_by == player_id:
                # release control
                plugin_source.in_use_by = None

    async def _count_as_output_stream(self, inner: AsyncGenerator[bytes]) -> AsyncGenerator[bytes]:
        """
        Forward a queue stream while it counts towards the active-output-stream gauge.

        Direct-PCM consumers (AirPlay, Snapcast, Sendspin, Squeezelite, UGP, ...) call
        ``get_stream`` instead of going through the HTTP route, so without this they never
        register as playing and audio analysis keeps its idle CPU budget while they stream.

        :param inner: The queue (flow or single item) stream to forward.
        """
        self._active_output_streams += 1
        try:
            # aclosing guarantees the generator (and thus the ffmpeg process chain behind
            # it) is torn down when the consumer stops iterating; an async for does not
            # close its iterator on its own.
            async with aclosing(inner):
                async for chunk in inner:
                    yield chunk
        finally:
            self._active_output_streams -= 1

    async def _follow_single_item_stream(
        self,
        inner: AsyncGenerator[bytes],
        queue_item: QueueItem,
        session_id: str | None,
        *,
        loads_next: bool,
        faded_in: bool,
    ) -> AsyncGenerator[bytes]:
        """
        Forward a single-item stream, reporting its first chunk to the queue.

        :param inner: The queue item stream to forward.
        :param queue_item: The queue item the stream carries.
        :param session_id: The queue session the stream was requested for, if the request named
            one; a stream left over from a superseded load records nothing. The stream ends once
            its session is no longer current.
        :param loads_next: Report the item as loaded in the player's buffer, so the queue hands
            the player the item after it.
        :param faded_in: The item before mixed a fade into this item.
        """
        queue_data = self.mass.player_queues.queue_data_or_none(queue_item.queue_id)
        served = False
        async with aclosing(inner):
            async for chunk in inner:
                if (
                    session_id is not None
                    and queue_data is not None
                    and queue_data.session_id != session_id
                ):
                    self.logger.debug(
                        "Ending stream for %s: session %s is no longer current",
                        queue_item.name,
                        session_id,
                    )
                    break
                if not served:
                    served = True
                    if queue_data is not None:
                        if loads_next:
                            self.mass.player_queues.track_loaded_in_buffer(
                                queue_item.queue_id, queue_item.queue_item_id, faded_in=faded_in
                            )
                        else:
                            self.mass.player_queues.mark_item_served(
                                queue_item.queue_id, queue_item.queue_item_id
                            )
                yield chunk
            else:
                if (
                    served
                    and session_id is not None
                    and not (queue_item.streamdetails and queue_item.streamdetails.stream_error)
                ):
                    self._mark_served_to_end(
                        queue_item.queue_id, session_id, queue_item.queue_item_id
                    )

    async def _serve_file(
        self,
        request: web.Request,
        queue: PlayerQueue,
        queue_item: QueueItem,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        headers: dict[str, str],
        mix_mode: CrossfadeMode | None,
        standard_crossfade_duration: int,
    ) -> web.StreamResponse:
        """
        Answer a request for a queue item that is served as a file.

        :param request: The request of the player.
        :param queue: The queue the item plays on.
        :param queue_item: The queue item, with its stream details resolved.
        :param player: The protocol that renders the file for the player that fetches it.
        :param pcm_format: PCM format a new file reads its audio in.
        :param output_format: Format of a new file.
        :param headers: The headers of a stream response for this item.
        :param mix_mode: How the stream of a new file mixes its end into the next item, or
            None for a stream that is only the track; DISABLED only plays the fade the
            item before mixed into this one.
        :param standard_crossfade_duration: Configured standard crossfade duration.
        """
        assert queue_item.streamdetails is not None
        session_id = request.match_info["session_id"]
        # kept under the id the url names: the protocol that renders it can change in between
        url_player_id = request.match_info["player_id"]
        key = _file_key(request, queue_item)
        file = self._file_streams.get(url_player_id, key)
        if file is not None and file.output_format.content_type != output_format.content_type:
            # a url names the codec of its file: the item was fetched in another one before,
            # by a url that was made for another item at its position or before it was loaded
            file.close()
            file = None
        requested_again = file is not None
        if file is None:
            frames, mix = self._declared_length(
                request,
                queue_item,
                player,
                pcm_format,
                output_format,
                mix_mode,
                standard_crossfade_duration,
            )
            profile = pacing_profile(queue_item.media_type, queue_item.streamdetails.is_realtime)
            file = FileStream(pcm_format, output_format, frames, FILE_HEAD_START[profile])
            file.mix = mix
            self._file_streams.add(url_player_id, key, file)
        if file.mix is not None and (max_size := file.mix.max_size) is not None:
            # what the mixes left of the track is known before a request reaches its end
            file.end_at(file.offset_of(max_size))

        headers = {
            **headers,
            "Accept-Ranges": "bytes",
            "contentFeatures.dlna.org": DLNA_CONTENT_FEATURES_FILE,
        }
        range_header = request.headers.get("Range")
        size = file.size_for(range_header)
        part = parse_range(range_header, size)
        if part is None:
            part = range(size)
            resp = web.StreamResponse(status=200, reason="OK", headers=headers)
        elif part:
            headers["Content-Range"] = f"bytes {part.start}-{part.stop - 1}/{size}"
            resp = web.StreamResponse(status=206, headers=headers)
        else:
            raise web.HTTPRequestRangeNotSatisfiable(headers={"Content-Range": f"bytes */{size}"})
        resp.content_length = len(part)
        await resp.prepare(request)
        if request.method != "GET":
            return resp
        if (
            requested_again
            and queue.current_item is not None
            and queue.current_item.queue_item_id == queue_item.queue_item_id
        ):
            # a player fetches the next track ahead, which is no resume or seek
            self.mass.loop.call_soon(player.on_file_requested_again)

        self._update_audio_processing_context(
            queue=queue,
            queue_item=queue_item,
            pcm_format=file.pcm_format,
            overlay_enabled=False,
            session_id=session_id,
        )
        if await self._send_file_part(request, resp, file, part, queue_item, player) < part.stop:
            # the body stops short of the announced content length, and aiohttp relays
            # the 'Connection: close' we advertise without applying it - so the player
            # waits out a stream that already ended
            resp.force_close()
        return resp

    async def _send_file_part(
        self,
        request: web.Request,
        resp: web.StreamResponse,
        file: FileStream,
        part: range,
        queue_item: QueueItem,
        player: PlayerProtocol,
    ) -> int:
        """
        Send a part of a file to a player: its start from memory, the rest from an encode.

        :param request: The request of the player.
        :param resp: The prepared response to that request.
        :param file: The file.
        :param part: The bytes of the file the player asks for.
        :param queue_item: The queue item the file carries.
        :param player: The player that fetches the file.
        :return: The offset in the file up to where the part was sent.
        """
        assert queue_item.streamdetails is not None
        session_id = request.match_info["session_id"]
        pq_data = self.mass.player_queues.queue_data(queue_item.queue_id)
        address = request.remote
        offset = part.start
        if memory := file.head(part):
            try:
                await resp.write(memory)
            except ConnectionError:
                return offset
            offset += len(memory)
            if offset == part.stop:
                return offset
            if part.start == 0 and file.has_audio_in_memory:
                # a player asks for the start of a file again before it resumes or seeks,
                # and leaves that request for the part it really wants. An encode is only
                # worth starting for a player that stays and reads on
                running = file.readers.get(address)
                if await player_hangs_up(request) or file.readers.get(address) not in (
                    running,
                    None,
                ):
                    return offset

        file.add_reader(request, offset)
        self.logger.debug(
            "Serving %s as a file to %s from byte %s of %s",
            queue_item.name,
            player.display_name,
            offset,
            file.size,
        )
        stream_failure: AudioError | None = None
        loaded = False
        self._active_output_streams += 1
        try:
            async with aclosing(
                self._encode_file(request, file, queue_item, player, offset)
            ) as audio_bytes:
                async for chunk in audio_bytes:
                    if pq_data.session_id != session_id:
                        self.logger.debug(
                            "Ending stream for %s: session %s is no longer current",
                            queue_item.name,
                            session_id,
                        )
                        break
                    # more audio than the file declared is cut off
                    data = chunk[: part.stop - offset]
                    if file.readers.get(address) is request and is_connected(request):
                        # audio handed to a connection that is still open may reach the
                        # player, also when the write fails
                        file.mark_sent(range(offset, offset + len(data)))
                    try:
                        await resp.write(data)
                    except ConnectionError:
                        # a player that pauses or seeks hangs up, and asks for the rest later
                        break
                    file.keep(offset, data)
                    offset += len(data)
                    if not loaded:
                        loaded = True
                        # inform the queue that the track is now loaded in the buffer
                        # so for example the next track can be enqueued. Told for every
                        # part that is encoded: a player that seeks, or that plays the
                        # track again, needs its next track handed over again
                        self.mass.player_queues.track_loaded_in_buffer(
                            queue_item.queue_id, queue_item.queue_item_id
                        )
                    if offset == part.stop:
                        break
        except AudioError as err:
            stream_failure = err
        finally:
            self._active_output_streams -= 1
            file.remove_reader(request)
        if stream_failure is not None or queue_item.streamdetails.stream_error:
            self.logger.error(
                "Error streaming QueueItem %s (%s) to %s: %s",
                queue_item.name,
                queue_item.uri,
                player.display_name,
                _root_cause(stream_failure) if stream_failure else "see the preceding log",
            )
        elif offset >= file.size:
            # the audio ran up to the end of the file, its real size once it ended short
            self._mark_served_to_end(queue_item.queue_id, session_id, queue_item.queue_item_id)
            self._log_cut_off(queue_item, file)
        return offset

    async def _encode_file(
        self,
        request: web.Request,
        file: FileStream,
        queue_item: QueueItem,
        player: PlayerProtocol,
        offset: int,
    ) -> AsyncGenerator[bytes]:
        """
        Encode a file from an offset to the end of its audio.

        Audio that ends before the declared size of the file sets its real size. For a
        player that needs its files complete it is followed by silence up to that size,
        unless more is missing than a file is filled up with.

        :param request: The request the encode runs for.
        :param file: The file to encode.
        :param queue_item: The queue item the file carries.
        :param player: The player that fetches the file.
        :param offset: Offset in the file of the first byte to deliver, past the header.
        """
        assert queue_item.streamdetails is not None
        if file.audio_end is not None and offset >= file.audio_end:
            # the audio ended before this part: there is none to read and encode
            for chunk in file.silence(offset):
                yield chunk
            return
        session_id = request.match_info["session_id"]
        start_ms, run_in = file.encode_start(offset)
        audio_input = self._part_audio_input(
            file, queue_item, session_id, start_ms, lambda: is_connected(request)
        )
        # the audio that is dropped comes on top of the burst, so it costs the player none
        burst = file.burst(offset) + run_in / file.byte_rate
        position = offset - run_in
        async with aclosing(
            self._player_encode(
                audio_input,
                player,
                file.pcm_format,
                file.output_format,
                queue_id=queue_item.queue_id,
                session_id=session_id,
                queue_item_id=queue_item.queue_item_id,
                pacing_args=output_pacing_args(burst=burst),
                encode_format=file.encode_format,
                encoder_args=file.encoder_args,
            )
        ) as encoded:
            async for chunk in encoded:
                position += len(chunk)
                if position > offset:
                    yield chunk[offset - position :]
                    offset = position
        # an encode also ends when its audio is taken away or its player has gone, so only
        # a source that was read out for a player that stayed tells where the file ends
        read_out = _source_read_out(queue_item, file.mix)
        if is_connected(request) and read_out and position < file.size:
            # a mix ends its file on purpose: the end of the track is in the next file
            fill = (
                file.mix is None
                and player.requires_complete_files
                and file.size - position <= MAX_FILL_SECONDS * file.byte_rate
            )
            self.logger.debug(
                "%s ends at byte %s of the %s its file declared%s",
                queue_item.name,
                position,
                file.size,
                ", the rest is silence" if fill else "",
            )
            if not fill:
                file.end_at(position)
                return
            file.audio_end = position
            for chunk in file.silence(offset):
                yield chunk

    def _log_cut_off(self, queue_item: QueueItem, file: FileStream) -> None:
        """
        Log how much more audio a queue item has than the file that was served to its end.

        :param queue_item: The queue item the file carries.
        :param file: The file.
        """
        assert queue_item.streamdetails is not None
        buffer = queue_item.streamdetails.buffer
        # a mix ends its file on purpose: the end of the track is in the next file
        if buffer is None or file.mix is not None:
            return
        # the audio that is decoded is all of the item once its source is read out
        decoded = buffer.first_buffered_chunk + buffer.duration_available
        declared = int(queue_item.streamdetails.seek_position) + file.seconds
        if (cut_off := round(decoded - declared, 3)) > 0:
            self.logger.debug(
                "%s has %s%s seconds more audio than its file declared, which is cut off",
                queue_item.name,
                "" if buffer.eof and not buffer.has_error else "at least ",
                cut_off,
            )

    def _declared_length(
        self,
        request: web.Request,
        queue_item: QueueItem,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        mix_mode: CrossfadeMode | None,
        standard_crossfade_duration: int,
    ) -> tuple[int, MixedTrack | None]:
        """
        Return the length a file or HLS stream of a queue item declares, and what it is cut from.

        :param request: The request the file or HLS stream is made for.
        :param queue_item: The queue item, with its stream details resolved.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param pcm_format: PCM format the audio is read in.
        :param output_format: Format of the file or HLS stream.
        :param mix_mode: How the stream mixes its end into the next item, or None for a
            stream that is only the track; DISABLED only plays the fade the item before
            mixed into this one.
        :param standard_crossfade_duration: Configured standard crossfade duration.
        :return: The declared length in frames, and the stream of the track with its mixes
            for a track that is mixed with its neighbours.
        """
        assert queue_item.streamdetails is not None
        start_position = int(queue_item.streamdetails.seek_position)
        frames = declared_frames(queue_item, output_format.sample_rate)
        end_ms = start_position * 1000 + -(-frames * 1000 // output_format.sample_rate)
        # what a mix is made from at most; a declared length can be a second too long
        tail_ms = end_ms - (standard_crossfade_duration + 1) * 1000
        if mix_mode == CrossfadeMode.SMART_CROSSFADE:
            tail_ms = end_ms - (SMART_CROSSFADE_DURATION + 1) * 1000
            frames += SMART_FADE_STRETCH * output_format.sample_rate
            end_ms += SMART_FADE_STRETCH * 1000
        if mix_mode is None:
            return frames, None
        session_id = request.match_info["session_id"]
        mix = MixedTrack(
            pcm_format,
            end_ms,
            tail_ms,
            partial(
                self.audio.get_queue_item_stream_with_smartfade,
                player=player,
                queue_item=queue_item,
                pcm_format=pcm_format,
                crossfade_mode=mix_mode,
                standard_crossfade_duration=standard_crossfade_duration,
                session_id=session_id,
                player_id=request.match_info["player_id"],
            ),
            partial(
                self.audio.get_queue_item_stream,
                queue_item=queue_item,
                pcm_format=pcm_format,
                session_id=session_id,
            ),
        )
        return frames, mix

    async def _serve_hls(
        self,
        request: web.Request,
        queue: PlayerQueue,
        queue_item: QueueItem,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        crossfade_mode: CrossfadeMode,
        fade_in_pending: bool,
        mix_overlay: bool,
        standard_crossfade_duration: int,
    ) -> web.StreamResponse:
        """
        Answer a request for the playlist, the init segment or a segment of an HLS stream.

        An item that goes out with its length (see `item_delivery`) is a VOD stream, any
        other a live one.

        :param request: The request of the player.
        :param queue: The queue the item plays on.
        :param queue_item: The queue item, with its stream details resolved.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param pcm_format: PCM format a new HLS stream reads its audio in.
        :param output_format: Format of a new HLS stream.
        :param crossfade_mode: How a new HLS stream mixes its end into the next item.
        :param fade_in_pending: Whether the item before mixed a fade into this one.
        :param mix_overlay: Whether an overlay is mixed into a new live HLS stream.
        :param standard_crossfade_duration: Configured standard crossfade duration.
        """
        assert queue_item.streamdetails is not None
        if output_format.content_type not in HLS_CODECS:
            # a url that names a queue position is answered with what the queue holds there
            raise web.HTTPNotFound(reason=f"{queue_item.name} can not be served as HLS")
        delivery = self.item_delivery(
            player,
            queue_item,
            output_format.content_type,
            requested_format=output_format,
            settles=request.method == "GET",
        )
        if delivery != Delivery.HLS:
            return await self._serve_live_item(
                request,
                queue,
                queue_item,
                player,
                pcm_format,
                output_format,
                crossfade_mode,
                fade_in_pending,
                mix_overlay,
                standard_crossfade_duration,
            )
        # kept under the id the url names: the protocol that renders it can change in between
        url_player_id = request.match_info["player_id"]
        key = _file_key(request, queue_item)
        if (hls := self._hls_streams.get(url_player_id, key)) is None:
            frames, mix = self._declared_length(
                request,
                queue_item,
                player,
                pcm_format,
                output_format,
                crossfade_mode
                if crossfade_mode != CrossfadeMode.DISABLED or fade_in_pending
                else None,
                standard_crossfade_duration,
            )
            profile = pacing_profile(queue_item.media_type, queue_item.streamdetails.is_realtime)
            hls = HlsStream(
                pcm_format,
                output_format,
                frames,
                FILE_HEAD_START[profile],
                lambda: _source_read_out(queue_item, mix),
                realtime=profile == PacingProfile.REALTIME,
            )
            hls.mix = mix
            self._hls_streams.add(url_player_id, key, hls)
        part = request.match_info["hls_part"]
        headers = {
            **_HLS_HEADERS,
            "Content-Type": get_mime_type("mp4"),
            "icy-name": sanitize_http_header_value(queue_item.name),
        }
        if part == PLAYLIST_NAME:
            headers["Content-Type"] = get_mime_type("m3u8")
            body = hls.playlist().encode()
        elif part == INIT_SEGMENT_NAME:
            body = await hls.init_segment()
        elif request.method != "GET":
            # a probe of a segment gets no audio
            resp = web.StreamResponse(headers=headers)
            await resp.prepare(request)
            return resp
        else:
            body = await self._hls_segment(
                request, hls, queue, queue_item, player, int(part.removesuffix(SEGMENT_SUFFIX))
            )
        return web.Response(body=body, headers=headers)

    async def _hls_segment(
        self,
        request: web.Request,
        hls: HlsStream,
        queue: PlayerQueue,
        queue_item: QueueItem,
        player: PlayerProtocol,
        index: int,
    ) -> bytes:
        """
        Return a segment of an HLS stream for a request, once its pacing lets it go.

        :param request: The request of the player.
        :param hls: The HLS stream.
        :param queue: The queue the item plays on.
        :param queue_item: The queue item the stream carries.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param index: Number of the segment, 0 for the first.
        :raises web.HTTPNotFound: If the stream has no such segment, or no audio for it.
        """
        assert queue_item.streamdetails is not None
        if index >= hls.segment_count:
            raise web.HTTPNotFound(reason=f"{queue_item.name} has no segment {index}")
        session_id = request.match_info["session_id"]
        self._update_audio_processing_context(
            queue=queue,
            queue_item=queue_item,
            pcm_format=hls.pcm_format,
            overlay_enabled=False,
            session_id=session_id,
        )
        try:
            segment = await hls.segment(
                index,
                partial(self._encode_hls, hls, queue_item, player, session_id),
                lambda: is_connected(request),
            )
        except AudioError as err:
            self.logger.error(
                "Error streaming QueueItem %s (%s) to %s: %s",
                queue_item.name,
                queue_item.uri,
                player.display_name,
                _root_cause(err),
            )
            raise web.HTTPNotFound(reason=f"No audio for segment {index}") from err
        if segment is None:
            raise web.HTTPNotFound(reason=f"The audio broke off before segment {index}")
        if index == hls.segment_count - 1 and not queue_item.streamdetails.stream_error:
            self._mark_served_to_end(queue.queue_id, session_id, queue_item.queue_item_id)
        return segment

    async def _encode_hls(
        self,
        hls: HlsStream,
        queue_item: QueueItem,
        player: PlayerProtocol,
        session_id: str,
        index: int,
        wanted: Callable[[], bool],
    ) -> AsyncGenerator[bytes]:
        """
        Encode the HLS stream of a queue item from the start of a segment to its end.

        It runs as fast as its segments are asked for: the HLS stream paces the segments it
        hands out (`HlsStream.hold_seconds`).

        :param hls: The HLS stream.
        :param queue_item: The queue item the stream carries.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param session_id: The playback session the stream belongs to.
        :param index: Number of the segment the encode starts with.
        :param wanted: Reports whether the encode is still wanted.
        """
        start_ms, encoder_args = hls.encode_start(index)
        audio_input = self._part_audio_input(hls, queue_item, session_id, start_ms, wanted)
        loaded = False
        async with aclosing(
            self._player_encode(
                # a player fetches the segments one by one: the run counts while it plays
                self._count_as_output_stream(audio_input),
                player,
                hls.pcm_format,
                hls.output_format,
                queue_id=queue_item.queue_id,
                session_id=session_id,
                queue_item_id=queue_item.queue_item_id,
                # the HLS stream paces the segments it hands out (HlsStream.hold_seconds)
                pacing_args=[],
                encode_format=hls.encode_format,
                encoder_args=encoder_args,
            )
        ) as encoded:
            async for chunk in encoded:
                if not loaded:
                    loaded = True
                    # the queue hands the player its next item once this one is loaded,
                    # again after a seek
                    self.mass.player_queues.track_loaded_in_buffer(
                        queue_item.queue_id, queue_item.queue_item_id
                    )
                yield chunk

    async def _serve_live_item(
        self,
        request: web.Request,
        queue: PlayerQueue,
        queue_item: QueueItem,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        crossfade_mode: CrossfadeMode,
        fade_in_pending: bool,
        mix_overlay: bool,
        standard_crossfade_duration: int,
    ) -> web.StreamResponse:
        """
        Answer a request for a part of the live HLS stream of a queue item.

        The stream starts with a request for its playlist. A radio station or a live source
        gets a window, anything else an EVENT playlist. A request for the playlist after a
        player got its end is another play of the item, which gets a new stream.

        :param request: The request of the player.
        :param queue: The queue the item plays on.
        :param queue_item: The queue item, with its stream details resolved.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param pcm_format: PCM format a new stream reads its audio in.
        :param output_format: Format of a new stream.
        :param crossfade_mode: How a new stream mixes its end into the next item.
        :param fade_in_pending: Whether the item before mixed a fade into this one.
        :param mix_overlay: Whether an overlay is mixed into a new stream.
        :param standard_crossfade_duration: Configured standard crossfade duration.
        """
        assert queue_item.streamdetails is not None
        # kept under the id the url names: the protocol that renders it can change in between
        url_player_id = request.match_info["player_id"]
        key = _file_key(request, queue_item)
        live = self._live_hls_streams.get(url_player_id, key)
        starts = request.method == "GET" and request.match_info["hls_part"] == PLAYLIST_NAME
        if starts and (live is None or live.played_out):
            if live is not None:
                live.close()
            session_id = request.match_info["session_id"]
            queue_data = self.mass.player_queues.queue_data(queue.queue_id)
            profile = pacing_profile(queue_item.media_type, queue_item.streamdetails.is_realtime)
            live = LiveHlsStream(
                output_format.sample_rate,
                STREAM_HEAD_START[profile],
                lambda: queue_data.session_id == session_id,
                self.logger,
                window=queue_item.media_type in (MediaType.RADIO, MediaType.AUDIO_SOURCE),
            )
            self._live_hls_streams.add(url_player_id, key, live)
            self._update_audio_processing_context(
                queue=queue,
                queue_item=queue_item,
                pcm_format=pcm_format,
                overlay_enabled=mix_overlay,
                session_id=session_id,
            )
            audio_input = self._item_audio_input(
                queue,
                queue_item,
                player,
                pcm_format,
                crossfade_mode,
                fade_in_pending,
                mix_overlay,
                standard_crossfade_duration,
                session_id,
                url_player_id,
                live.wanted,
            )
            live.start(
                self._encode_live_item(
                    live,
                    queue,
                    queue_item,
                    player,
                    audio_input,
                    pcm_format,
                    output_format,
                    fade_in_pending,
                    session_id,
                    url_player_id,
                )
            )
        return await self._serve_live_part(request, live)

    async def _serve_live_flow(
        self,
        request: web.Request,
        queue: PlayerQueue,
        start_queue_item: QueueItem,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        mix_overlay: bool,
    ) -> web.StreamResponse:
        """
        Answer a request for a part of the flow stream of a queue as a live HLS stream.

        The stream starts with a request for its playlist, which is an EVENT playlist.

        :param request: The request of the player.
        :param queue: The queue the flow stream plays.
        :param start_queue_item: The item the flow stream starts with.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param pcm_format: PCM format a new stream reads its audio in.
        :param output_format: Format of a new stream.
        :param mix_overlay: Whether an overlay is mixed into a new stream.
        """
        url_player_id = request.match_info["player_id"]
        live = self._live_hls_streams.get(url_player_id, _flow_key(request))
        if (
            live is None
            and request.method == "GET"
            and request.match_info["hls_part"] == PLAYLIST_NAME
        ):
            session_id = request.match_info["session_id"]
            queue_data = self.mass.player_queues.queue_data(queue.queue_id)
            live = LiveHlsStream(
                output_format.sample_rate,
                STREAM_HEAD_START[PacingProfile.BUFFERED],
                lambda: queue_data.session_id == session_id,
                self.logger,
            )
            self._live_hls_streams.add(url_player_id, _flow_key(request), live)
            self._update_audio_processing_context(
                queue=queue,
                queue_item=start_queue_item,
                pcm_format=pcm_format,
                overlay_enabled=mix_overlay,
                session_id=session_id,
            )
            live.start(
                self._encode_live_flow(
                    live,
                    queue,
                    start_queue_item,
                    player,
                    pcm_format,
                    output_format,
                    mix_overlay,
                    session_id,
                )
            )
        return await self._serve_live_part(request, live)

    async def _serve_live_source(
        self, request: web.Request, session: AudioSourceSession, player: PlayerProtocol
    ) -> web.StreamResponse:
        """
        Answer a request for a part of a live source as a live HLS stream.

        The stream starts with a request for its playlist, which selects the source for as
        long as the stream runs. A request for the playlist after a player got its end, as when
        the player loads the source again, gets a new stream.

        :param request: The request of the player.
        :param session: The session whose source is streamed.
        :param player: The player that fetches the stream.
        """
        url_player_id = request.match_info["player_id"]
        key = FileKey(session.playback_session_id, session.player_id, session.source_id, 0)
        live = self._live_source_streams.get(url_player_id, key)
        if (
            (live is None or live.played_out)
            and request.method == "GET"
            and request.match_info["hls_part"] == PLAYLIST_NAME
        ):
            if live is not None:
                live.close()
            try:
                # the owner for both, as the stream route does
                source_stream = await self._open_audio_source_stream(session, session.player_id)
            except AudioSourceRefusedError as err:
                # logged where the source refused
                raise web.HTTPNotFound(reason=str(err)) from err
            except Exception as err:
                self.logger.error(
                    "Failed to open AudioSource %s for %s: %s",
                    session.source_id,
                    player.display_name,
                    err,
                )
                raise web.HTTPNotFound(reason=str(err)) from err
            try:
                pcm_format, output_format = await self._audio_source_formats(
                    request, player, source_stream.streamdetails
                )
            except BaseException:
                await source_stream.aclose()
                raise
            playback_session_id = session.playback_session_id
            live = LiveHlsStream(
                output_format.sample_rate,
                STREAM_HEAD_START[PacingProfile.LOW_LATENCY],
                lambda: (
                    self.mass.players.get_audio_source_session(session.player_id) is session
                    and session.playback_session_id == playback_session_id
                ),
                self.logger,
                window=True,
            )
            self._live_source_streams.add(url_player_id, key, live)
            live.start(
                self._encode_live_source(
                    live, source_stream, session, player, pcm_format, output_format
                )
            )
        return await self._serve_live_part(request, live)

    async def _serve_live_part(
        self, request: web.Request, live: LiveHlsStream | None
    ) -> web.StreamResponse:
        """
        Answer a request for the playlist, the init segment or a segment of a live HLS stream.

        :param request: The request of the player.
        :param live: The live HLS stream, None when there is none for the request.
        :raises web.HTTPNotFound: For a stream that is not there, or a part it does not have.
        """
        part = request.match_info["hls_part"]
        headers = {**_HLS_HEADERS, "Content-Type": get_mime_type("mp4")}
        if part == PLAYLIST_NAME:
            headers["Content-Type"] = get_mime_type("m3u8")
        if request.method != "GET":
            # a probe gets no audio, and starts no stream
            resp = web.StreamResponse(headers=headers)
            await resp.prepare(request)
            return resp
        if live is None:
            raise web.HTTPNotFound(reason=f"No live HLS stream for {part}")
        connected = partial(is_connected, request)
        body: bytes | None
        if part == PLAYLIST_NAME:
            body = (await live.playlist(connected)).encode()
        elif part == INIT_SEGMENT_NAME:
            body = await live.init_segment(connected)
        else:
            body = await live.segment(int(part.removesuffix(SEGMENT_SUFFIX)), connected)
        if body is None:
            raise web.HTTPNotFound(reason=f"The live HLS stream has no {part}")
        return web.Response(body=body, headers=headers)

    async def _encode_live_item(
        self,
        live: LiveHlsStream,
        queue: PlayerQueue,
        queue_item: QueueItem,
        player: PlayerProtocol,
        audio_input: AsyncGenerator[bytes],
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        fade_in_pending: bool,
        session_id: str,
        url_player_id: str,
    ) -> AsyncGenerator[bytes]:
        """
        Encode the live HLS stream of a queue item, for as long as the stream runs.

        The stream holds the claim on the item, and the selection of a live source, while it
        runs.

        :param live: The live HLS stream.
        :param queue: The queue the item plays on.
        :param queue_item: The queue item, with its stream details resolved.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param audio_input: The audio of the item.
        :param pcm_format: PCM format the audio is read in.
        :param output_format: Format of the stream.
        :param fade_in_pending: Whether the item before mixed a fade into this one.
        :param session_id: The playback session the stream belongs to.
        :param url_player_id: The id the player fetches the stream under.
        """
        assert queue_item.streamdetails is not None
        end_claim = self.audio.claim_item(
            queue_item,
            session_id,
            f"live HLS stream of {player.display_name} for {queue_item.name}",
        )
        try:
            if (
                queue_item.media_item is not None
                and queue_item.media_item.media_type == MediaType.AUDIO_SOURCE
            ):
                audio_input = self._wrap_with_audio_source_lifecycle(
                    audio_input, queue_item, url_player_id
                )
            audio_input = self._follow_single_item_stream(
                audio_input, queue_item, session_id, loads_next=True, faded_in=fade_in_pending
            )
            async with aclosing(
                self._encode_live(
                    live,
                    self._count_as_output_stream(audio_input),
                    player,
                    pcm_format,
                    output_format,
                    pacing_profile(queue_item.media_type, queue_item.streamdetails.is_realtime),
                    queue_id=queue.queue_id,
                    session_id=session_id,
                    queue_item_id=queue_item.queue_item_id,
                )
            ) as encoded:
                async for chunk in encoded:
                    yield chunk
        except AudioError as err:
            self.logger.error(
                "Error streaming QueueItem %s (%s) to %s: %s",
                queue_item.name,
                queue_item.uri,
                player.display_name,
                _root_cause(err),
            )
        finally:
            end_claim()

    async def _encode_live_flow(
        self,
        live: LiveHlsStream,
        queue: PlayerQueue,
        start_queue_item: QueueItem,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        mix_overlay: bool,
        session_id: str,
    ) -> AsyncGenerator[bytes]:
        """
        Encode the flow stream of a queue as a live HLS stream, for as long as the stream runs.

        :param live: The live HLS stream.
        :param queue: The queue the flow stream plays.
        :param start_queue_item: The item the flow stream starts with.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param pcm_format: PCM format the flow stream is read in.
        :param output_format: Format of the stream.
        :param mix_overlay: Whether an overlay is mixed into the stream.
        :param session_id: The playback session the stream belongs to.
        """
        flow_stream = self.audio.get_queue_flow_stream(
            queue=queue,
            start_queue_item=start_queue_item,
            pcm_format=pcm_format,
            session_id=session_id,
            consumer_connected=live.wanted,
        )
        if mix_overlay:
            flow_stream = self.audio.get_overlay_mixed_stream(queue, flow_stream, pcm_format)
        encode = self._encode_live(
            live,
            self._count_as_output_stream(flow_stream),
            player,
            pcm_format,
            output_format,
            PacingProfile.BUFFERED,
            queue_id=queue.queue_id,
            session_id=session_id,
        )
        try:
            async with aclosing(encode) as encoded:
                async for chunk in encoded:
                    yield chunk
        except AudioError as err:
            self.logger.error(
                "Error streaming the flow stream of %s to %s: %s",
                queue.display_name,
                player.display_name,
                _root_cause(err),
            )

    async def _encode_live_source(
        self,
        live: LiveHlsStream,
        source_stream: AudioSourceStream,
        session: AudioSourceSession,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
    ) -> AsyncGenerator[bytes]:
        """
        Encode a live source as a live HLS stream, for as long as the stream runs.

        :param live: The live HLS stream.
        :param source_stream: The selected source, released when the stream ends.
        :param session: The session whose source is streamed.
        :param player: The player that fetches the stream.
        :param pcm_format: PCM format the source is read in.
        :param output_format: Format of the stream.
        """
        audio_input = source_stream.stream(pcm_format)
        if head_start := player.live_stream_head_start(output_format.content_type):
            audio_input = audio_source_head_start(audio_input, pcm_format, head_start)
        encode = self._encode_live(
            live,
            audio_input,
            player,
            pcm_format,
            output_format,
            PacingProfile.LOW_LATENCY,
            queue_id=session.player_id,
            session_id=session.playback_session_id,
        )
        try:
            async with aclosing(encode) as encoded:
                async for chunk in encoded:
                    yield chunk
        except AudioError as err:
            self.logger.error(
                "Error streaming %s to %s: %s",
                session.source.name,
                player.display_name,
                _root_cause(err),
            )
        finally:
            # a source whose stream never started is released here
            await source_stream.aclose()

    def _encode_live(
        self,
        live: LiveHlsStream,
        audio_input: AsyncGenerator[bytes],
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        profile: PacingProfile,
        *,
        queue_id: str,
        session_id: str,
        queue_item_id: str | None = None,
    ) -> AsyncGenerator[bytes]:
        """
        Return the encode of a live HLS stream, paced as a stream of its source is.

        It hands over the head start of the stream at once, then runs at playback speed. See
        the usage policy.

        :param live: The live HLS stream.
        :param audio_input: The audio of the stream.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param pcm_format: PCM format of the audio.
        :param output_format: Format of the stream.
        :param profile: The kind of source the stream carries.
        :param queue_id: The queue, or player of a live source, the stream plays on.
        :param session_id: The playback session the stream belongs to.
        :param queue_item_id: The queue item, for the stream of a single item.
        """
        return self._player_encode(
            audio_input,
            player,
            pcm_format,
            output_format,
            queue_id=queue_id,
            session_id=session_id,
            queue_item_id=queue_item_id,
            pacing_args=output_pacing_args(profile, burst=live.head_start_seconds),
            encode_format=encode_format_of(output_format),
            encoder_args=encoder_args(output_format.sample_rate, LIVE_SEGMENT_SECONDS),
        )

    def _item_audio_input(  # noqa: PLR0913
        self,
        queue: PlayerQueue,
        queue_item: QueueItem,
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        crossfade_mode: CrossfadeMode,
        fade_in_pending: bool,
        mix_overlay: bool,
        standard_crossfade_duration: int,
        session_id: str,
        player_id: str,
        consumer_connected: Callable[[], bool],
    ) -> AsyncGenerator[bytes]:
        """
        Return the audio of the single item stream of a queue item, as PCM.

        :param queue: The queue the item plays on.
        :param queue_item: The queue item, with its stream details resolved.
        :param player: The protocol that renders the stream for the player that fetches it.
        :param pcm_format: PCM format to read the audio in.
        :param crossfade_mode: How the stream mixes its end into the next item.
        :param fade_in_pending: Whether the item before mixed a fade into this one.
        :param mix_overlay: Whether an overlay is mixed into the stream.
        :param standard_crossfade_duration: Configured standard crossfade duration.
        :param session_id: The playback session the stream belongs to.
        :param player_id: The id the player fetches the stream under.
        :param consumer_connected: Reports whether the consumer of the stream is still there.
        """
        assert queue_item.streamdetails is not None
        audio_input: AsyncGenerator[bytes]
        if crossfade_mode != CrossfadeMode.DISABLED or fade_in_pending:
            # crossfade is enabled (or a fade into this item waits), use special
            # crossfaded single item stream where the crossfade of the next track is
            # present in the stream of a single track. This only works if the player
            # supports gapless playback!
            audio_input = self.audio.get_queue_item_stream_with_smartfade(
                player=player,
                queue_item=queue_item,
                pcm_format=pcm_format,
                crossfade_mode=crossfade_mode,
                standard_crossfade_duration=standard_crossfade_duration,
                session_id=session_id,
                consumer_connected=consumer_connected,
                player_id=player_id,
            )
        else:
            # no crossfade, just a regular single item stream
            audio_input = self.audio.get_queue_item_stream(
                queue_item=queue_item,
                pcm_format=pcm_format,
                seek_position=int(queue_item.streamdetails.seek_position),
                playback_speed=cast(
                    "float", queue_item.extra_attributes.get("playback_speed", 1.0)
                ),
                session_id=session_id,
                consumer_connected=consumer_connected,
            )
        if mix_overlay:
            audio_input = self.audio.get_overlay_mixed_stream(queue, audio_input, pcm_format)
        return audio_input

    def _part_audio_input(
        self,
        stream: FileStream | HlsStream,
        queue_item: QueueItem,
        session_id: str,
        start_ms: int,
        wanted: Callable[[], bool],
    ) -> AsyncGenerator[bytes]:
        """
        Return the audio of a queue item served in parts, as PCM, from a point in its stream.

        :param stream: The file or HLS stream the item is served as.
        :param queue_item: The queue item, with its stream details resolved.
        :param session_id: The playback session the stream belongs to.
        :param start_ms: Milliseconds into the stream the audio starts at.
        :param wanted: Reports whether the audio is still wanted.
        """
        assert queue_item.streamdetails is not None
        if stream.mix is not None:
            return stream.mix.read(start_ms * stream.pcm_format.pcm_sample_size // 1000, wanted)
        return self.audio.get_queue_item_stream(
            queue_item=queue_item,
            pcm_format=stream.pcm_format,
            seek_position_ms=int(queue_item.streamdetails.seek_position) * 1000 + start_ms,
            session_id=session_id,
            consumer_connected=wanted,
        )

    def _player_encode(  # noqa: PLR0913
        self,
        audio_input: AsyncGenerator[bytes],
        player: PlayerProtocol,
        pcm_format: AudioFormat,
        output_format: AudioFormat,
        *,
        queue_id: str,
        session_id: str,
        queue_item_id: str | None = None,
        pacing_args: list[str],
        encode_format: AudioFormat | None = None,
        encoder_args: list[str] | None = None,
        chunk_size: int | None = None,
    ) -> AsyncGenerator[bytes]:
        """
        Return audio encoded for a player, through the filters of its output plan.

        :param audio_input: The audio to encode, as PCM.
        :param player: The protocol that renders the audio for the player.
        :param pcm_format: PCM format of the audio.
        :param output_format: Format the player gets.
        :param queue_id: The queue, or player of a live source, the audio plays on.
        :param session_id: The playback session the audio belongs to.
        :param queue_item_id: The queue item, for the stream of a single item.
        :param pacing_args: The ffmpeg input arguments that pace the encode, see the usage
            policy. Empty for a stream that is paced elsewhere.
        :param encode_format: Format the encode writes, when the output is cut from it.
        :param encoder_args: Extra ffmpeg output arguments of the encode.
        :param chunk_size: Size of the chunks to yield, None for what the encode has written.
        """
        output_plan = self.audio.get_player_output_plan(
            protocol_id=player.protocol_id,
            input_format=pcm_format,
            output_format=output_format,
            shared_player_ids=player.group_members,
            queue_id=queue_id,
            session_id=session_id,
            queue_item_id=queue_item_id,
        )
        return get_ffmpeg_stream(
            audio_input=audio_input,
            input_format=pcm_format,
            output_format=encode_format or output_format,
            filter_params=output_plan.filter_params,
            chunk_size=chunk_size,
            extra_input_args=pacing_args,
            extra_output_args=encoder_args,
        )

    def _served_by(self, queue_item: QueueItem | None, provider_instance: str) -> bool:
        """
        Return whether a queue item is a track the given provider instance serves.

        :param queue_item: Queue item to check, or None when there is none.
        :param provider_instance: Instance id of the provider to match.
        """
        if queue_item is None or queue_item.media_type != MediaType.TRACK:
            return False
        if (streamdetails := queue_item.streamdetails) is not None:
            # already resolved, so this is the provider that will really serve it
            return streamdetails.provider == provider_instance
        if (media_item := queue_item.media_item) is None:
            return False
        return media_item.provider == provider_instance or any(
            mapping.provider_instance == provider_instance
            for mapping in media_item.provider_mappings
        )

    def _select_item_crossfade_mode(
        self, queue: PlayerQueue, queue_item: QueueItem, player: PlayerProtocol
    ) -> CrossfadeMode:
        """
        Return how the stream of a single queue item mixes its end into the next item.

        :param queue: The queue the item plays on.
        :param queue_item: The item about to be streamed, with its stream details resolved.
        :param player: The player that plays the item.
        """
        assert queue_item.streamdetails is not None
        if queue_item.streamdetails.tail_overlap is not None:
            # a declared overlap plays into the item it was planned against,
            # whatever the queue's crossfade setting
            crossfade_mode = CrossfadeMode.VOICE_OVER
        elif queue_item.media_type != MediaType.TRACK:
            crossfade_mode = CrossfadeMode.DISABLED
        else:
            # a realtime source gets a fade decided from what its boundary
            # can actually deliver (see _select_buffered_crossfade)
            crossfade_mode = self.get_crossfade_mode(queue)
        if (
            crossfade_mode != CrossfadeMode.DISABLED
            and (refusal := _item_stream_mix_refusal(player)) is not None
        ):
            if crossfade_mode == CrossfadeMode.VOICE_OVER:
                self.logger.debug(
                    "Ignoring the tail overlap of %s: player %s %s",
                    queue_item.name,
                    player.display_name,
                    refusal,
                )
            else:
                self.logger.debug(
                    'Crossfade disabled: player %s %s, pick "Continuous stream" as its '
                    "playback method to crossfade on this player",
                    player.display_name,
                    refusal,
                )
            crossfade_mode = CrossfadeMode.DISABLED
        return crossfade_mode

    def _update_audio_processing_context(
        self,
        queue: PlayerQueue,
        queue_item: QueueItem,
        pcm_format: AudioFormat,
        overlay_enabled: bool,
        session_id: str | None = None,
    ) -> None:
        """
        Store the shared processing context selected for a queue item.

        Our own crossfade is left out on purpose: only the audio layer knows whether
        one really happens, and it reports that itself once the boundary has decided.
        A crossfade the source performs is the exception - the audio layer never sees
        that one, so it is carried here.

        :param queue: Active player queue.
        :param queue_item: Queue item being prepared.
        :param pcm_format: Shared PCM format leaving queue processing.
        :param overlay_enabled: Whether an overlay is mixed into this stream.
        :param session_id: Queue session that owns processing-detail updates.
        """
        if queue_item.streamdetails is None:
            return
        queue_data = self.mass.player_queues.queue_data_or_none(queue.queue_id)
        if (
            queue_data is None
            or (processing_session_id := session_id or queue_data.session_id) is None
            or queue_data.session_id != processing_session_id
        ):
            return
        self.audio_processing.start_session(queue.queue_id, processing_session_id)
        self.audio_processing.update_item_context(
            queue_id=queue.queue_id,
            session_id=processing_session_id,
            queue_item_id=queue_item.queue_item_id,
            queue_processing=AudioQueueProcessing(
                pcm_format=pcm_format,
                playback_speed=cast(
                    "float",
                    queue_item.extra_attributes.get("playback_speed", 1.0),
                ),
                crossfade_mode=CrossfadeMode.DISABLED,
                overlay_active=overlay_enabled,
            ),
            alters_audio=queue_item.streamdetails.fade_in,
        )

    def _update_audio_source_processing_context(
        self,
        session: AudioSourceSession,
        provider: AudioSourceMixin,
    ) -> None:
        """
        Publish source-owned processing for a live AudioSource.

        :param session: Active source session to publish.
        :param provider: Provider delivering the live source.
        """
        if session.streamdetails is None:
            return
        self.audio_processing.update_source_context(
            session.player_id,
            session.playback_session_id,
            crossfade_enabled=provider.delivers_crossfaded_audio(session.streamdetails),
            volume_normalization_enabled=provider.delivers_normalized_audio(session.streamdetails),
        )

    def _announcement_requires_content_length(
        self, player_id: str, announce_data: AnnounceData
    ) -> bool:
        """
        Return whether an announcement stream must be served with a fixed content length.

        Announcement urls are registered under the id of the player, but the stream
        may be fetched by one of its protocols; the protocol that performs the fetch
        tells whether it needs one.
        """
        announce_player = None
        if announce_player_id := announce_data.get("announce_player_id"):
            announce_player = self.mass.players.get_protocol(announce_player_id)
        if announce_player is None and (player := self.mass.players.get_player(player_id)):
            announce_player = player.resolve_output_protocol()
        if announce_player is None:
            return False
        return announce_player.requires_content_length

    def _icy_framing(
        self,
        request: web.Request,
        current_item: Callable[[], QueueItem | None],
        *,
        full: bool,
    ) -> _IcyFraming | None:
        """
        Return the ICY framing of a stream, None when the player does not ask for metadata.

        :param request: The stream request.
        :param current_item: Returns the item the stream plays at the moment it is called.
        :param full: Whether to add the image of the item.
        """
        if request.headers.get("Icy-MetaData", "") != "1":
            return None
        return _IcyFraming(self.audio_analysis, current_item, full=full)

    def _get_flow_start_item(self, queue: PlayerQueue, queue_item_id: str) -> QueueItem | None:
        """
        Return the item a flow stream of the queue's current session starts at.

        :param queue: The queue to stream.
        :param queue_item_id: The item the session started at.
        """
        queue_data = self.mass.player_queues.queue_data(queue.queue_id)
        if queue_data.flow_mode_stream_log and queue.current_item:
            # a stream of this session already played, so this is a player that reconnects
            # or restarts its stream: it continues at the item that plays now
            queue_item_id = queue.current_item.queue_item_id
        return self.mass.player_queues.get_item(queue.queue_id, queue_item_id)

    def _get_flow_start_item(self, queue: PlayerQueue, queue_item_id: str) -> QueueItem | None:
        """
        Return the item a flow stream of the queue's current session starts at.

        :param queue: The queue to stream.
        :param queue_item_id: The item the session started at.
        """
        queue_data = self.mass.player_queues.queue_data(queue.queue_id)
        if queue_data.flow_mode_stream_log and queue.current_item:
            # a stream of this session already played, so this is a player that reconnects
            # or restarts its stream: it continues at the item that plays now
            queue_item_id = queue.current_item.queue_item_id
        return self.mass.player_queues.get_item(queue.queue_id, queue_item_id)

    async def _finish_flow_stream(
        self,
        request: web.Request,
        resp: web.StreamResponse,
        queue_id: str,
        session_id: str,
        player: Player,
    ) -> None:
        """
        Close a fully served flow stream, giving the player time to drain when it ends the queue.

        :param request: The flow stream request.
        :param resp: The flow stream response, already fully written.
        :param queue_id: Id of the queue the flow stream belongs to.
        :param session_id: Stream session this response was opened for.
        :param player: The player that requested the flow stream.
        """
        if self.mass.player_queues.flow_queue_exhausted(queue_id, session_id):
            # the player is still holding audio it has not rendered yet and drops that as
            # soon as the stream ends, so let it play out first.
            # a flow that ends to be restarted right away gets no such grace: there the
            # player should go idle as soon as possible so the next stream can start.
            self.logger.debug(
                "Flow stream for queue %s reached the end of the queue - holding the "
                "connection open (at most %ss) until the player played out its buffer",
                queue_id,
                FLOW_STREAM_MAX_LEAD_OUT_SECONDS,
            )
            for _ in range(FLOW_STREAM_MAX_LEAD_OUT_SECONDS):
                if request.transport is None or self.mass.player_queues.flow_stream_played_out(
                    queue_id, session_id, player
                ):
                    break
                await asyncio.sleep(1)
        # aiohttp derives keep-alive from the request, so the 'Connection: close' we
        # advertise is relayed to the player but never applied to the response itself.
        # Without this the player is left waiting on a stream that already ended.
        resp.force_close()

    def _raise_if_stale_item_request(
        self, player: Player, queue_id: str, queue_item: QueueItem
    ) -> None:
        """Refuse (404) the request if the item fell out of the queue's playhead window."""
        if not player.strict_queue_item_requests:
            return
        if self.mass.player_queues.is_current_window_item(queue_id, queue_item.queue_item_id):
            return
        self.logger.debug(
            "Denying stream request from %s for %s: the queue has moved on",
            player.display_name,
            queue_item.name,
        )
        raise web.HTTPNotFound(reason=f"Queue item is not up next: {queue_item.queue_item_id}")

    def _log_request(self, request: web.Request) -> None:
        """Log request."""
        if self.logger.isEnabledFor(VERBOSE_LOG_LEVEL):
            self.logger.log(
                VERBOSE_LOG_LEVEL,
                "Got %s request to %s from %s\nheaders: %s\n",
                request.method,
                request.path,
                request.remote,
                redact_sensitive_headers(request.headers),
            )
        else:
            self.logger.debug(
                "Got %s request to %s from %s (HTTP/%s.%s, connection: %s)",
                request.method,
                request.path,
                request.remote,
                request.version.major,
                request.version.minor,
                request.headers.get("Connection", "-"),
            )

    async def _reload_network_dependent_providers(self) -> None:
        """Reload the providers that captured the streamserver network, if it changed."""
        previous = self._network_fingerprint
        current = (
            self._bind_ip,
            self.publish_ip,
            self.publish_port,
            tuple(self._publish_addresses),
        )
        if previous is None or previous == current:
            self._network_fingerprint = current
            return
        # these providers bind or advertise the network while they load, so a plain
        # reload is what moves them over - they share no lighter rebind path
        instance_ids = [
            prov.instance_id
            for prov in self.mass.providers
            if prov.reload_on_streams_network_change
        ]
        for instance_id in instance_ids:
            try:
                config = await self.mass.config.get_provider_config(instance_id)
                self.logger.info(
                    "Streamserver network changed, reloading provider %s",
                    config.name or config.domain,
                )
                await self.mass.load_provider_config(config)
            except Exception as err:
                self.logger.warning(
                    "Error reloading provider %s: %s",
                    instance_id,
                    str(err) or err.__class__.__name__,
                    exc_info=err,
                )
        # only mark the new network as applied once the loop completed, so a run cut short
        # by a second config change runs again on the next reload
        self._network_fingerprint = current

    def _setup_derived_loggers(self, config: CoreConfig) -> None:
        """Set up the log level of the audio, ffmpeg and smart fades loggers."""
        # copy log level to audio/ffmpeg loggers
        self.audio.logger.setLevel(self.logger.level)
        FFMPEG_LOGGER.setLevel(self.logger.level)
        log_level = str(config.get_value(CONF_SMART_FADES_LOG_LEVEL))
        if log_level == "GLOBAL":
            self.smart_fades_analyzer.logger.setLevel(self.logger.level)
            self.audio.smart_fades_mixer.logger.setLevel(self.logger.level)
        else:
            self.smart_fades_analyzer.logger.setLevel(log_level)
            self.audio.smart_fades_mixer.logger.setLevel(log_level)

    def _resolve_publish_state(self, bind_ip: str, publish_candidates: tuple[str, ...]) -> None:
        """
        Resolve the addresses and base URL to advertise for the given bind address.

        Reads ``self.publish_port``, so set that first.

        :param bind_ip: Address the streamserver binds to (a wildcard means all interfaces).
        :param publish_candidates: Host addresses reachable from the local network, ranked.
        """
        self._bind_ip = bind_ip
        self._publish_addresses = _get_publish_addresses(
            bind_ip, self._configured_publish_ip, publish_candidates
        )
        # the single address players are handed, taken from the top of the ranked list
        self.publish_ip = self._publish_addresses[0]
        self._base_url = f"http://{format_ip_for_url(self.publish_ip)}:{self.publish_port}"

    async def _handle_info_request(self, request: web.Request) -> web.Response:
        """Answer a reachability probe with this server's id."""
        # a browser on the local network checks whether the published address leads to
        # this server; the id is public already, the webserver's /info reports it too
        return web.json_response({"server_id": self.mass.server_id}, headers=_INFO_CORS_HEADERS)

    async def _handle_info_preflight(self, request: web.Request) -> web.Response:
        """Answer the CORS preflight a browser may send ahead of a probe."""
        return web.Response(status=204, headers=_INFO_CORS_HEADERS)


def _same_ip_family(ip: str, other_ip: str) -> bool:
    """Return whether two addresses belong to the same IP family."""
    return (":" in ip) == (":" in other_ip)


def _is_valid_publish_ip(value: ConfigValueType) -> bool:
    """Return whether a configured publish IP value is usable: auto, empty or an IP address."""
    if not value or value == CONF_VALUE_AUTO:
        return True
    if not isinstance(value, str):
        return False
    # consumers hand the publish IP to APIs that only take IP literals (mDNS, AirPlay),
    # so a hostname is rejected rather than resolved
    try:
        ip_address(value)
    except ValueError:
        return False
    return True


def _root_cause(err: BaseException) -> BaseException:
    """Return the deepest error in a chain of re-raises that still says something."""
    # a bare TimeoutError() ends plenty of chains: taking it would report nothing
    deepest = err
    while (cause := err.__cause__) is not None:
        err = cause
        if str(err):
            deepest = err
    return deepest
