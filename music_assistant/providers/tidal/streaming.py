"""Streaming operations for Tidal."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import quoteattr

import aiohttp
import defusedxml.ElementTree as DefusedET
from aiohttp import web
from music_assistant_models.enums import ContentType, StreamType
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.streamdetails import StreamDetails

from .constants import CACHE_CATEGORY_ISRC_MAP, CONF_QUALITY

if TYPE_CHECKING:
    from music_assistant_models.media_items import Track

    from .provider import TidalProvider

# Seconds of idle buffer after which a DASH manifest route is cleaned up.
# Each time ffmpeg fetches the manifest or a segment, the cleanup timer resets — so
# this is only an idle timeout applied AFTER active playback (or seeks)
# stops. Set to 300s so that seeks and queue transitions always land on
# a live route, even when the old ffmpeg process has been dead for
# minutes before the new one starts fetching.
_DASH_ROUTE_IDLE_BUFFER: int = 300

# manifestMimeType values Tidal's playbackinfopostpaywall endpoint returns.
_MANIFEST_DASH = "application/dash+xml"
_MANIFEST_BTS = "application/vnd.tidal.bts"


class TidalStreamingManager:
    """Manages Tidal streaming operations."""

    def __init__(self, provider: TidalProvider):
        """Initialize streaming manager."""
        self.provider = provider
        self.api = provider.api
        self.mass = provider.mass

    async def get_stream_details(self, item_id: str) -> StreamDetails:
        """Get stream details for a track."""
        # 1. Try direct lookup
        try:
            track = await self.provider.get_track(item_id)
        except MediaNotFoundError:
            # 2. Fallback to ISRC-based resolution (also heals the library DB)
            live_id = await self.provider.resolve_live_track_id(item_id)
            if not live_id:
                raise MediaNotFoundError(f"Track {item_id} not found")
            track = await self.provider.get_track(live_id)

        quality = self.provider.config.get_value(CONF_QUALITY)

        # 3. Get playback info
        try:
            stream_data = await self._fetch_playback_info(track.item_id, quality)
        except MediaNotFoundError:
            # The track lookup is cached for days, so a track that churned after
            # being cached passes step 1 and the 404 first surfaces here. Heal
            # (also rewrites the stored mapping) and retry once with the live id.
            live_id = await self.provider.resolve_live_track_id(item_id)
            if not live_id or live_id == track.item_id:
                raise
            track = await self.provider.get_track(live_id)
            stream_data = await self._fetch_playback_info(live_id, quality)

        # 4. Parse stream URL
        manifest_type = stream_data.get("manifestMimeType", "")
        if manifest_type == _MANIFEST_DASH and "manifest" in stream_data:
            url = self._register_dash_route(track, stream_data["manifest"])
            bts_codec = None
        else:
            url, bts_codec = self._get_direct_url(stream_data)

        # 5. Determine format
        audio_quality = stream_data.get("audioQuality")
        if audio_quality in ("HIRES_LOSSLESS", "HI_RES_LOSSLESS", "LOSSLESS"):
            content_type = ContentType.FLAC
        elif codec := (bts_codec or stream_data.get("codec")):
            content_type = ContentType.try_parse(codec)
        else:
            content_type = ContentType.MP4

        resolved_audio_format = AudioFormat(
            content_type=content_type,
            sample_rate=stream_data.get("sampleRate", 44100),
            bit_depth=stream_data.get("bitDepth", 16),
            channels=2,
        )

        self.provider.play_reporting.register_stream(
            item_id=track.item_id,
            quality=stream_data.get("audioQuality", "LOSSLESS"),
            asset_presentation=stream_data.get("assetPresentation", "FULL"),
            audio_mode=stream_data.get("audioMode", "STEREO"),
        )

        loudness = _loudness_from_gain(stream_data.get("trackReplayGain"))
        loudness_album = _loudness_from_gain(stream_data.get("albumReplayGain"))

        if loudness is not None:
            self.mass.create_task(
                self.mass.streams.audio_analysis.set_track_loudness(
                    item_id=track.item_id,
                    provider_instance_id_or_domain=self.provider.instance_id,
                    loudness=loudness,
                    loudness_album=loudness_album,
                )
            )

        return StreamDetails(
            item_id=track.item_id,
            provider=self.provider.instance_id,
            audio_format=resolved_audio_format,
            stream_type=StreamType.HTTP,
            duration=track.duration,
            path=url,
            can_seek=True,
            allow_seek=True,
            loudness=loudness,
            loudness_album=loudness_album,
        )

    async def _fetch_playback_info(self, track_id: str, quality: Any) -> dict[str, Any]:
        """Fetch the (unofficial) playback info for a track."""
        async with self.api.throttler.bypass():
            stream_data = await self.api.get(
                f"tracks/{track_id}/playbackinfopostpaywall",
                params={
                    "playbackmode": "STREAM",
                    "assetpresentation": "FULL",
                    "audioquality": quality,
                    # MA has no surround pipeline, so never ask for the Atmos asset.
                    "immersiveaudio": "false",
                },
            )
        self.provider.logger.debug(
            "Playback info for track %s: audioQuality=%s, audioMode=%s, manifestMimeType=%s",
            track_id,
            stream_data.get("audioQuality"),
            stream_data.get("audioMode"),
            stream_data.get("manifestMimeType"),
        )
        return stream_data

    async def _async_update_provider_mapping_audio_format(
        self,
        provider_track_id: str,
        resolved_audio_format: AudioFormat,
    ) -> None:
        """Persist resolved audio format on the provider mapping (best-effort)."""
        try:
            lib_track = await self.mass.music.tracks.get_library_item_by_prov_id(
                provider_track_id, self.provider.instance_id
            )
            if not lib_track:
                return

            cur_mapping = next(
                (
                    m
                    for m in lib_track.provider_mappings
                    if m.provider_instance == self.provider.instance_id
                    and m.item_id == provider_track_id
                ),
                None,
            )
            if not cur_mapping or cur_mapping.audio_format == resolved_audio_format:
                return

            await self.mass.music.tracks.update_provider_mapping(
                item_id=lib_track.item_id,
                provider_instance_id=self.provider.instance_id,
                provider_item_id=provider_track_id,
                audio_format=resolved_audio_format,
            )
        except (MediaNotFoundError, OperationalError, AssertionError) as err:
            self.provider.logger.debug(
                "Failed to persist audio_format on provider mapping for Tidal track %s "
                "(provider_instance=%s): %s",
                provider_track_id,
                self.provider.instance_id,
                err,
            )
        except Exception:
            self.provider.logger.exception(
                "Unexpected error while persisting audio_format on provider mapping for "
                "Tidal track %s (provider_instance=%s)",
                provider_track_id,
                self.provider.instance_id,
            )

    def _remove_dash_route(self, route_path: str) -> None:
        """Remove a DASH route from the stream server."""
        with suppress(RuntimeError):
            self.mass.streams.unregister_dynamic_route(route_path, method="GET")

    def _get_direct_url(self, stream_data: dict[str, Any]) -> tuple[str, str | None]:
        """
        Return the direct stream URL and codec (if known) from non-DASH playback info.

        :param stream_data: The playbackinfopostpaywall response.
        """
        codec: str | None = None
        if stream_data.get("manifestMimeType") == _MANIFEST_BTS and "manifest" in stream_data:
            # BTS manifests are base64-encoded JSON holding the plain file URL(s).
            manifest = json.loads(base64.b64decode(stream_data["manifest"]))
            urls = manifest.get("urls", [])
            codec = manifest.get("codecs")
        else:
            urls = stream_data.get("urls", [])
        if not urls:
            raise MediaNotFoundError("No stream URL found")
        return urls[0], codec


def _rewrite_dash_manifest(manifest: bytes, route_url: str) -> tuple[bytes, str, str]:
    """Point a DASH manifest's segments at the MA route, return it with the init and media URLs."""
    template = DefusedET.fromstring(manifest).find(".//{*}SegmentTemplate")
    assert template is not None  # Tidal's manifests always carry one
    init_url = template.attrib["initialization"]
    media_url = template.attrib["media"]
    # replace only the two values in the text: writing the parsed tree out again would
    # use whatever XML namespace prefixes other code in the process has registered
    text = manifest.decode()
    text = _replace_xml_attribute(text, "initialization", f"{route_url}/{_DASH_INIT_NAME}")
    text = _replace_xml_attribute(text, "media", f"{route_url}/$Number${_DASH_SEGMENT_SUFFIX}")
    return text.encode(), init_url, media_url


def _replace_xml_attribute(text: str, name: str, value: str) -> str:
    """Return XML text with the value of the first attribute of the given name replaced."""
    return re.sub(
        rf"\b{name}=(\"[^\"]*\"|'[^']*')", lambda _: f"{name}={quoteattr(value)}", text, count=1
    )


def _describe_fetch_error(err: Exception) -> str:
    """Describe a segment fetch error without the CDN URL and its token."""
    # aiohttp puts the request URL in several of its error messages, so never log those
    if isinstance(err, aiohttp.ClientResponseError):
        return f"HTTP {err.status}"
    return type(err).__name__
