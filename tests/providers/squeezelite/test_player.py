"""Tests for the Squeezelite player."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from aioslimproto.models import EventType as SlimEventType
from aioslimproto.models import PlayerState as SlimPlayerState
from aioslimproto.models import SlimEvent
from music_assistant_models.enums import MediaType, PlaybackState, PlayerType
from music_assistant_models.player import PlayerMedia

from music_assistant.constants import CONF_PLAYBACK_METHOD, PlaybackMethod, PlaybackQuality
from music_assistant.controllers.streams.constants import STREAM_HEAD_START, PacingProfile
from music_assistant.providers.squeezelite.constants import (
    CONF_ENTRY_DISPLAY,
    CONF_ENTRY_VISUALIZATION,
    CONF_STORED_POWER,
    CONF_STORED_VOLUME,
    DEFAULT_PLAYER_VOLUME,
    REPEATMODE_MAP,
)
from music_assistant.providers.squeezelite.constants import (
    CONF_STORED_VOLUME,
    DEFAULT_PLAYER_VOLUME,
)
from music_assistant.providers.squeezelite.player import SqueezelitePlayer, is_protocol_only_device
from tests.common import use_real_create_task


def test_squeezelite_plays_live_sources_as_wav_by_default() -> None:
    """Squeezelite players default to the known-compatible low-latency WAV path."""
    player = SqueezelitePlayer.__new__(SqueezelitePlayer)
    player._config = MagicMock(get_value=MagicMock(return_value=None))
    player._sample_rates = (44100, 48000)

    assert player.output_codec_for(MediaType.AUDIO_SOURCE) == ContentType.WAV


def test_a_player_defaults_to_lossless_uncompressed() -> None:
    """A player the user picked no playback quality for is streamed lossless, uncompressed."""
    player = SqueezelitePlayer.__new__(SqueezelitePlayer)

    assert player.default_playback_quality is PlaybackQuality.LOSSLESS_UNCOMPRESSED


def _player_with_mocked_mass() -> tuple[SqueezelitePlayer, MagicMock]:
    """Return an uninitialized SqueezelitePlayer alongside its mocked mass instance."""
    player = SqueezelitePlayer.__new__(SqueezelitePlayer)
    player.mass = mass = MagicMock()
    player._protocol_id = "p1"
    player._player = None
    player._provider = MagicMock(get_protocol=lambda pid: mass.players.get_protocol(pid))
    return player, mass


def _player_set_to(method: PlaybackMethod | None) -> tuple[SqueezelitePlayer, MagicMock]:
    """
    Return a player that takes its next track, with the playback method the user picked.

    :param method: The playback method the user picked, None for none.
    """
    player, mass = _player_with_mocked_mass()
    player._cache = {}
    player._attr_supported_features = {
        PlayerFeature.PLAY_MEDIA,
        PlayerFeature.ENQUEUE,
        PlayerFeature.GAPLESS_PLAYBACK,
    }
    values = {CONF_PLAYBACK_METHOD: method.value if method else None}
    player._config = MagicMock()
    player._config.get_value = MagicMock(
        side_effect=lambda key, default=None: values.get(key, default)
    )
    return player, mass


@pytest.mark.parametrize(
    ("media_type", "expected"),
    [
        (MediaType.RADIO, (64, 1)),
        (MediaType.AUDIO_SOURCE, (64, 1)),
        (MediaType.ANNOUNCEMENT, (64, 1)),
        (MediaType.TRACK, (64, 20)),
    ],
)
async def test_live_streams_start_on_a_smaller_buffer(
    media_type: MediaType, expected: tuple[int, int]
) -> None:
    """Radio, AudioSource and announcement streams start on a smaller buffer, also when repeated."""
    player, mass = _player_set_to(None)
    mass.player_queues.get.return_value = MagicMock(
        repeat_mode=RepeatMode.ONE, shuffle_enabled=False
    )
    player.client = slimplayer = MagicMock()
    slimplayer.play_url = AsyncMock()

    await player._handle_play_url_for_slimplayer(
        url="http://127.0.0.1:8097/stream.flac",
        media=PlayerMedia(uri="fake://x", media_type=media_type, source_id="queue_1"),
    )
    # the repeat-one re-enqueue is scheduled, not awaited here
    mass.call_later.call_args.args[1].close()

    assert slimplayer.play_url.call_count == 2
    for play_call in slimplayer.play_url.call_args_list:
        thresholds = (play_call.kwargs["stream_threshold"], play_call.kwargs["output_threshold"])
        assert thresholds == expected


@pytest.mark.parametrize(
    ("method", "handed_the_repeat"),
    [
        (PlaybackMethod.PLAYER_QUEUE, True),
        (PlaybackMethod.CONTINUOUS, True),
        (PlaybackMethod.TRACK_BY_TRACK, False),
    ],
)
async def test_a_track_that_repeats_is_handed_again_unless_the_queue_starts_each_track(
    method: PlaybackMethod, handed_the_repeat: bool
) -> None:
    """Track by track the queue starts the repeat itself, so the player gets no copy to play."""
    player, mass = _player_set_to(method)
    mass.player_queues.get.return_value = MagicMock(
        repeat_mode=RepeatMode.ONE, shuffle_enabled=False
    )
    player.client = slimplayer = MagicMock()
    slimplayer.play_url = AsyncMock()

    await player._handle_play_url_for_slimplayer(
        url="http://127.0.0.1:8097/stream.flac",
        media=PlayerMedia(uri="fake://x", media_type=MediaType.TRACK, source_id="queue_1"),
    )

    assert mass.call_later.called is handed_the_repeat
    if handed_the_repeat:
        # the repeat-one re-enqueue is scheduled, not awaited here
        mass.call_later.call_args.args[1].close()
    slimplayer.play_url.assert_awaited_once()


async def test_a_quiet_track_fills_the_stream_buffer_from_its_head_start() -> None:
    """A player can start on the audio a stream hands over at once, also for a quiet track."""
    player, mass = _player_with_mocked_mass()
    mass.player_queues.get.return_value = None
    player.client = slimplayer = MagicMock()
    slimplayer.play_url = AsyncMock()

    await player._handle_play_url_for_slimplayer(
        url="http://127.0.0.1:8097/stream.flac",
        media=PlayerMedia(uri="fake://x", media_type=MediaType.TRACK, source_id="queue_1"),
    )

    stream_threshold_kb = slimplayer.play_url.call_args.kwargs["stream_threshold"]
    head_start = STREAM_HEAD_START[PacingProfile.BUFFERED]
    assert stream_threshold_kb <= head_start * PLAIN_TONE_FLAC_KB_PER_SECOND


@pytest.mark.parametrize(
    ("device_model", "expected"),
    [
        # generic squeezelite (software) players are full players
        ("SqueezeLite", False),
        ("SqueezeLite-HA-Addon", False),
        ("SqueezePlay", False),
        ("SqueezeESP32", False),
        # hardware players are full players
        ("Squeezebox Boom", False),
        ("Transporter", False),
        # unknown/absent model info defaults to a full player
        ("", False),
        ("Unknown", False),
        # WiiM/LinkPlay devices use squeezelite as a secondary protocol
        ("WiiM Player", True),
        ("wiim mini", True),
        # LMS bridge tools represent devices that are already players themselves
        ("RaopBridge", True),
        ("CastBridge", True),
        ("UPnPBridge", True),
    ],
)
def test_is_protocol_only_device(device_model: str, expected: bool) -> None:
    """Test protocol-only device detection based on the reported device model."""
    assert is_protocol_only_device(device_model) is expected


@pytest.mark.parametrize("device_model", ["SqueezeLite", "WiiM Player"])
async def test_stop_leaves_the_output_on(device_model: str) -> None:
    """A stop only stops the client, also for a protocol-only device such as a WiiM."""
    player, mass = _player_with_mocked_mass()
    use_real_create_task(mass)
    player.multi_client_stream = None
    player._attr_type = (
        PlayerType.PROTOCOL if is_protocol_only_device(device_model) else PlayerType.PLAYER
    )
    client = MagicMock(device_model=device_model, stop=AsyncMock(), power=AsyncMock())

    with (
        patch.object(player, "_get_sync_clients", return_value=[client]),
        patch.object(player, "update_state"),
    ):
        await player.stop()

    client.stop.assert_awaited_once()
    client.power.assert_not_awaited()


async def test_regroup_supersedes_pending_resume() -> None:
    """A member removed and re-added while the leader is busy restarts the leader once."""
    player, mass = _player_with_mocked_mass()
    player._player_id = "leader"
    player._attr_group_members = ["leader", "member"]
    player._attr_playback_state = PlaybackState.PLAYING
    use_real_create_task(mass)
    member = MagicMock()
    member.player_id = "member"
    member.state = SlimPlayerState.STOPPED
    mass.players.get_player.return_value = member
    # the playback lock an announcement holds on the leader while it plays
    leader_busy = asyncio.Event()
    resumed: list[str] = []

    async def _cmd_resume(player_id: str) -> None:
        await leader_busy.wait()
        resumed.append(player_id)

    mass.players.cmd_resume = _cmd_resume

    with (
        patch.object(SqueezelitePlayer, "synced_to", new_callable=PropertyMock, return_value=None),
        patch.object(SqueezelitePlayer, "state", new_callable=PropertyMock),
        patch.object(player, "_get_sync_clients", return_value=[member]),
        patch.object(player, "update_state"),
    ):
        await player.set_members(player_ids_to_remove=["member"])
        await player.set_members(player_ids_to_add=["member"])
        leader_busy.set()
        await asyncio.gather(*mass._tracked_tasks.values(), return_exceptions=True)

    assert resumed == ["leader"]


async def test_set_members_removes_several_members_at_once() -> None:
    """All members passed in one removal call leave the group and are stopped."""
    player, _mass = _player_with_mocked_mass()
    player._player_id = "leader"
    player._attr_group_members = ["leader", "member_1", "member_2", "member_3"]
    player.client = MagicMock(player_id="leader")
    members = {
        member_id: MagicMock(player_id=member_id, state=SlimPlayerState.PLAYING, stop=AsyncMock())
        for member_id in ("member_1", "member_2", "member_3")
    }
    player._provider = MagicMock()
    player._provider.slimproto.get_player.side_effect = members.get

    with (
        patch.object(SqueezelitePlayer, "synced_to", new_callable=PropertyMock, return_value=None),
        patch.object(SqueezelitePlayer, "state", new_callable=PropertyMock),
        patch.object(player, "update_state"),
    ):
        await player.set_members(player_ids_to_remove=["member_1", "member_2"])

    assert player.group_members == ["leader", "member_3"]
    members["member_1"].stop.assert_awaited_once()
    members["member_2"].stop.assert_awaited_once()
    members["member_3"].stop.assert_not_called()


async def test_play_media_resets_elapsed_anchor() -> None:
    """A new stream does not carry the previous stream's position."""
    player, mass = _player_with_mocked_mass()
    player.multi_client_stream = None
    player.client = MagicMock(elapsed_seconds=0)
    player._provider = MagicMock(mass=mass)
    player._attr_elapsed_time = 3.9
    player._attr_elapsed_time_last_updated = time.time() - 4
    mass.streams.resolve_stream_url = AsyncMock(return_value="http://127.0.0.1:8097/x.flac")

    with (
        patch.object(SqueezelitePlayer, "synced_to", new_callable=PropertyMock, return_value=None),
        patch.object(
            SqueezelitePlayer, "group_members", new_callable=PropertyMock, return_value=[]
        ),
        patch.object(SqueezelitePlayer, "player_id", new_callable=PropertyMock, return_value="p1"),
        patch.object(player, "_handle_play_url_for_slimplayer", new=AsyncMock()),
        patch.object(player, "update_attributes"),
        patch.object(player, "update_state"),
    ):
        await player.play_media(
            PlayerMedia(uri="fake://x", media_type=MediaType.TRACK, source_id="queue_1")
        )

    assert player._attr_elapsed_time == 0
    assert time.time() - player._attr_elapsed_time_last_updated < 1


async def test_play_media_drops_heartbeat_from_before_the_flush() -> None:
    """An old-stream heartbeat that lands before the flush does not survive the restart."""
    player, mass = _player_with_mocked_mass()
    player.multi_client_stream = None
    player._extra_data = {}
    player.client = client = MagicMock(elapsed_seconds=0)
    client.play_url = AsyncMock()
    player._provider = MagicMock(mass=mass)
    mass.player_queues.get.return_value = None

    async def _resolve_with_heartbeat(*_args: object) -> str:
        player._attr_elapsed_time = 3.9
        return "http://127.0.0.1:8097/x.flac"

    mass.streams.resolve_stream_url = _resolve_with_heartbeat

    with (
        patch.object(SqueezelitePlayer, "synced_to", new_callable=PropertyMock, return_value=None),
        patch.object(
            SqueezelitePlayer, "group_members", new_callable=PropertyMock, return_value=[]
        ),
        patch.object(SqueezelitePlayer, "player_id", new_callable=PropertyMock, return_value="p1"),
    ):
        await player.play_media(
            PlayerMedia(uri="fake://x", media_type=MediaType.TRACK, source_id="queue_1")
        )

    assert player._attr_elapsed_time == 0


def _player_for_volume_restore(
    stored: dict[str, object], legacy_cache: list[object] | None
) -> tuple[SqueezelitePlayer, MagicMock]:
    """Return a player whose stored config values and legacy cache entry are mocked."""
    player, mass = _player_with_mocked_mass()
    player._player_id = "p1"
    player._provider = MagicMock(mass=mass, instance_id="squeezelite_1")
    player.logger = MagicMock()
    player.client = MagicMock(player_id="p1", muted=False, volume_level=20)
    player.client.stop = AsyncMock()
    player.client.mute = AsyncMock()
    player.client.volume_set = AsyncMock(
        side_effect=lambda level: setattr(player.client, "volume_level", level)
    )
    mass.config.get_raw_player_config_value.side_effect = lambda _player_id, key, default=None: (
        stored.get(key, default)
    )
    mass.config.set_raw_player_config_value.side_effect = lambda _player_id, key, value: (
        stored.__setitem__(key, value)
    )
    mass.cache.get = AsyncMock(return_value=legacy_cache)
    mass.players.register_or_update = AsyncMock()
    return player, mass


@pytest.mark.parametrize(
    ("stored", "legacy_cache", "expected_volume"),
    [
        # volume mapped to an AVR: the provider never sends volume commands, so the
        # cache entry expired, but the stored value must still be restored
        ({CONF_STORED_VOLUME: 100}, None, 100),
        ({CONF_STORED_VOLUME: 35}, [False, 80], 35),
        # stored before the volume moved out of the cache
        ({}, [True, 55], 55),
        ({}, None, DEFAULT_PLAYER_VOLUME),
    ],
)
async def test_setup_restores_volume_without_a_valid_cache_entry(
    stored: dict[str, object],
    legacy_cache: list[object] | None,
    expected_volume: int,
) -> None:
    """Reconnecting restores the last volume even after the cache entry expired."""
    player, mass = _player_for_volume_restore(stored, legacy_cache)

    with patch.object(player, "update_attributes"):
        await player.setup()

    player.client.mute.assert_not_called()
    player.client.volume_set.assert_awaited_once_with(expected_volume)
    mass.players.register_or_update.assert_awaited_once_with(player)
    assert stored[CONF_STORED_VOLUME] == expected_volume


async def test_volume_changed_on_the_player_is_stored() -> None:
    """A volume change made on the player itself (e.g. JiveLite) is kept for the next connect."""
    stored: dict[str, object] = {}
    player, mass = _player_for_volume_restore(stored, None)
    with patch.object(player, "update_attributes"), patch.object(player, "update_state"):
        await player.setup()
        mass.config.set_raw_player_config_value.reset_mock()
        event = SlimEvent(type=SlimEventType.PLAYER_UPDATED, player_id="p1")

        player.client.volume_level = 65
        player.handle_slim_event(event)
        assert stored[CONF_STORED_VOLUME] == 65

        player.handle_slim_event(event)
        mass.config.set_raw_player_config_value.assert_called_once()
