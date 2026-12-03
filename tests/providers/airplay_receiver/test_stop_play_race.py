"""Tests for the stop→play race in AirPlay Receiver session handling."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from music_assistant_models.errors import PlayerCommandFailed

from music_assistant.providers.airplay_receiver import AirPlayReceiverProvider


@pytest.fixture
def provider() -> MagicMock:
    """Create a mock provider + daemon with the real play-state handling bound to it."""
    mock = MagicMock()
    mock.logger = MagicMock()
    mock._first_volume_event_received = False
    mock._in_use_by_queue = "queue1"
    mock._active_player_id = "player1"
    mock._active_session_id = "session1"
    mock._pending_stop_task = None
    mock._get_target_player_id.return_value = "player1"
    mock._audio_source.uri = "airplay://source"
    mock._write_silence_to_unblock_stream = AsyncMock()
    mock._unpublish_mdns_service = AsyncMock()

    def _clear_active_player(cleared: MagicMock) -> None:
        cleared.active_player_id = None
        cleared.in_use_by_player = None
        cleared.active_session_id = None

    mock._clear_active_player.side_effect = _clear_active_player

    def _create_task(coro: Any) -> asyncio.Task[Any]:
        return asyncio.get_event_loop().create_task(coro)

    mock.mass.create_task.side_effect = _create_task

    def _start_playback(target_daemon: MagicMock, player_id: str) -> Any:
        return AirPlayReceiverProvider._start_playback(mock, target_daemon, player_id)

    mock._start_playback.side_effect = _start_playback
    return mock


def _handle(mock: MagicMock, play_state: str) -> None:
    AirPlayReceiverProvider._handle_play_state_change(mock, mock.daemon, play_state)


async def test_play_waits_for_inflight_stop(provider: MagicMock) -> None:
    """A quick stop→play bounce must not let the late stop kill the new stream."""
    events: list[str] = []
    stop_release = asyncio.Event()

    async def slow_stop(_player_id: str) -> None:
        await stop_release.wait()
        events.append("stop_done")

    async def play_media(_player_id: str, _media: str) -> None:
        events.append("play")

    provider.mass.players.cmd_stop = slow_stop
    provider.mass.player_queues.play_media = play_media

    _handle(provider, "stopped")
    _handle(provider, "playing")

    for _ in range(5):
        await asyncio.sleep(0)
    assert events == []

    stop_release.set()
    await asyncio.sleep(0.01)
    assert events == ["stop_done", "play"]
    assert provider.daemon.pending_stop_task is None


async def test_play_without_pending_stop_starts_immediately(provider: MagicMock) -> None:
    """A plain session start plays right away."""
    provider.daemon.in_use_by_player = None
    provider.mass.player_queues.play_media = AsyncMock()

    _handle(provider, "playing")
    await asyncio.sleep(0.01)

    provider.mass.player_queues.play_media.assert_awaited_once_with("player1", "airplay://source")


async def test_a_new_session_plays_on_the_receivers_own_player(provider: MagicMock) -> None:
    """A new session plays on the receiver's own player, not on one an earlier session moved to."""
    provider.daemon.in_use_by_player = None
    # left behind when shairport-sync restarted without ending the earlier session
    provider.daemon.active_player_id = "player2"
    provider.mass.player_queues.play_media = AsyncMock()

    _handle(provider, "playing")
    await asyncio.sleep(0.01)

    provider.mass.player_queues.play_media.assert_awaited_once_with("player1", "airplay://source")
    assert provider.daemon.active_player_id == "player1"


async def test_play_starts_on_the_player_the_connected_one_was_merged_into(
    provider: MagicMock,
) -> None:
    """A session on the receiver of a merged player plays on the player it went into."""
    provider.daemon.in_use_by_player = None
    provider.daemon.active_player_id = None
    provider.mass.players.resolve_player_id.side_effect = lambda player_id: (
        "player2" if player_id == "player1" else player_id
    )
    provider.mass.player_queues.play_media = AsyncMock()

    _handle(provider, "playing")
    await asyncio.sleep(0.01)

    provider.mass.player_queues.play_media.assert_awaited_once_with("player2", "airplay://source")
    assert provider.daemon.active_player_id == "player2"


async def test_play_proceeds_when_stop_fails(provider: MagicMock) -> None:
    """A failing stop must not block the new playback from starting."""
    provider.mass.players.cmd_stop = AsyncMock(side_effect=PlayerCommandFailed("boom"))
    provider.mass.player_queues.play_media = AsyncMock()

    _handle(provider, "stopped")
    _handle(provider, "playing")
    await asyncio.sleep(0.01)

    provider.mass.player_queues.play_media.assert_awaited_once_with("player1", "airplay://source")
