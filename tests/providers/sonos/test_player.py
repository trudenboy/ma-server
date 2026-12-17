"""Tests for the Sonos player connection/reconnect handling."""

import logging
from collections import deque
from collections.abc import Coroutine
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import ConnectionTimeoutError
from aiosonos.api.models import ContainerType, MusicService, PlaybackError
from aiosonos.api.models import PlayBackState as SonosPlayBackState
from aiosonos.const import EventType as SonosEventType
from aiosonos.const import PlaybackErrorEvent
from aiosonos.exceptions import CannotConnect, FailedCommand
from aiosonos.group import PlaybackActions
from music_assistant_models.auth import User, UserRole
from music_assistant_models.config_entries import PlayerConfig
from music_assistant_models.constants import PLAYER_CONTROL_NATIVE, PLAYER_CONTROL_NONE
from music_assistant_models.enums import (
    IdentifierType,
    ImageType,
    MediaType,
    PlaybackState,
    ProtocolRole,
    RepeatMode,
)
from music_assistant_models.errors import PlayerUnavailableError
from music_assistant_models.media_items import MediaItemImage
from music_assistant_models.player import DeviceInfo, OutputProtocol, PlayerMedia
from music_assistant_models.player_queue import PlayerQueue
from music_assistant_models.queue_item import QueueItem

from music_assistant.providers.sonos.player import SonosPlayer


def _make_player() -> tuple[SonosPlayer, MagicMock]:
    """Create a SonosPlayer with mocked connection dependencies."""
    player = SonosPlayer.__new__(SonosPlayer)
    mass = MagicMock()
    mass.closing = False
    mass.players.get_player.return_value = MagicMock()
    player.mass = mass
    player.logger = logging.getLogger("test.sonos.player")
    player._protocol_id = "sonos_player"
    player._player = None
    player._listen_task = None
    player.connected = False
    player.client = MagicMock()
    player.update_state = MagicMock()  # type: ignore[misc, method-assign]
    return player, mass


@pytest.mark.asyncio
async def test_connect_timeout_reschedules_reconnect() -> None:
    """Test a blackholed connection (timeout, not refused) still schedules a retry."""
    player, mass = _make_player()
    player.client.connect = AsyncMock(  # type: ignore[method-assign]
        side_effect=ConnectionTimeoutError("Connection timeout to host https://x:1443")
    )

    await player._connect(retry_on_fail=30)

    assert player._attr_available is False
    mass.call_later.assert_called_once()
    args, _ = mass.call_later.call_args
    assert args[0] == min(30 + 30, 3600)
    assert args[1] == player._connect


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_on_fail", [3590, 3600])
async def test_connect_timeout_caps_reconnect_delay(retry_on_fail: int) -> None:
    """Test repeated timeouts never increase the retry delay beyond one hour."""
    player, mass = _make_player()
    player.client.connect = AsyncMock(  # type: ignore[method-assign]
        side_effect=ConnectionTimeoutError("Connection timeout to host https://x:1443")
    )

    await player._connect(retry_on_fail=retry_on_fail)

    mass.call_later.assert_called_once()
    args, _ = mass.call_later.call_args
    assert args[0] == 3600
    assert args[1] == player._connect
    assert args[2] == 3600


@pytest.mark.asyncio
async def test_cancelled_connect_propagates_without_reconnecting() -> None:
    """Test cancellation during a connection attempt does not schedule a retry."""
    player, mass = _make_player()
    player.client.connect = AsyncMock(side_effect=asyncio.CancelledError())  # type: ignore[method-assign]

    with pytest.raises(asyncio.CancelledError):
        await player._connect(retry_on_fail=30)

    mass.call_later.assert_not_called()


@pytest.mark.asyncio
async def test_connect_during_shutdown_does_not_contact_player() -> None:
    """Test shutdown prevents a pending connection attempt from contacting the speaker."""
    player, mass = _make_player()
    mass.closing = True
    player.client.connect = AsyncMock(  # type: ignore[method-assign]
        side_effect=ConnectionTimeoutError("Connection timeout to host https://x:1443")
    )

    await player._connect(retry_on_fail=30)

    player.client.connect.assert_not_awaited()
    mass.call_later.assert_not_called()


@pytest.mark.asyncio
async def test_connect_timeout_without_retry_raises() -> None:
    """Test a connection failure without retry_on_fail still propagates."""
    player, mass = _make_player()
    player.client.connect = AsyncMock(  # type: ignore[method-assign]
        side_effect=ConnectionTimeoutError("Connection timeout to host https://x:1443")
    )

    with pytest.raises(ConnectionTimeoutError):
        await player._connect(retry_on_fail=0)

    mass.call_later.assert_not_called()


@pytest.mark.asyncio
async def test_connect_websocket_handshake_failure_reschedules_reconnect() -> None:
    """Test a websocket handshake failure also reschedules a retry."""
    player, mass = _make_player()
    player.client.connect = AsyncMock(  # type: ignore[method-assign]
        side_effect=CannotConnect(OSError("handshake failed"))
    )

    await player._connect(retry_on_fail=30)

    assert player._attr_available is False
    mass.call_later.assert_called_once()
