"""Unit tests for AirPlay player."""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.constants import PLAYER_CONTROL_NATIVE

from music_assistant.providers.airplay.constants import (
    CONF_IGNORE_VOLUME,
    CONF_STORED_VOLUME,
    CONF_STREAMING_MODE,
    RAOP_DISCOVERY_TYPE,
    STREAMING_MODE_AP2_COMPAT,
    STREAMING_MODE_AP2_NTP,
    STREAMING_MODE_AP2_PTP,
    STREAMING_MODE_AUTO,
    STREAMING_MODE_RAOP,
    StreamingProtocol,
)
from music_assistant.providers.airplay.player import AirPlayPlayer
from music_assistant.providers.airplay.provider import AirPlayProvider
from music_assistant.providers.airplay.stream_session import AirPlayStreamSession
from tests.common import use_player_registry

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant

# _airplay._tcp features bitmask with the AirPlay 2 feature bits set (bit 38/48).
AP2_FEATURES = "0x4A7FDFD5,0x3C177FDE"
# audioFormat bits as advertised in a receiver's /info format tables.
ALAC_44100_16 = 1 << 18
ALAC_44100_24 = 1 << 19
ALAC_48000_24 = 1 << 21


def _stub_raw_config(provider: MagicMock, stored: dict[str, object] | None = None) -> None:
    """Serve raw player config values from a dict instead of an (always truthy) mock."""
    values = stored if stored is not None else {}
    provider.mass.config.get_player_value.side_effect = lambda _player_id, key, default=None: (
        values.get(key, default)
    )
    provider.mass.config.get_protocol_value.side_effect = lambda _player_id, key, default=None: (
        values.get(key, default)
    )
    provider.mass.config.set_protocol_value.side_effect = lambda _player_id, key, value: (
        values.__setitem__(key, value)
    )


def _stub_volume_scaling(provider: MagicMock, min_volume: int = 0, max_volume: int = 100) -> None:
    """Apply the controller's real min/max volume scaling instead of a mock."""
    identity = (min_volume, max_volume) == (0, 100)
    provider.mass.players.scale_volume_to_device.side_effect = lambda _player_id, logical: (
        logical if identity else min_volume + (logical * (max_volume - min_volume)) // 100
    )
    provider.mass.players.scale_volume_from_device.side_effect = lambda _player_id, device: (
        device if identity else ((device - min_volume) * 100) // (max_volume - min_volume)
    )


@pytest.fixture
def airplay_player() -> AirPlayPlayer:
    """Create a basic AirPlayPlayer with mock defaults."""
    provider = MagicMock()
    _stub_raw_config(provider)
    _stub_volume_scaling(provider)
    return AirPlayPlayer(
        provider=provider,
        protocol_id="test_player",
        display_name="Test Player",
        address="127.0.0.1",
        manufacturer="Test Manufacturer",
        model="Test Model",
        raop_discovery_info=None,
        airplay_discovery_info=None,
    )


async def test_cold_restart_keeps_a_stream_published_while_it_was_stopping(
    airplay_player: AirPlayPlayer,
) -> None:
    """
    A cold restart only drops the stream it stopped, not one published meanwhile.

    Tearing a group session down awaits every member, which is long enough for a
    Sendspin bridge to take the speaker and publish its own stream. Dropping that
    reference would leave the start that follows with nothing to displace and a
    live process still on the speaker.
    """
    old_session = MagicMock()
    old_stream = MagicMock(running=True, superseded=False)
    old_stream.session = old_session
    old_session.can_replace = MagicMock(return_value=False)
    bridge_stream = MagicMock(running=True, superseded=False, session=None)

    async def _stop_session() -> None:
        # the bridge takes the speaker while the group teardown is still running
        airplay_player.stream = bridge_stream

    old_session.stop = AsyncMock(side_effect=_stop_session)
    airplay_player.stream = old_stream

    with (
        patch.object(airplay_player, "_get_sync_clients", return_value=[airplay_player]),
        patch.object(airplay_player, "_get_session_pcm_format", new_callable=AsyncMock),
        patch.object(airplay_player.mass.streams, "get_stream", MagicMock()),
        patch(
            "music_assistant.providers.airplay.player.AirPlayStreamSession",
            return_value=MagicMock(start=AsyncMock()),
        ),
    ):
        await airplay_player.play_media(MagicMock())

    assert airplay_player.stream is bridge_stream


def test_has_live_audio_ignores_a_stream_being_torn_down(
    airplay_player: AirPlayPlayer,
) -> None:
    """
    A clip cannot be mixed into a stream whose process is on its way out.

    The stream stays published until its teardown has the process off the
    receiver, so a clip armed against it would die with it instead of playing.
    """
    airplay_player._attr_playback_state = PlaybackState.PLAYING
    stream = MagicMock()
    stream.running = True
    stream.connected = True
    stream.superseded = False
    airplay_player.stream = stream
    assert airplay_player.has_live_audio is True

    stream.superseded = True

    assert airplay_player.has_live_audio is False


@pytest.mark.parametrize(
    ("manufacturer", "model", "expected"),
    [
        ("Apple", "MacBookPro18,3", False),
        ("Apple Inc.", "MacBook Air (MacBookAir10,1)", False),
        ("Apple", "iMac (iMac21,1)", False),
        ("Apple", "Mac mini (Mac16,11)", False),
        ("Apple", "Mac Pro (MacPro7,1)", False),
        ("Apple", "Mac Studio (Mac14,13)", False),
        ("Apple", "HomePod Mini", True),
        ("Apple", "Apple TV 4K", True),
        ("Acme", "Mac-compatible receiver", True),
    ],
)
def test_macos_devices_are_disabled_by_default(
    manufacturer: str, model: str, expected: bool
) -> None:
    """Macs are disabled by default without affecting other AirPlay receivers."""
    provider = MagicMock()
    player = AirPlayPlayer(
        provider=provider,
        protocol_id="test_player",
        display_name="Test Player",
        address="127.0.0.1",
        manufacturer=manufacturer,
        model=model,
        raop_discovery_info=None,
        airplay_discovery_info=None,
    )

    assert player.enabled_by_default is expected


@pytest.mark.parametrize(
    ("aiplay_properties", "raop_properties", "expected"),
    [
        ({b"flags": b"0x200"}, None, True),
        ({b"sf": b"0x201"}, None, True),
        ({b"flags": b"0x4"}, None, False),
        ({b"sf": b"0x8"}, None, True),
        ({b"flags": b"0x9"}, None, True),
        (None, {b"flags": "0x200"}, True),
        (None, {b"sf": b"0x201"}, True),
        (None, {b"flags": b"0x4"}, False),
        (None, {b"sf": b"0x8"}, True),
        (None, {b"flags": b"0x9"}, True),
        # Combined flags across discovery records should be OR-ed.
        ({b"sf": b"0x8"}, {b"sf": b"0x200"}, True),
        ({b"sf": b"0x200"}, {b"sf": b"0x8"}, True),
        ({b"flags": b"0x4"}, {b"flags": b"0x0"}, False),
        ({}, {}, False),
    ],
)
def test_requires_pin_pairing(
    airplay_player: AirPlayPlayer,
    aiplay_properties: dict[bytes, bytes] | None,
    raop_properties: dict[bytes, bytes] | None,
    expected: bool,
) -> None:
    """Test the _requires_pairing method of AirPlayPlayer."""
    if aiplay_properties is not None:
        aiplay_discovery_info = MagicMock()
        aiplay_discovery_info.properties = aiplay_properties
        airplay_player.airplay_discovery_info = aiplay_discovery_info
    if raop_properties is not None:
        raop_discovery_info = MagicMock()
        raop_discovery_info.properties = raop_properties
        airplay_player.raop_discovery_info = raop_discovery_info
    assert airplay_player._requires_pin_pairing() == expected


@pytest.mark.parametrize(
    ("aiplay_properties", "raop_properties", "expected"),
    [
        ({b"flags": b"0x80"}, None, True),
        ({b"sf": b"0x81"}, None, True),
        ({b"flags": b"0x4"}, None, False),
        ({b"sf": b"0x80"}, None, True),
        ({b"flags": b"0x90"}, None, True),
        ({b"flags": b"0x1000"}, None, False),
        (None, {b"flags": "0x80"}, True),
        (None, {b"sf": b"0x81"}, True),
        (None, {b"flags": b"0x4"}, False),
        (None, {b"sf": b"0x80"}, True),
        (None, {b"flags": b"0x90"}, True),
        ({}, {}, False),
    ],
)
def test_password_required(
    airplay_player: AirPlayPlayer,
    aiplay_properties: dict[bytes, bytes] | None,
    raop_properties: dict[bytes, bytes] | None,
    expected: bool,
) -> None:
    """Test the flags-based password announcements."""
    if aiplay_properties is not None:
        aiplay_discovery_info = MagicMock()
        aiplay_discovery_info.properties = aiplay_properties
        aiplay_discovery_info.decoded_properties = {}
        airplay_player.airplay_discovery_info = aiplay_discovery_info
    if raop_properties is not None:
        raop_discovery_info = MagicMock()
        raop_discovery_info.properties = raop_properties
        raop_discovery_info.decoded_properties = {}
        airplay_player.raop_discovery_info = raop_discovery_info
    assert airplay_player.password_required == expected


def test_build_streaming_pairing_uses_discovered_ipv4_address() -> None:
    """HAP pairing falls back to a discovered IPv4 address when playback uses IPv6."""
    provider = MagicMock()
    provider.dacp_id = "test_dacp"
    airplay_info = MagicMock()
    airplay_info.properties = {b"flags": b"0x80"}
    airplay_info.port = 7000
    player = AirPlayPlayer(
        provider=provider,
        protocol_id="test_player",
        display_name="Test Player",
        address="2001:db8::10",
        manufacturer="Apple",
        model="AppleTV",
        raop_discovery_info=None,
        airplay_discovery_info=airplay_info,
    )
    pairing_instance = MagicMock()

    with (
        patch(
            "music_assistant.providers.airplay.player.get_primary_ip_address_from_zeroconf",
            return_value="192.168.1.50",
        ),
        patch(
            "music_assistant.providers.airplay.pairing.AirPlayPairing",
            return_value=pairing_instance,
        ) as pairing_cls,
    ):
        result = player._build_streaming_pairing(StreamingProtocol.AIRPLAY2)

    assert result is pairing_instance
    assert pairing_cls.call_args.kwargs["address"] == "192.168.1.50"


def test_build_streaming_pairing_fails_without_ipv4_address() -> None:
    """HAP pairing reports an actionable error when discovery has no IPv4 address."""
    provider = MagicMock()
    provider.dacp_id = "test_dacp"
    airplay_info = MagicMock()
    airplay_info.properties = {b"flags": b"0x80"}
    airplay_info.port = 7000
    player = AirPlayPlayer(
        provider=provider,
        protocol_id="test_player",
        display_name="Test Player",
        address="2001:db8::10",
        manufacturer="Apple",
        model="AppleTV",
        raop_discovery_info=None,
        airplay_discovery_info=airplay_info,
    )

    with (
        patch(
            "music_assistant.providers.airplay.player.get_primary_ip_address_from_zeroconf",
            return_value="2001:db8::20",
        ),
        pytest.raises(PlayerCommandFailed, match="requires an IPv4"),
    ):
        player._build_streaming_pairing(StreamingProtocol.AIRPLAY2)


def test_a_device_without_an_airplay_record_takes_a_new_address_directly(
    airplay_player: AirPlayPlayer,
) -> None:
    """A device with only a _raop._tcp record serves no /info to ask, so it moves right away."""
    record = AsyncServiceInfo(
        RAOP_DISCOVERY_TYPE,
        f"001122334455@Test Player.{RAOP_DISCOVERY_TYPE}",
        addresses=[socket.inet_aton("192.168.1.60")],
        port=5000,
    )

    airplay_player.set_discovery_info(record, "Test Player")

    assert airplay_player.address == "192.168.1.60"
    assert (IdentifierType.IP_ADDRESS, "192.168.1.60") in airplay_player.identifiers
    cast("MagicMock", airplay_player.mass.create_task).assert_not_called()


def _raop_record(address: str) -> AsyncServiceInfo:
    return AsyncServiceInfo(
        RAOP_DISCOVERY_TYPE,
        f"001122334455@Test Player.{RAOP_DISCOVERY_TYPE}",
        addresses=[socket.inet_aton(address)],
        port=5000,
    )


@pytest.mark.parametrize(
    "lan_address",
    [
        "10.0.1.60",  # class A private range
        "172.20.1.60",  # class B private range
        "192.168.1.60",  # class C private range
    ],
)
def test_a_private_lan_address_replaces_an_ipv6_address(
    airplay_player: AirPlayPlayer, lan_address: str
) -> None:
    """A LAN address is not Docker: its IPv4 record must not be dropped."""
    airplay_player.address = "fde2:6c8d:f3f:4155::1"

    airplay_player.set_discovery_info(_raop_record(lan_address), "Test Player")

    assert airplay_player.address == lan_address


def test_a_docker_bridge_address_does_not_replace_a_routable_address(
    airplay_player: AirPlayPlayer,
) -> None:
    """Containerized devices advertising 172.17.x.x must not displace the real address."""
    airplay_player.address = "192.168.1.60"

    airplay_player.set_discovery_info(_raop_record("172.17.0.1"), "Test Player")

    assert airplay_player.address == "192.168.1.60"


@pytest.mark.asyncio
async def test_config_entries_include_ignore_volume(airplay_player: AirPlayPlayer) -> None:
    """The ignore_volume setting must be offered in the player config entries."""
    entries = await airplay_player.get_config_entries()
    assert any(entry.key == CONF_IGNORE_VOLUME for entry in entries)


@pytest.mark.asyncio
async def test_config_entries_preserve_raop_encryption_setting(
    airplay_player: AirPlayPlayer,
) -> None:
    """RAOP keeps its advanced encryption toggle with the secure default enabled."""
    entries = await airplay_player.get_config_entries()
    entry = next(entry for entry in entries if entry.key == CONF_ENCRYPTION)

    assert entry.default_value is True
    assert entry.hidden is False
    assert entry.advanced is True


@pytest.mark.asyncio
async def test_config_entries_sync_adjust_is_non_advanced(airplay_player: AirPlayPlayer) -> None:
    """AirPlay offers sync_adjust as a discoverable (non-advanced) setting."""
    entries = await airplay_player.get_config_entries()
    entry = next((entry for entry in entries if entry.key == CONF_SYNC_ADJUST), None)
    assert entry is not None
    # non-advanced so users can find it: it is the primary control for compensating
    # a device wired to a TV / AV receiver / amplifier that adds its own audio delay
    assert entry.advanced is False


def _set_discovery_info(
    player: AirPlayPlayer,
    *,
    raop: bool,
    airplay: bool,
    airplay_features: str | None = None,
) -> None:
    """
    Attach discovery mocks so the device advertises the given protocols.

    :param airplay_features: When set, the _airplay service advertises this
        ``features`` bitmask (e.g. to mark the device AirPlay 2 capable).
    """
    if raop:
        raop_info = MagicMock()
        raop_info.properties = {}
        raop_info.decoded_properties = {}
        player.raop_discovery_info = raop_info
    else:
        player.raop_discovery_info = None
    if airplay:
        airplay_info = MagicMock()
        airplay_info.properties = {}
        airplay_info.decoded_properties = {"features": airplay_features} if airplay_features else {}
        player.airplay_discovery_info = airplay_info
    else:
        player.airplay_discovery_info = None


def _make_apple_player() -> AirPlayPlayer:
    """Create an AirPlayPlayer that identifies as a genuine Apple device."""
    return AirPlayPlayer(
        provider=MagicMock(),
        protocol_id="test_player",
        display_name="Test Apple TV",
        address="127.0.0.1",
        manufacturer="Apple",
        model="Apple TV 4K",
        raop_discovery_info=None,
        airplay_discovery_info=None,
    )


# --- Streaming-mode escape hatch: entry visibility ---


@pytest.mark.asyncio
async def test_streaming_mode_offered_for_non_apple_airplay2(
    airplay_player: AirPlayPlayer,
) -> None:
    """A non-Apple AirPlay 2 device gets the streaming-mode pin with its own lanes."""
    _set_discovery_info(airplay_player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    entries = await airplay_player.get_config_entries()
    entry = next((entry for entry in entries if entry.key == CONF_STREAMING_MODE), None)
    assert entry is not None
    assert not entry.hidden
    assert entry.default_value == STREAMING_MODE_AUTO
    # advanced-only: it is a workaround, not a routine protocol choice
    assert entry.advanced is True
    values = [option.value for option in entry.options]
    # this device advertises RAOP too, so the legacy lane is on offer
    assert STREAMING_MODE_RAOP in values
    assert STREAMING_MODE_AP2_NTP in values


@pytest.mark.asyncio
async def test_streaming_mode_on_apple_offers_every_lane() -> None:
    """Apple devices get every lane they advertise, NTP timing included."""
    player = _make_apple_player()
    _set_discovery_info(player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    entries = await player.get_config_entries()
    entry = next((entry for entry in entries if entry.key == CONF_STREAMING_MODE), None)
    assert entry is not None
    values = [option.value for option in entry.options]
    assert values == [
        STREAMING_MODE_AUTO,
        STREAMING_MODE_AP2_PTP,
        STREAMING_MODE_AP2_NTP,
        STREAMING_MODE_AP2_COMPAT,
        STREAMING_MODE_RAOP,
    ]


@pytest.mark.asyncio
async def test_streaming_mode_hidden_for_raop_only(airplay_player: AirPlayPlayer) -> None:
    """A RAOP-only device has no alternative lane to pin, so the entry is hidden."""
    _set_discovery_info(airplay_player, raop=True, airplay=False)
    entries = await airplay_player.get_config_entries()
    entry = next((entry for entry in entries if entry.key == CONF_STREAMING_MODE), None)
    assert entry is not None
    assert entry.hidden


@pytest.mark.asyncio
async def test_streaming_mode_lanes_for_airplay2_only(airplay_player: AirPlayPlayer) -> None:
    """
    An AirPlay-2-only device offers the AirPlay 2 lanes but no RAOP.

    This is the class the entry exists for: video-class TVs with no _raop
    service and a PTP advertisement their stack never honors need the NTP
    lane as their only escape.
    """
    _set_discovery_info(airplay_player, raop=False, airplay=True, airplay_features=AP2_FEATURES)
    entries = await airplay_player.get_config_entries()
    entry = next((entry for entry in entries if entry.key == CONF_STREAMING_MODE), None)
    assert entry is not None
    values = [option.value for option in entry.options]
    assert STREAMING_MODE_AP2_NTP in values
    assert STREAMING_MODE_RAOP not in values


# --- Protocol resolution ---


@pytest.mark.parametrize(
    ("airplay_props", "raop_props", "expected"),
    [
        # devices advertising the AirPlay 2 feature bits get AirPlay 2
        ({"features": AP2_FEATURES}, {}, StreamingProtocol.AIRPLAY2),
        # the _raop ft field is used as fallback when _airplay lacks features
        ({}, {"ft": "0x445F8A00,0x1C340"}, StreamingProtocol.AIRPLAY2),
        # legacy receivers without the AirPlay 2 feature bits stay on RAOP
        ({"features": "0x5A7FFFF7"}, {}, StreamingProtocol.RAOP),
        # no features advertised at all: RAOP (safe legacy default)
        ({}, {}, StreamingProtocol.RAOP),
    ],
)
def test_protocol_resolution_follows_capability(
    airplay_props: dict[str, str], raop_props: dict[str, str], expected: StreamingProtocol
) -> None:
    """Without the force toggle, protocol resolution follows the advertised AirPlay 2 bits."""
    raop_info = MagicMock()
    raop_info.decoded_properties = raop_props
    airplay_info = MagicMock()
    airplay_info.decoded_properties = airplay_props
    player = AirPlayPlayer(
        provider=MagicMock(),
        protocol_id="test_player",
        display_name="Test Player",
        address="127.0.0.1",
        manufacturer="Test Manufacturer",
        model="Test Model",
        raop_discovery_info=raop_info,
        airplay_discovery_info=airplay_info,
    )
    _configure_player(player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})
    assert player.protocol == expected


def test_protocol_resolution_airplay_service_only() -> None:
    """A device advertising only the _airplay service is AirPlay 2 even without features."""
    airplay_info = MagicMock()
    airplay_info.decoded_properties = {}
    player = AirPlayPlayer(
        provider=MagicMock(),
        protocol_id="test_player",
        display_name="Test Player",
        address="127.0.0.1",
        manufacturer="Test Manufacturer",
        model="Test Model",
        raop_discovery_info=None,
        airplay_discovery_info=airplay_info,
    )
    _configure_player(player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})
    assert player.protocol == StreamingProtocol.AIRPLAY2


def test_raop_mode_resolves_to_raop_on_non_apple_airplay2(airplay_player: AirPlayPlayer) -> None:
    """The RAOP mode on an eligible device forces RAOP for both resolution and stream args."""
    _set_discovery_info(airplay_player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_RAOP})
    assert airplay_player.protocol == StreamingProtocol.RAOP
    assert airplay_player.protocol_override == StreamingProtocol.RAOP


def test_raop_mode_applies_on_apple_with_raop_service() -> None:
    """The RAOP escape hatch works on an Apple device that advertises _raop."""
    player = _make_apple_player()
    _set_discovery_info(player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    _configure_player(player, {CONF_STREAMING_MODE: STREAMING_MODE_RAOP})
    assert player.protocol == StreamingProtocol.RAOP
    assert player.protocol_override == StreamingProtocol.RAOP


def test_ntp_mode_applies_on_apple_airplay2() -> None:
    """The NTP timing pin works on an Apple device, on the AirPlay 2 protocol."""
    player = _make_apple_player()
    _set_discovery_info(player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    _configure_player(player, {CONF_STREAMING_MODE: STREAMING_MODE_AP2_NTP})
    assert player.streaming_mode == STREAMING_MODE_AP2_NTP
    assert player.protocol == StreamingProtocol.AIRPLAY2
    assert player.protocol_override is None


@pytest.mark.parametrize(
    ("stored_mode", "is_local_shairport", "expected"),
    [
        # nqptp on this host holds the PTP ports, so Automatic takes the compat lane
        (STREAMING_MODE_AUTO, True, STREAMING_MODE_AP2_COMPAT),
        # an explicit pin still wins
        (STREAMING_MODE_AP2_NTP, True, STREAMING_MODE_AP2_NTP),
        (STREAMING_MODE_AUTO, False, STREAMING_MODE_AUTO),
    ],
)
def test_local_shairport_defaults_to_compat_mode(
    stored_mode: str, is_local_shairport: bool, expected: str
) -> None:
    """Automatic resolves to compatibility mode for an AirPlay 2 shairport-sync on this host."""
    player = AirPlayPlayer(
        provider=MagicMock(),
        protocol_id="test_player",
        display_name="Shairport",
        address="192.168.1.10",
        manufacturer="Unknown",
        model="ShairportSync",
        raop_discovery_info=None,
        airplay_discovery_info=None,
        is_local_shairport=is_local_shairport,
    )
    _set_discovery_info(player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    _configure_player(player, {CONF_STREAMING_MODE: stored_mode})
    assert player.streaming_mode == expected


@pytest.mark.parametrize(
    ("stored_config", "expected"),
    [
        # no credentials at all: pairing is required before the player is usable
        ({}, True),
        # a legacy RAOP pairing keeps the player usable after the device
        # resolves to AirPlay 2 (the binary streams RAOP-compat with the secret)
        ({CONF_RAOP_CREDENTIALS: "clientid:secret"}, False),
        # AirPlay 2 credentials obviously suffice as well
        ({CONF_AIRPLAY_CREDENTIALS: "a" * 192}, False),
    ],
)
def test_needs_setup_accepts_credentials_for_either_protocol(
    airplay_player: AirPlayPlayer, stored_config: dict[str, str], expected: bool
) -> None:
    """A PIN-pairing device needs setup only when no credentials are stored at all."""
    # PIN-required device that resolves to AirPlay 2 (Apple TV-like)
    airplay_info = MagicMock()
    airplay_info.properties = {b"flags": b"0x8"}
    airplay_info.decoded_properties = {"features": "0x4A7FDFD5,0x3C177FDE"}
    airplay_player.airplay_discovery_info = airplay_info
    # credentials now live in the player's setup_data, read via get_setup_value
    airplay_player.get_setup_value = (  # type: ignore[method-assign]
        lambda key, default=None: stored_config.get(key, default)
    )
    assert airplay_player.needs_setup is expected


# --- Hi-res playback tests ---


def _configure_player(player: AirPlayPlayer, values: dict[str, object]) -> None:
    """Stub the player config to return the given values."""
    player.config.get_value.side_effect = (  # type: ignore[attr-defined]
        lambda key, default=None: values.get(key, default)
    )


@pytest.mark.parametrize(
    ("advertised_audio_formats", "streaming_mode", "airplay2_capable", "expected"),
    [
        # both 24-bit rates listed (Apple TV, HomePod)
        (ALAC_44100_24 | ALAC_48000_24, STREAMING_MODE_AUTO, True, [(44100, 24), (48000, 24)]),
        # one 24-bit rate listed (Shairport Sync): both, the stream converts to it
        (ALAC_44100_16 | ALAC_48000_24, STREAMING_MODE_AUTO, True, [(44100, 24), (48000, 24)]),
        # the RAOP mode cannot do 24-bit: falls back to the 16-bit base
        (ALAC_44100_24, STREAMING_MODE_RAOP, True, [(44100, 16)]),
        # the compatibility mode streams through the 16-bit RAOP flow
        (ALAC_44100_24, STREAMING_MODE_AP2_COMPAT, True, [(44100, 16)]),
        # a receiver that streams RAOP never gets 24-bit, whatever it advertises
        (ALAC_44100_24, STREAMING_MODE_AUTO, False, [(44100, 16)]),
        # only 16-bit advertised: the 16-bit default
        (ALAC_44100_16, STREAMING_MODE_AUTO, True, [(44100, 16)]),
        # nothing advertised (unreachable device or no format tables)
        (0, STREAMING_MODE_AUTO, True, [(44100, 16)]),
    ],
)
def test_hires_supported_sample_rates(
    airplay_player: AirPlayPlayer,
    advertised_audio_formats: int,
    streaming_mode: str,
    airplay2_capable: bool,
    expected: list[tuple[int, int]],
) -> None:
    """The formats the device advertises drive the advertised sample rates."""
    _set_discovery_info(
        airplay_player,
        raop=True,
        airplay=True,
        airplay_features=AP2_FEATURES if airplay2_capable else None,
    )
    airplay_player.advertised_audio_formats = advertised_audio_formats
    _configure_player(airplay_player, {CONF_STREAMING_MODE: streaming_mode})
    assert airplay_player.get_supported_sample_rates() == expected


def test_hires_disabled_in_compatibility_mode(airplay_player: AirPlayPlayer) -> None:
    """A hi-res device pinned to compatibility mode drops back to the 16-bit base."""
    _set_discovery_info(airplay_player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    airplay_player.advertised_audio_formats = ALAC_44100_24
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_AP2_COMPAT})

    # the compat lanes keep reporting AirPlay 2, so the protocol alone cannot gate hi-res
    assert airplay_player.protocol == StreamingProtocol.AIRPLAY2
    assert airplay_player.hires_playback_enabled is False
    assert airplay_player.get_supported_sample_rates() == [(44100, 16)]

    session_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=48000, bit_depth=32
    )
    assert airplay_player.get_stream_pcm_format(session_format) == AIRPLAY_PCM_FORMAT


def test_get_stream_pcm_format_hires(airplay_player: AirPlayPlayer) -> None:
    """For a 24-bit capable device the stream format is 24-bit in a s32le container."""
    _set_discovery_info(airplay_player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    airplay_player.advertised_audio_formats = ALAC_44100_24 | ALAC_48000_24
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})

    session_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=48000, bit_depth=32
    )
    stream_format = airplay_player.get_stream_pcm_format(session_format)
    # the binary expects raw s32le on stdin for --bitdepth 24
    assert stream_format.content_type == ContentType.PCM_S32LE
    assert stream_format.sample_rate == 48000
    assert stream_format.bit_depth == 24

    # an unsupported session rate falls back to the 44.1 kHz base
    session_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=96000, bit_depth=32
    )
    stream_format = airplay_player.get_stream_pcm_format(session_format)
    assert stream_format.sample_rate == 44100
    assert stream_format.bit_depth == 24


def test_get_stream_pcm_format_listed_rate_only(airplay_player: AirPlayPlayer) -> None:
    """A receiver that lists 48 kHz 24-bit only gets 44.1 kHz audio at 48 kHz."""
    _set_discovery_info(airplay_player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    airplay_player.advertised_audio_formats = ALAC_44100_16 | ALAC_48000_24
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})

    session_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=44100, bit_depth=32
    )
    stream_format = airplay_player.get_stream_pcm_format(session_format)
    assert stream_format.sample_rate == 48000
    assert stream_format.bit_depth == 24

    # a listed session rate passes through
    session_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=48000, bit_depth=32
    )
    assert airplay_player.get_stream_pcm_format(session_format).sample_rate == 48000


def test_get_stream_pcm_format_default(airplay_player: AirPlayPlayer) -> None:
    """Without a 24-bit capable device the stream format is the 44.1/16 default."""
    _set_discovery_info(airplay_player, raop=True, airplay=True)
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})
    session_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=48000, bit_depth=32
    )
    assert airplay_player.get_stream_pcm_format(session_format) == AIRPLAY_PCM_FORMAT


def _make_hires_player(
    manufacturer: str,
    model: str,
    stored_toggle: bool | None = None,
    advertised_audio_formats: int = ALAC_44100_24,
) -> AirPlayPlayer:
    """Create an AirPlay 2 player with the given device identity and listed formats."""
    provider = MagicMock()
    _stub_raw_config(provider, {} if stored_toggle is None else {CONF_ENABLE_HIRES: stored_toggle})
    player = AirPlayPlayer(
        provider=provider,
        player_id="test_player",
        display_name="Test Player",
        address="127.0.0.1",
        manufacturer=manufacturer,
        model=model,
        raop_discovery_info=None,
        airplay_discovery_info=None,
    )
    _set_discovery_info(player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    player.advertised_audio_formats = advertised_audio_formats
    _configure_player(player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})
    return player


@pytest.mark.parametrize(
    ("manufacturer", "model", "expected"),
    [
        ("Apple", "HomePod 2", False),
        ("Apple", "HomePod", False),
        ("Apple", "Apple TV 4K Gen2", True),
        ("Sonos", "Era 300", True),
    ],
)
def test_hires_toggle_default_per_device(manufacturer: str, model: str, expected: bool) -> None:
    """The 24-bit toggle defaults off for HomePods and on for everything else."""
    player = _make_hires_player(manufacturer, model)
    assert player.hires_playback_enabled is expected


@pytest.mark.parametrize(
    ("manufacturer", "model", "stored", "expected"),
    [
        ("Apple", "HomePod 2", True, True),
        ("Apple", "Apple TV 4K Gen2", False, False),
    ],
)
def test_hires_toggle_override(manufacturer: str, model: str, stored: bool, expected: bool) -> None:
    """A user-set 24-bit toggle overrides the per-device default."""
    player = _make_hires_player(manufacturer, model, stored_toggle=stored)
    assert player.hires_playback_enabled is expected


def test_hires_toggle_for_a_receiver_listing_no_24_bit() -> None:
    """24-bit stays off for a receiver that lists none, until switched on by hand."""
    player = _make_hires_player("JBL", "MA9100HP", advertised_audio_formats=0)
    assert player.hires_playback_enabled is False
    assert player.get_supported_sample_rates() == [(44100, 16)]

    player = _make_hires_player("JBL", "MA9100HP", stored_toggle=True, advertised_audio_formats=0)
    assert player.hires_playback_enabled is True
    assert player.get_supported_sample_rates() == [(44100, 24), (48000, 24)]


@pytest.mark.asyncio
async def test_hires_toggle_config_entry_visibility(airplay_player: AirPlayPlayer) -> None:
    """The 24-bit entry is shown on the AirPlay 2 route, on when 24-bit is listed."""
    _set_discovery_info(airplay_player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})

    # shown without a listed 24-bit format, so it can be switched on by hand
    airplay_player.advertised_audio_formats = ALAC_44100_16
    entries = await airplay_player.get_config_entries()
    hires_entry = next(entry for entry in entries if entry.key == CONF_ENABLE_HIRES)
    assert hires_entry.hidden is False
    assert hires_entry.default_value is False

    airplay_player.advertised_audio_formats = ALAC_44100_24
    entries = await airplay_player.get_config_entries()
    hires_entry = next(entry for entry in entries if entry.key == CONF_ENABLE_HIRES)
    assert hires_entry.hidden is False
    assert hires_entry.default_value is True
    # flipping the toggle must restart an active stream to take effect
    assert hires_entry.requires_reload is True

    # always part of the entry list (so a stored value survives the config
    # parse at registration), but hidden on a route that cannot carry 24-bit
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_RAOP})
    entries = await airplay_player.get_config_entries()
    hires_entry = next(entry for entry in entries if entry.key == CONF_ENABLE_HIRES)
    assert hires_entry.hidden is True


@pytest.mark.asyncio
async def test_session_pcm_format_selection(airplay_player: AirPlayPlayer) -> None:
    """AirPlay delegates the complete session format decision to the shared selector."""
    selected_format = AudioFormat(
        content_type=ContentType.PCM_S24LE,
        sample_rate=48000,
        bit_depth=24,
    )
    streams_audio = cast("MagicMock", airplay_player.mass.streams.audio)
    streams_audio.select_flow_pcm_format = AsyncMock(return_value=selected_format)
    cast("MagicMock", airplay_player.mass.player_queues.get).return_value = None
    media = MagicMock()
    media.source_id = "queue1"
    media.queue_item_id = "item1"
    queue_item = MagicMock()
    queue_item.streamdetails.audio_format.sample_rate = 48000
    airplay_player.mass.player_queues.get_item.return_value = queue_item  # type: ignore[attr-defined]
    sync_clients = [airplay_player, airplay_player]

    fmt = await airplay_player._get_session_pcm_format(sync_clients, media)

    assert fmt is selected_format
    streams_audio.select_flow_pcm_format.assert_awaited_once_with(
        airplay_player,
        start_streamdetails=queue_item.streamdetails,
        crossfade_enabled=False,
        overlay_active=False,
        fallback_sample_rate=AIRPLAY_PCM_FORMAT.sample_rate,
        output_players=sync_clients,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("normalization_mode", "expected_content_type", "expected_bit_depth"),
    [
        (VolumeNormalizationMode.DISABLED, ContentType.PCM_S24LE, 24),
        (VolumeNormalizationMode.MEASUREMENT_ONLY, ContentType.PCM_F32LE, 32),
    ],
)
async def test_session_pcm_format_selects_processing_depth(
    airplay_player: AirPlayPlayer,
    normalization_mode: VolumeNormalizationMode,
    expected_content_type: ContentType,
    expected_bit_depth: int,
) -> None:
    """An AirPlay session only uses float PCM when processing needs headroom."""
    _set_discovery_info(airplay_player, raop=True, airplay=True, airplay_features=AP2_FEATURES)
    airplay_player.advertised_audio_formats = ALAC_48000_24
    _configure_player(airplay_player, {CONF_STREAMING_MODE: STREAMING_MODE_AUTO})
    airplay_player.mass.streams.audio = StreamsAudio(airplay_player.mass)
    cast("MagicMock", airplay_player.mass.config.get_player_dsp_config).return_value = MagicMock(
        enabled=False
    )
    cast(
        "MagicMock", airplay_player.mass.streams.get_crossfade_mode
    ).return_value = CrossfadeMode.DISABLED

    streamdetails = MagicMock()
    streamdetails.audio_format = AudioFormat(
        content_type=ContentType.FLAC,
        sample_rate=48000,
        bit_depth=24,
    )
    # nothing was decoded on our behalf here, and a MagicMock attribute would
    # otherwise stand in for a real handoff format
    streamdetails.decoded_audio_format = None
    streamdetails.media_type = MediaType.TRACK
    streamdetails.volume_normalization_mode = normalization_mode
    queue_item = MagicMock(streamdetails=streamdetails)
    queue = MagicMock(crossfade_enabled=False, overlay_enabled=False, overlay_source=None)
    cast("MagicMock", airplay_player.mass.player_queues.get).return_value = queue
    cast("MagicMock", airplay_player.mass.player_queues.get_item).return_value = queue_item
    media = MagicMock(source_id="queue1", queue_item_id="item1", media_type=MediaType.TRACK)

    fmt = await airplay_player._get_session_pcm_format([airplay_player], media)

    assert fmt.content_type == expected_content_type
    assert fmt.sample_rate == 48000
    assert fmt.bit_depth == expected_bit_depth


@pytest.mark.asyncio
async def test_config_entries_include_ignore_volume(airplay_player: AirPlayPlayer) -> None:
    """The ignore_volume setting must be offered in the player config entries."""
    entries = await airplay_player.get_config_entries()
    assert any(entry.key == CONF_IGNORE_VOLUME for entry in entries)


@pytest.mark.parametrize(
    ("manufacturer", "model", "expected"),
    [
        # AirPlay 2 preferred models get AirPlay 2, even when RAOP is advertised
        ("AirPlay", "JBL BAR 1300", StreamingProtocol.AIRPLAY2),
        ("AirPlay", "JBL Charge 5 Wi-Fi", StreamingProtocol.AIRPLAY2),
        # other devices advertising both protocols default to RAOP
        ("Test Manufacturer", "Test Model", StreamingProtocol.RAOP),
    ],
)
def test_auto_protocol_selection(
    manufacturer: str, model: str, expected: StreamingProtocol
) -> None:
    """Automatic protocol selection prefers AirPlay 2 for known AP2-preferred models."""
    player = AirPlayPlayer(
        provider=MagicMock(),
        player_id="test_player",
        display_name="Test Player",
        address="127.0.0.1",
        manufacturer=manufacturer,
        model=model,
        raop_discovery_info=MagicMock(),
        airplay_discovery_info=MagicMock(),
    )
    assert player._get_protocol_for_config_value(0) == expected


# --- Volume and Mute tests ---


def _setup_running_stream(player: AirPlayPlayer) -> AsyncMock:
    """Attach a mock running stream to the player and return the send_cli_command mock."""
    stream = MagicMock()
    stream.running = True
    # every streaming player has a session; this one is playing, not parked
    stream.session = MagicMock(parked=False)
    send_cmd = AsyncMock()
    stream.send_cli_command = send_cmd
    player.stream = stream
    return send_cmd


@pytest.mark.asyncio
async def test_volume_mute_sends_zero(airplay_player: AirPlayPlayer) -> None:
    """Muting with a running stream should send VOLUME=0."""
    send_cmd = _setup_running_stream(airplay_player)
    airplay_player._attr_volume_level = 75

    await airplay_player.volume_mute(True)

    send_cmd.assert_called_once_with("VOLUME=0")
    assert airplay_player._attr_volume_muted is True


@pytest.mark.asyncio
async def test_volume_set_skipped_while_muted(airplay_player: AirPlayPlayer) -> None:
    """Volume changes while muted should NOT send a CLI command."""
    send_cmd = _setup_running_stream(airplay_player)
    airplay_player._attr_volume_muted = True

    await airplay_player.volume_set(60)

    send_cmd.assert_not_called()
    assert airplay_player._attr_volume_level == 60


@pytest.mark.asyncio
async def test_volume_set_records_level_before_sending(airplay_player: AirPlayPlayer) -> None:
    """A resync reading the level mid-send must observe the new volume, not the old one."""
    send_cmd = _setup_running_stream(airplay_player)
    airplay_player._attr_volume_level = 20
    observed: list[int | None] = []

    async def read_level_while_sending(_command: str) -> bool:
        # stands in for the connect-time volume resync, which reads the player's
        # level while this send is still suspended
        await asyncio.sleep(0)
        observed.append(airplay_player.volume_level)
        return True

    send_cmd.side_effect = read_level_while_sending

    await airplay_player.volume_set(80)

    assert observed == [80]
    assert airplay_player.volume_level == 80


@pytest.mark.asyncio
async def test_volume_set_records_level_when_the_send_fails(
    airplay_player: AirPlayPlayer,
) -> None:
    """A dropped command must not lose the requested level; the resync repairs the device."""
    send_cmd = _setup_running_stream(airplay_player)
    send_cmd.return_value = False
    airplay_player._attr_volume_level = 20

    await airplay_player.volume_set(80)

    send_cmd.assert_awaited_once_with("VOLUME=80")
    assert airplay_player.volume_level == 80


@pytest.mark.asyncio
async def test_volume_unmute_restores_volume(airplay_player: AirPlayPlayer) -> None:
    """Unmuting with a running stream should send VOLUME={current_volume}."""
    send_cmd = _setup_running_stream(airplay_player)
    airplay_player._attr_volume_level = 42
    airplay_player._attr_volume_muted = True

    await airplay_player.volume_mute(False)

    send_cmd.assert_called_once_with("VOLUME=42")
    assert airplay_player._attr_volume_muted is False


@pytest.mark.asyncio
async def test_volume_mute_no_stream(airplay_player: AirPlayPlayer) -> None:
    """Muting without a running stream should update state without CLI commands."""
    airplay_player.stream = None

    with patch.object(AirPlayPlayer, "update_state") as mock_update:
        await airplay_player.volume_mute(True)

        assert airplay_player._attr_volume_muted is True
        mock_update.assert_called_once()


def _attach_to_player(
    protocol: AirPlayPlayer,
    own: object | None = None,
    controls: dict[str, object] | None = None,
) -> MagicMock:
    """
    Attach the protocol to a player mock that resolves its controls like Player does.

    :param protocol: The AirPlay protocol to attach.
    :param own: The own (native) protocol of the player, if any.
    :param controls: Other attached protocols of the player, by id.
    """
    player = MagicMock(spec=Player)
    player.player_id = "pl0123456789ab"
    lookup = {PLAYER_CONTROL_NATIVE: own, protocol.protocol_id: protocol, **(controls or {})}
    player.get_control_protocol.side_effect = lookup.get
    protocol.set_player(player)
    return player


def test_can_group_with_skips_protocols_that_wait_for_their_player(
    airplay_player: AirPlayPlayer,
) -> None:
    """Only AirPlay protocols that are attached to a player are offered as group members."""
    attached = MagicMock(protocol_id="attached", available=True)
    waiting = MagicMock(protocol_id="waiting", available=True, player=None)
    offline = MagicMock(protocol_id="offline", available=False)
    provider = cast("MagicMock", airplay_player.provider)
    provider.get_players.return_value = [airplay_player, attached, waiting, offline]

    assert airplay_player.can_group_with == {"attached"}


def test_owns_volume_true_while_not_attached(airplay_player: AirPlayPlayer) -> None:
    """A protocol without a player has no other interface to defer to."""
    assert airplay_player.owns_volume is True


@pytest.mark.parametrize("owned", [True, False])
def test_owns_volume_is_what_its_player_says_of_this_output(
    airplay_player: AirPlayPlayer, owned: bool
) -> None:
    """While attached, the player tells whether this output owns the volume."""
    player = _attach_to_player(airplay_player)
    player.output_owns_volume.return_value = owned

    assert airplay_player.owns_volume is owned
    # asked for this protocol as the rendering output
    player.output_owns_volume.assert_called_once_with(airplay_player.protocol_id)


@pytest.mark.parametrize(
    ("domain", "role", "level", "airplay_volume"),
    [
        # a whole percent can land a WiiM on its next level up, so its level goes out below it
        ("wiim", ProtocolRole.NATIVE, 7, -27.975),
        ("wiim", ProtocolRole.NATIVE, 1, -29.775),
        ("bose_soundtouch", ProtocolRole.NATIVE, 7, -27.9),
        # a generic LinkPlay speaker (an Edifier) the wiim provider only controls returns to
        # its last AirPlay level, 100 after a power cut, and has the steps of a WiiM
        ("wiim", ProtocolRole.CONTROL, 7, -27.975),
        ("wiim", ProtocolRole.CONTROL, 20, -24.075),
        # below the AirPlay scale there is only mute
        ("wiim", ProtocolRole.NATIVE, 0, -144.0),
        ("wiim", ProtocolRole.CONTROL, 0, -144.0),
        ("bose_soundtouch", ProtocolRole.NATIVE, 0, -144.0),
    ],
)
def test_native_start_volume_is_the_level_of_a_device_that_sets_its_own(
    airplay_player: AirPlayPlayer,
    domain: str,
    role: ProtocolRole,
    level: int,
    airplay_volume: float,
) -> None:
    """A WiiM or Bose SoundTouch whose native protocol owns the volume starts at that level."""
    parent = _attach_to_native_parent(airplay_player, domain, volume_level=7)

    assert airplay_player.native_start_volume == 7
    parent.volume_control_for_output.assert_called_once_with(airplay_player.player_id)


def test_native_start_volume_is_none_for_a_device_that_keeps_its_own_level(
    airplay_player: AirPlayPlayer,
) -> None:
    """A device not known to set a level of its own, such as a MusicCast receiver, gets none."""
    _attach_to_native_parent(airplay_player, "musiccast")

    assert airplay_player.native_start_volume is None


@pytest.mark.parametrize("control", ["test_player", "dlna_player", "media_player.amplifier"])
def test_native_start_volume_is_none_when_the_native_protocol_does_not_own_the_volume(
    airplay_player: AirPlayPlayer, control: str
) -> None:
    """The level of any other control is not the level of the device itself."""
    parent = _attach_to_native_parent(airplay_player, "wiim")
    parent.volume_control_for_output.return_value = control

    assert airplay_player.native_start_volume is None


def test_native_start_volume_is_none_while_the_player_is_muted(
    airplay_player: AirPlayPlayer,
) -> None:
    """A muted player is not handed a level that would make it heard."""
    parent = _attach_to_native_parent(airplay_player, "wiim")
    parent.volume_muted = True

    assert airplay_player.native_start_volume is None


@pytest.mark.parametrize("parent_id", [None, "gone"])
def test_native_start_volume_is_none_while_not_attached(
    airplay_player: AirPlayPlayer, parent_id: str | None
) -> None:
    """A protocol without a (resolvable) parent has no native protocol to take a level from."""
    airplay_player.mass.players.get_player.return_value = None  # type: ignore[attr-defined]
    airplay_player.set_protocol_parent_id(parent_id)

    assert airplay_player.native_start_volume is None


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        # a level commanded after the moment, on the native scale of the device
        ((1, 101.0), (-29.775, 101.0)),
        ((0, 101.0), (-144.0, 101.0)),
        # a level commanded before the moment, or none at all
        ((1, 99.0), None),
        (None, None),
    ],
)
def test_commanded_start_volume_is_the_level_of_a_volume_command_given_since(
    airplay_player: AirPlayPlayer,
    target: tuple[int, float] | None,
    expected: tuple[float, float] | None,
) -> None:
    """A volume command given after the native level was read is the level to start at."""
    player = _attach_to_player(
        airplay_player, own=_native_protocol("wiim", volume_level=75, role=ProtocolRole.CONTROL)
    )
    player.volume_control_for_output.return_value = PLAYER_CONTROL_NATIVE
    player.extra_data = {} if target is None else {ATTR_VOLUME_TARGET: target}

    commanded = airplay_player.commanded_start_volume(100.0)

    if expected is None:
        assert commanded is None
    else:
        assert commanded is not None
        assert commanded[0] == pytest.approx(expected[0])
        assert commanded[1] == expected[1]


def test_commanded_start_volume_keeps_to_the_volume_limits_of_the_player(
    airplay_player: AirPlayPlayer,
) -> None:
    """
    The commanded level is logical, so it goes out within the limits of the player.

    With a maximum of 40, a command of 50 sets the device to 20, as the command itself does.
    """
    _stub_volume_scaling(cast("MagicMock", airplay_player.provider), max_volume=40)
    player = _attach_to_player(
        airplay_player, own=_native_protocol("wiim", volume_level=75, role=ProtocolRole.CONTROL)
    )
    player.volume_control_for_output.return_value = PLAYER_CONTROL_NATIVE
    player.extra_data = {ATTR_VOLUME_TARGET: (50, 101.0)}

    commanded = airplay_player.commanded_start_volume(100.0)

    assert commanded is not None
    assert commanded[0] == pytest.approx(-24.075)


def test_commanded_start_volume_is_none_without_a_native_start_level(
    airplay_player: AirPlayPlayer,
) -> None:
    """A device not known to set a level of its own gets no commanded start level either."""
    player = _attach_to_player(airplay_player, own=_native_protocol("musiccast"))
    player.volume_control_for_output.return_value = PLAYER_CONTROL_NATIVE
    player.extra_data = {ATTR_VOLUME_TARGET: (1, 101.0)}

    assert airplay_player.commanded_start_volume(100.0) is None


async def test_refresh_native_start_volume_reads_the_level_of_the_device_afresh(
    airplay_player: AirPlayPlayer,
) -> None:
    """The protocol a session starts at the level of reads it from the device first."""
    native = _native_protocol("wiim", role=ProtocolRole.CONTROL)
    native.refresh_volume = AsyncMock()
    player = _attach_to_player(airplay_player, own=native)
    player.volume_control_for_output.return_value = PLAYER_CONTROL_NATIVE

    await airplay_player.refresh_native_start_volume()

    native.refresh_volume.assert_awaited_once_with()


@pytest.mark.parametrize(
    ("domain", "control"),
    [
        # a device not known to set a level of its own does not start at the native level
        ("musiccast", PLAYER_CONTROL_NATIVE),
        # nor does one whose native protocol does not own the volume of this output
        ("wiim", "dlna_player"),
    ],
)
async def test_refresh_native_start_volume_reads_nothing_without_a_native_start_level(
    airplay_player: AirPlayPlayer, domain: str, control: str
) -> None:
    """Without a native level to start at, no protocol is asked for its level."""
    native = _native_protocol(domain)
    native.refresh_volume = AsyncMock()
    player = _attach_to_player(airplay_player, own=native)
    player.volume_control_for_output.return_value = control

    await airplay_player.refresh_native_start_volume()

    native.refresh_volume.assert_not_awaited()


async def test_refresh_native_start_volume_keeps_the_known_level_of_a_slow_device(
    airplay_player: AirPlayPlayer,
) -> None:
    """A device that does not answer in time holds up its session start no longer."""
    native = _native_protocol("wiim", volume_level=7, role=ProtocolRole.CONTROL)

    async def no_answer() -> None:
        await asyncio.sleep(10)

    native.refresh_volume = AsyncMock(side_effect=no_answer)
    player = _attach_to_player(airplay_player, own=native)
    player.volume_control_for_output.return_value = PLAYER_CONTROL_NATIVE
    player.volume_muted = False

    with patch(
        "music_assistant.providers.airplay.player.AIRPLAY_NATIVE_VOLUME_REFRESH_TIMEOUT_S", 0.01
    ):
        await airplay_player.refresh_native_start_volume()

    assert airplay_player.native_start_volume == pytest.approx(-27.975)


@pytest.mark.parametrize(
    ("target", "commanded"),
    [((25, 101.0), True), ((25, 99.0), False), (None, False)],
)
def test_volume_commanded_since_follows_the_last_volume_command(
    airplay_player: AirPlayPlayer, target: tuple[int, float] | None, commanded: bool
) -> None:
    """Only a volume command given through Music Assistant after the moment counts."""
    parent = _attach_to_native_parent(airplay_player, "wiim")
    parent.extra_data = {} if target is None else {ATTR_VOLUME_TARGET: target}

    assert airplay_player.volume_commanded_since(100.0) is commanded


@pytest.mark.parametrize("parent_id", [None, "gone"])
def test_volume_commanded_since_is_false_while_not_attached(
    airplay_player: AirPlayPlayer, parent_id: str | None
) -> None:
    """A protocol without a (resolvable) parent has no volume commands to look at."""
    airplay_player.mass.players.get_player.return_value = None  # type: ignore[attr-defined]
    airplay_player.set_protocol_parent_id(parent_id)

    assert airplay_player.volume_commanded_since(100.0) is False


def _attach_to_native_parent(
    airplay_player: AirPlayPlayer, domain: str, volume_level: int = 30
) -> MagicMock:
    """
    Attach the AirPlay player to an unmuted parent whose native control owns its volume.

    :param airplay_player: The AirPlay player to attach.
    :param domain: Domain of the provider the parent belongs to.
    :param volume_level: The level the parent reports.
    """
    parent = MagicMock(
        provider=MagicMock(domain=domain), volume_level=volume_level, volume_muted=False
    )
    parent.volume_control_for_output.return_value = PLAYER_CONTROL_NATIVE
    airplay_player.mass.players.get_player.side_effect = {  # type: ignore[attr-defined]
        "parent": parent,
    }.get
    airplay_player.set_protocol_parent_id("parent")
    return parent


def test_update_volume_from_device_keeps_native_parent_feedback(
    airplay_player: AirPlayPlayer,
) -> None:
    """Use DACP feedback to keep the AirPlay volume current, stored on the protocol."""
    player = _attach_to_player(airplay_player, own=MagicMock(underlying_protocol_id=None))
    player.volume_level = 42
    airplay_player.config.get_value.return_value = False  # type: ignore[attr-defined]
    airplay_player._attr_volume_level = 57
    airplay_player.last_command_sent = time.time()

    with patch.object(AirPlayPlayer, "update_state") as mock_update:
        airplay_player.update_volume_from_device(57)

    assert airplay_player._attr_volume_level == 57
    airplay_player.mass.config.set_protocol_value.assert_called_once_with(  # type: ignore[attr-defined]
        airplay_player.protocol_id, CONF_STORED_VOLUME, 57
    )
    mock_update.assert_called_once()


def test_sync_volume_level_uses_parent_volume_without_native_parent(
    airplay_player: AirPlayPlayer,
) -> None:
    """Keep existing behavior for protocol parents without native volume control."""
    parent = MagicMock()
    parent.state.volume_level = 42
    parent.volume_control = None
    airplay_player.mass.players.get_player.return_value = parent  # type: ignore[attr-defined]
    airplay_player.set_protocol_parent_id("parent")
    airplay_player._attr_volume_level = 48

    with patch.object(AirPlayPlayer, "update_state") as mock_update:
        airplay_player.sync_volume_level()

    assert airplay_player._attr_volume_level == 42
    airplay_player.mass.config.set_raw_player_config_value.assert_called_once_with(  # type: ignore[attr-defined]
        airplay_player.player_id,
        CONF_STORED_VOLUME,
        42,
    )
    mock_update.assert_called_once()


def test_sync_volume_level_ignores_parent_volume_zero(
    airplay_player: AirPlayPlayer,
) -> None:
    """
    Clear our mute when it is owned by a control that doesn't render this stream.

    The mute is a latch that only an explicit unmute clears, so a mute applied while
    a sibling interface owned the player would otherwise start this stream silent and
    swallow every volume command after it.
    """
    parent = MagicMock()
    parent.state.volume_level = 0
    parent.volume_control = None
    airplay_player.mass.players.get_player.return_value = parent  # type: ignore[attr-defined]
    airplay_player.set_protocol_parent_id("parent")
    airplay_player._attr_volume_muted = True

    with patch.object(AirPlayPlayer, "update_state") as mock_update:
        airplay_player.release_foreign_mute_latch()

    assert airplay_player._attr_volume_muted is False
    mock_update.assert_called_once()
    # asked for this protocol as the rendering output
    player.output_owns_mute.assert_called_once_with(airplay_player.protocol_id)


def test_release_foreign_mute_latch_keeps_mute_owned_by_this_output(
    airplay_player: AirPlayPlayer,
) -> None:
    """Keep our own mute when this protocol owns the player's mute."""
    player = _attach_to_player(airplay_player)
    player.output_owns_mute.return_value = True
    airplay_player._attr_volume_muted = True

    with patch.object(AirPlayPlayer, "update_state") as mock_update:
        airplay_player.release_foreign_mute_latch()

    assert airplay_player._attr_volume_muted is True
    mock_update.assert_not_called()


def test_release_foreign_mute_latch_does_nothing_when_not_muted(
    airplay_player: AirPlayPlayer,
) -> None:
    """Never having latched a mute is not something to act on."""
    player = _attach_to_player(airplay_player)
    airplay_player._attr_volume_muted = False

    with patch.object(AirPlayPlayer, "update_state") as mock_update:
        airplay_player.release_foreign_mute_latch()

    assert airplay_player._attr_volume_muted is False
    player.output_owns_mute.assert_not_called()
    mock_update.assert_not_called()
