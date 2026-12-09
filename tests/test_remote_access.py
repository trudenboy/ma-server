"""Tests for remote access feature."""

from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import urlparse

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from aiolibdatachannel import (
    DataChannel,
    IceServer,
    LogLevel,
    PeerConnection,
    RTCConfiguration,
    RTCError,
)
from cryptography.hazmat.primitives import serialization

from music_assistant.constants import CONF_CORE, VERBOSE_LOG_LEVEL
from music_assistant.controllers.webserver.remote_access import (
    CONF_ENABLED,
    CONF_KEY_MAIN,
    STARTUP_DELAY,
    TASK_ID_START_GATEWAY,
    RemoteAccessInfo,
    RemoteAccessManager,
)
from music_assistant.controllers.webserver.remote_access.gateway import (
    DATA_CHANNEL_CHUNK_SIZE,
    DATA_CHANNEL_INBOUND_MAX_BYTES,
    HTTP_PROXY_CONCURRENCY,
    WebRTCGateway,
    WebRTCSession,
    _is_usable_ice_url,
)
from music_assistant.helpers.webrtc_certificate import (
    _generate_certificate,
    _remote_id_from_certificate,
)

_GATEWAY_MODULE = "music_assistant.controllers.webserver.remote_access.gateway"


async def test_remote_id_from_certificate() -> None:
    """Test deterministic remote ID generation from a certificate."""
    _, cert = _generate_certificate()
    remote_id = _remote_id_from_certificate(cert)

    # Should be base32 encoded, uppercase, no padding
    assert remote_id.isalnum()
    assert remote_id == remote_id.upper()
    # 128 bits = 16 bytes -> 26 base32 chars (without padding)
    assert len(remote_id) == 26
    # deterministic: the same certificate always yields the same id
    assert _remote_id_from_certificate(cert) == remote_id


async def test_remote_access_info_dataclass() -> None:
    """Test RemoteAccessInfo dataclass."""
    info = RemoteAccessInfo(
        enabled=True,
        running=True,
        connected=False,
        remote_id="VVPN3TLP34YMGIZDINCEKQKSIR",
        using_ha_cloud=False,
        signaling_url="wss://signaling.music-assistant.io/ws",
    )

    assert info.enabled is True
    assert info.running is True
    assert info.connected is False
    assert info.remote_id == "VVPN3TLP34YMGIZDINCEKQKSIR"
    assert info.using_ha_cloud is False
    assert info.signaling_url == "wss://signaling.music-assistant.io/ws"


def _create_remote_access_manager() -> RemoteAccessManager:
    """Create an enabled remote access manager with mocked dependencies."""
    webserver = Mock()
    webserver.mass = Mock()
    webserver.logger = Mock()
    manager = RemoteAccessManager(webserver)
    manager._enabled = True
    return manager


def test_remote_access_debounces_restart_without_dropping_gateway() -> None:
    """Keep the active gateway connected while a replacement is being debounced."""
    manager = _create_remote_access_manager()
    gateway = Mock()
    gateway.stop = AsyncMock()
    manager.gateway = gateway

    manager._schedule_start()

    gateway.stop.assert_not_awaited()
    cast("Mock", manager.mass.cancel_timer).assert_called_once_with(TASK_ID_START_GATEWAY)
    cast("Mock", manager.mass.call_later).assert_called_once_with(
        STARTUP_DELAY,
        manager._restart_gateway,
        task_id=TASK_ID_START_GATEWAY,
    )


async def test_remote_access_stop_cancels_pending_restart() -> None:
    """Cancel a restart after its debounce timer has promoted it to a task."""
    manager = _create_remote_access_manager()
    gateway = Mock()
    gateway.stop = AsyncMock()
    manager.gateway = gateway

    await manager.stop()

    cast("Mock", manager.mass.cancel_timer).assert_called_once_with(TASK_ID_START_GATEWAY)
    cast("Mock", manager.mass.cancel_task).assert_called_once_with(TASK_ID_START_GATEWAY)
    gateway.stop.assert_awaited_once_with()
    assert manager.gateway is None


async def test_remote_access_serializes_concurrent_starts() -> None:
    """Create only one gateway when immediate start requests overlap."""
    manager = _create_remote_access_manager()
    start_entered = asyncio.Event()
    allow_start = asyncio.Event()
    gateway = Mock()
    gateway.is_running = True

    async def start_gateway() -> None:
        start_entered.set()
        await allow_start.wait()
        manager.gateway = gateway

    with patch.object(
        manager,
        "_start_gateway_locked",
        new=AsyncMock(side_effect=start_gateway),
    ) as start_gateway_locked:
        first_start = asyncio.create_task(manager._start_gateway())
        await start_entered.wait()
        second_start = asyncio.create_task(manager._start_gateway())
        await asyncio.sleep(0)
        allow_start.set()
        await asyncio.gather(first_start, second_start)

    start_gateway_locked.assert_awaited_once()


async def test_remote_access_provider_update_storm_schedules_one_restart() -> None:
    """Schedule one restart when concurrent provider updates detect the same mode change."""
    manager = _create_remote_access_manager()
    ice_servers = [{"urls": "turn:example.com"}]

    with (
        patch.object(
            manager,
            "_get_ha_cloud_status",
            new=AsyncMock(return_value=(True, ice_servers)),
        ),
        patch.object(manager, "_schedule_start") as schedule_start,
    ):
        await asyncio.gather(*(manager._on_providers_updated(Mock()) for _ in range(10)))

    schedule_start.assert_called_once_with()
    assert manager._target_using_ha_cloud is True


async def test_remote_access_skips_restart_after_mode_flap_settles() -> None:
    """Keep the current gateway when a fresh status check matches its active mode."""
    manager = _create_remote_access_manager()
    gateway = Mock()
    gateway.is_running = True
    manager.gateway = gateway
    manager._target_using_ha_cloud = True

    with (
        patch.object(
            manager,
            "_get_ha_cloud_status",
            new=AsyncMock(return_value=(False, None)),
        ),
        patch.object(
            manager,
            "_stop_gateway_locked",
            new=AsyncMock(),
        ) as stop_gateway,
        patch.object(
            manager,
            "_start_gateway_locked",
            new=AsyncMock(),
        ) as start_gateway,
    ):
        await manager._restart_gateway()

    stop_gateway.assert_not_awaited()
    start_gateway.assert_not_awaited()
    assert manager._target_using_ha_cloud is False


async def test_remote_access_gateway_uses_internal_sendspin_url(
    cert_pems: tuple[str, str],
) -> None:
    """Bridge the Sendspin data channel to the Sendspin server's current local URL."""
    internal_url = "ws://127.0.0.1:8927/sendspin"
    moved_url = "ws://127.0.0.1:9027/sendspin"
    manager = _create_remote_access_manager()
    manager._remote_id = "TEST-REMOTE-ID"
    cast("Mock", manager.webserver).internal_base_url = "http://127.0.0.1:8095"
    cast("Mock", manager.webserver).internal_sendspin_url_for_webrtc_session = AsyncMock(
        return_value=internal_url
    )

    with (
        patch(
            "music_assistant.controllers.webserver.remote_access"
            ".get_or_create_webrtc_certificate_pems",
            return_value=cert_pems,
        ),
        patch.object(manager, "_get_ha_cloud_status", new=AsyncMock(return_value=(False, None))),
        patch.object(WebRTCGateway, "start", new=AsyncMock()),
    ):
        await manager._start_gateway_locked()

    assert manager.gateway is not None
    assert manager.gateway._sendspin_url_callback is not None
    assert await manager.gateway._sendspin_url_callback("session-a") == internal_url
    # a Sendspin port change after the gateway started still reaches new sessions
    cast(
        "Mock", manager.webserver
    ).internal_sendspin_url_for_webrtc_session.return_value = moved_url
    assert await manager.gateway._sendspin_url_callback("session-a") == moved_url


async def test_remote_access_gateway_binds_a_sendspin_channel_to_its_api_channel(
    cert_pems: tuple[str, str],
) -> None:
    """A forwarded Sendspin connection is held for the API channel of the same session."""
    manager = _create_remote_access_manager()
    manager._remote_id = "TEST-REMOTE-ID"
    webserver = cast("Mock", manager.webserver)
    webserver.internal_base_url = "http://127.0.0.1:8095"

    with (
        patch(
            "music_assistant.controllers.webserver.remote_access"
            ".get_or_create_webrtc_certificate_pems",
            return_value=cert_pems,
        ),
        patch.object(manager, "_get_ha_cloud_status", new=AsyncMock(return_value=(False, None))),
        patch.object(WebRTCGateway, "start", new=AsyncMock()),
    ):
        await manager._start_gateway_locked()

    assert manager.gateway is not None
    forwarding = manager.gateway._sendspin_forwarding_callback
    assert forwarding is not None
    forwarded_ws = Mock()
    held = forwarding("session-a", forwarded_ws)

    assert held is webserver.forwarded_sendspin_connection.return_value
    (dialed_ws, is_own_api_connection), _ = webserver.forwarded_sendspin_connection.call_args
    assert dialed_ws is forwarded_ws
    assert is_own_api_connection(Mock(webrtc_session_id="session-a")) is True
    assert is_own_api_connection(Mock(webrtc_session_id="session-b")) is False


@pytest.mark.parametrize(
    ("internal_base_url", "expected"),
    [
        ("http://127.0.0.1:8095", "ws://127.0.0.1:8095/ws"),
        ("https://127.0.0.1:8095", "wss://127.0.0.1:8095/ws"),
    ],
)
async def test_remote_access_gateway_uses_internal_base_url(
    cert_pems: tuple[str, str],
    internal_base_url: str,
    expected: str,
) -> None:
    """Bridge the API data channel to the locally reachable webserver."""
    manager = _create_remote_access_manager()
    manager._remote_id = "TEST-REMOTE-ID"
    # an external base URL must never be dialed back into this host
    cast("Mock", manager.mass).webserver.base_url = "https://ma.example.com"
    cast("Mock", manager.webserver).internal_base_url = internal_base_url

    with (
        patch(
            "music_assistant.controllers.webserver.remote_access"
            ".get_or_create_webrtc_certificate_pems",
            return_value=cert_pems,
        ),
        patch.object(manager, "_get_ha_cloud_status", new=AsyncMock(return_value=(False, None))),
        patch.object(WebRTCGateway, "start", new=AsyncMock()),
    ):
        await manager._start_gateway_locked()

    assert manager.gateway is not None
    assert manager.gateway.local_ws_url == expected


async def test_webrtc_gateway_initialization(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway initializes correctly."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        signaling_url="wss://test.example.com/ws",
        local_ws_url="ws://localhost:8095/ws",
    )

    assert gateway._remote_id == "TEST-REMOTE-ID"
    assert gateway.signaling_url == "wss://test.example.com/ws"
    assert gateway.local_ws_url == "ws://localhost:8095/ws"
    assert gateway.is_running is False
    assert gateway.is_connected is False
    assert len(gateway.ice_servers) > 0


async def test_webrtc_gateway_custom_ice_servers(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway accepts custom ICE servers."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    custom_ice_servers = [
        {"urls": "stun:custom.stun.server:3478"},
        {"urls": "turn:custom.turn.server:3478", "username": "user", "credential": "pass"},
    ]

    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        ice_servers=custom_ice_servers,
    )

    assert gateway.ice_servers == custom_ice_servers


async def test_webrtc_gateway_local_ice_servers_skip_non_udp_turn(
    cert_pems: tuple[str, str],
) -> None:
    """Test the local peer connection only gets ICE servers libjuice can use."""
    cert_pem, key_pem = cert_pems
    cred = {"username": "u", "credential": "p"}
    # shape of what HA Link hands us: one UDP TURN url plus TCP/TLS variants
    ha_cloud_ice_servers = [
        {"urls": "stun:stun.cloudflare.com:3478"},
        {"urls": "turn:turn.cloudflare.com:3478?transport=udp", **cred},
        {"urls": "turn:turn.cloudflare.com:53", **cred},
        {"urls": "turn:turn.cloudflare.com:3478?transport=tcp", **cred},
        {"urls": "turns:turn.cloudflare.com:5349?transport=tcp", **cred},
        {"urls": "turns:turn.cloudflare.com:443?transport=tcp", **cred},
    ]

    gateway = WebRTCGateway(
        http_session=Mock(),
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        ice_servers=ha_cloud_ice_servers,
    )

    assert [server.url for server in gateway._build_ice_servers(ha_cloud_ice_servers)] == [
        "stun:stun.cloudflare.com:3478",
        "turn:turn.cloudflare.com:3478?transport=udp",
        "turn:turn.cloudflare.com:53",
    ]
    # remote clients still get the unfiltered list, since browsers do support TCP/TLS TURN
    assert gateway.ice_servers == ha_cloud_ice_servers


@pytest.mark.parametrize(
    ("url", "usable"),
    [
        ("stun:stun.example.com:3478", True),
        ("turn:turn.example.com:3478", True),
        ("turn:turn.example.com:3478?transport=udp", True),
        # the transport parameter wins over the scheme, matching rtc::IceServer
        ("turns:turn.example.com:5349?transport=udp", True),
        ("turn:turn.example.com:3478?transport=tcp", False),
        ("turns:turn.example.com:5349", False),
        ("turn:turn.example.com:3478?transport=tls", False),
        ("https://turn.example.com", False),
    ],
)
def test_is_usable_ice_url(url: str, usable: bool) -> None:
    """Test only ICE server urls libjuice can actually use are kept."""
    assert _is_usable_ice_url(url) is usable


async def test_webrtc_gateway_start_stop(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway start and stop."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    # Mock the _run method to avoid actual connection
    with patch.object(gateway, "_run", new_callable=AsyncMock):
        await gateway.start()
        assert gateway.is_running is True
        assert gateway._run_task is not None

        await gateway.stop()
        assert gateway.is_running is False


@pytest.mark.parametrize(
    ("logger_level", "expected_rtc_level"),
    [
        (VERBOSE_LOG_LEVEL, LogLevel.VERBOSE),
        (logging.DEBUG, LogLevel.WARNING),
        (logging.INFO, LogLevel.ERROR),
        (logging.WARNING, LogLevel.ERROR),
    ],
)
async def test_webrtc_gateway_native_log_level(
    cert_pems: tuple[str, str], logger_level: int, expected_rtc_level: LogLevel
) -> None:
    """Test native libdatachannel logging is capped at ERROR unless debugging."""
    cert_pem, key_pem = cert_pems
    gateway = WebRTCGateway(
        http_session=Mock(),
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )
    gateway.logger = logging.getLogger("test_webrtc_native_log_level")
    gateway.logger.setLevel(logger_level)

    with (
        patch.object(gateway, "_run", new_callable=AsyncMock),
        patch(
            "music_assistant.controllers.webserver.remote_access.gateway.install_python_logger"
        ) as install_logger,
    ):
        await gateway.start()
        await gateway.stop()

    install_logger.assert_called_once_with(gateway.logger, level=expected_rtc_level)
    assert not gateway.logger.filters


async def test_webrtc_gateway_drops_benign_turn_warning_at_debug(
    cert_pems: tuple[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    """Test the benign Cloudflare CreatePermission warning is dropped at DEBUG level."""
    cert_pem, key_pem = cert_pems
    gateway = WebRTCGateway(
        http_session=Mock(),
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )
    gateway.logger = logging.getLogger("test_webrtc_benign_turn_warning")
    gateway.logger.setLevel(logging.DEBUG)

    with (
        patch.object(gateway, "_run", new_callable=AsyncMock),
        patch("music_assistant.controllers.webserver.remote_access.gateway.install_python_logger"),
    ):
        await gateway.start()
        with caplog.at_level(logging.DEBUG, logger="test_webrtc_benign_turn_warning"):
            gateway.logger.warning(
                "rtc::impl::IceTransport::LogCallback@390: "
                "juice: Got TURN CreatePermission error response, code=0"
            )
            gateway.logger.warning("juice: Lost connectivity")
        await gateway.stop()

    messages = [record.getMessage() for record in caplog.records if "juice" in record.getMessage()]
    assert messages == ["juice: Lost connectivity"]
    # stop() must remove the filter again
    assert not gateway.logger.filters


async def test_webrtc_gateway_handle_registration_message(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway handles registration confirmation."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    # Mock signaling WebSocket
    gateway._signaling_ws = Mock()

    message = {"type": "registered", "remoteId": "TEST-REMOTE-ID"}
    await gateway._handle_signaling_message(message)

    # Should log but not crash


async def test_webrtc_gateway_handle_error_message(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway handles error messages."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    message = {"type": "error", "message": "Test error"}
    # Should log error but not crash
    await gateway._handle_signaling_message(message)


async def test_webrtc_gateway_create_session(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway creates sessions for clients."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    session_id = "test-session-123"
    with patch.object(gateway, "_get_fresh_ice_servers", AsyncMock(return_value=[])):
        await gateway._create_session(session_id)

        assert session_id in gateway.sessions
        assert gateway.sessions[session_id].session_id == session_id
        assert gateway.sessions[session_id].pc is not None

        # Cleanup
        await gateway._close_session(session_id)


async def test_webrtc_gateway_close_session(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway closes sessions properly."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    session_id = "test-session-456"
    with patch.object(gateway, "_get_fresh_ice_servers", AsyncMock(return_value=[])):
        await gateway._create_session(session_id)
        assert session_id in gateway.sessions

        await gateway._close_session(session_id)
        assert session_id not in gateway.sessions


async def test_webrtc_gateway_close_nonexistent_session(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway handles closing non-existent session gracefully."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    # Should not raise an error
    await gateway._close_session("nonexistent-session")


async def test_webrtc_gateway_default_ice_servers(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway uses default ICE servers."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    assert len(gateway.ice_servers) > 0
    # Should have at least one STUN server
    assert any("stun:" in server["urls"] for server in gateway.ice_servers)


async def test_webrtc_gateway_handle_client_connected(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway handles client-connected message."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    fresh_ice_servers = [{"urls": "stun:fresh.example.com:3478"}]
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        ice_servers_callback=AsyncMock(return_value=fresh_ice_servers),
    )
    signaling = _FakeSignaling()
    gateway._signaling_ws = cast("aiohttp.ClientWebSocketResponse", signaling)

    message = {"type": "client-connected", "sessionId": "test-session"}
    await gateway._handle_signaling_message(message)

    # Session should be created
    assert "test-session" in gateway.sessions
    assert signaling.messages == [
        {"type": "session-ready", "sessionId": "test-session", "iceServers": fresh_ice_servers}
    ]

    # Cleanup
    await gateway._close_session("test-session")


async def test_webrtc_gateway_handle_client_disconnected(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway handles client-disconnected message."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    with patch.object(gateway, "_get_fresh_ice_servers", AsyncMock(return_value=[])):
        # Create a session first
        session_id = "test-disconnect-session"
        await gateway._create_session(session_id)
        assert session_id in gateway.sessions

        # Handle disconnect
        message = {"type": "client-disconnected", "sessionId": session_id}
        await gateway._handle_signaling_message(message)

        # Session should be removed
        assert session_id not in gateway.sessions


async def test_webrtc_gateway_reconnection_logic(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway has proper reconnection backoff."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    # Check initial reconnect delay
    assert gateway._current_reconnect_delay == 10

    # Simulate multiple failed connections (without actually connecting)
    initial_delay = gateway._current_reconnect_delay
    gateway._current_reconnect_delay = min(
        gateway._current_reconnect_delay * 2, gateway._max_reconnect_delay
    )

    assert gateway._current_reconnect_delay == initial_delay * 2

    # Should not exceed max
    for _ in range(10):
        gateway._current_reconnect_delay = min(
            gateway._current_reconnect_delay * 2, gateway._max_reconnect_delay
        )

    assert gateway._current_reconnect_delay <= gateway._max_reconnect_delay


async def test_webrtc_gateway_backoff_grows_until_registration_confirmed(
    cert_pems: tuple[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    """Test the reconnect delay only resets once the signaling server confirms registration."""
    cert_pem, key_pem = cert_pems
    rate_limited = [
        aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 4029, "Rate limited. Try again in 240 seconds."),
        aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None),
    ]
    registered = [
        aiohttp.WSMessage(
            aiohttp.WSMsgType.TEXT,
            json.dumps({"type": "registered", "remoteId": "TEST-REMOTE-ID"}),
            None,
        ),
        aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1006, "Abnormal closure"),
        aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None),
    ]
    scripts = iter([rate_limited, rate_limited, rate_limited, registered])
    http_session = Mock()
    http_session.ws_connect = AsyncMock(
        side_effect=lambda *_args, **_kwargs: _FakeSignalingWS(next(scripts))
    )
    gateway = WebRTCGateway(
        http_session=http_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )
    delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        delays.append(delay)
        if len(delays) == 4:
            gateway._running = False

    gateway._running = True
    with (
        patch(
            "music_assistant.controllers.webserver.remote_access.gateway.asyncio.sleep",
            _fake_sleep,
        ),
        caplog.at_level(logging.WARNING, logger=gateway.logger.name),
    ):
        await gateway._run()

    assert delays == [10, 20, 40, 10]
    assert any(
        "4029" in record.getMessage()
        and "Rate limited. Try again in 240 seconds." in record.getMessage()
        for record in caplog.records
    )


async def test_webrtc_gateway_handle_offer_without_session(cert_pems: tuple[str, str]) -> None:
    """Test WebRTCGateway handles offer for non-existent session gracefully."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    # Try to handle offer for non-existent session
    offer_data = {"sdp": "test-sdp", "type": "offer"}
    await gateway._handle_offer("nonexistent-session", offer_data)

    # Should not crash


async def test_webrtc_gateway_handle_ice_candidate_without_session(
    cert_pems: tuple[str, str],
) -> None:
    """Test WebRTCGateway handles ICE candidate for non-existent session gracefully."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )

    # Try to handle ICE candidate for non-existent session
    candidate_data = {
        "candidate": "candidate:1 1 UDP 1234 192.168.1.1 12345 typ host",
        "sdpMid": "0",
        "sdpMLineIndex": 0,
    }
    await gateway._handle_ice_candidate("nonexistent-session", candidate_data)

    # Should not crash


@pytest.mark.parametrize(
    "malicious_path",
    [
        "@evil.com",  # netloc becomes basic-auth creds, evil.com becomes the host
        "//evil.com",  # protocol-relative URL pointing at another host
        "@evil.com/foo",
        "//evil.com/foo",
    ],
)
async def test_http_proxy_request_cannot_change_host(
    cert_pems: tuple[str, str], malicious_path: str
) -> None:
    """An attacker-controlled proxy path must never change the target host (SSRF guard)."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    captured_url: dict[str, str] = {}

    def fake_request(_method: str, url: str, **_kwargs: object) -> AsyncMock:
        captured_url["url"] = url
        response = AsyncMock()
        response.status = 200
        response.headers = {}
        response.read = AsyncMock(return_value=b"")
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=response)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    mock_session.request = fake_request

    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        local_ws_url="ws://localhost:8095/ws",
    )

    await gateway._handle_http_proxy_request(
        None, {"id": "1", "method": "GET", "path": malicious_path}
    )

    parsed = urlparse(captured_url["url"])
    assert parsed.hostname == "localhost"
    assert parsed.port == 8095
    assert parsed.username is None
    assert "evil.com" not in (parsed.netloc or "")


async def test_http_proxy_request_keeps_the_unverified_dial_on_this_host(
    cert_pems: tuple[str, str],
) -> None:
    """The proxy must not carry its unverified TLS dial off this host."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    captured_kwargs: dict[str, object] = {}

    def fake_request(_method: str, _url: str, **kwargs: object) -> AsyncMock:
        captured_kwargs.update(kwargs)
        response = AsyncMock()
        response.status = 200
        response.headers = {}
        response.read = AsyncMock(return_value=b"")
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=response)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    mock_session.request = fake_request

    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        local_ws_url="wss://127.0.0.1:8095/ws",
    )

    await gateway._handle_http_proxy_request(None, {"id": "1", "method": "GET", "path": "/info"})

    assert captured_kwargs["ssl"] is False
    assert captured_kwargs["allow_redirects"] is False


async def test_http_proxy_request_drops_hop_by_hop_headers(cert_pems: tuple[str, str]) -> None:
    """Connection-level headers from the peer never reach the local request, others do."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    captured_kwargs: dict[str, Any] = {}

    def fake_request(_method: str, _url: str, **kwargs: object) -> AsyncMock:
        captured_kwargs.update(kwargs)
        response = AsyncMock()
        response.status = 200
        response.headers = {}
        response.read = AsyncMock(return_value=b"")
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=response)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    mock_session.request = fake_request

    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        local_ws_url="ws://localhost:8095/ws",
    )

    headers = {
        "host": "evil.com",
        "Connection": "Upgrade, X-Nominated",
        "X-Nominated": "also hop-by-hop",
        "Transfer-Encoding": "chunked",
        "Authorization": "Bearer abc",
    }
    await gateway._handle_http_proxy_request(
        None, {"id": "1", "method": "GET", "path": "/info", "headers": headers}
    )

    assert captured_kwargs["headers"] == {"Authorization": "Bearer abc"}


async def test_local_websocket_dial_skips_certificate_verification(
    cert_pems: tuple[str, str],
) -> None:
    """Reach the local API on the bind address, which no certificate is issued for."""
    cert_pem, key_pem = cert_pems
    mock_session = Mock()
    captured_kwargs: dict[str, object] = {}

    async def fake_ws_connect(_url: str, **kwargs: object) -> AsyncMock:
        captured_kwargs.update(kwargs)
        return AsyncMock()

    mock_session.ws_connect = fake_ws_connect

    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
        local_ws_url="wss://127.0.0.1:8095/ws",
    )
    session = WebRTCSession(session_id="s1", pc=Mock())
    channel = MagicMock()
    channel.wait_open = AsyncMock()

    with patch.object(gateway, "_schedule_close"):
        await gateway._bridge_ma_api(session, channel)

    assert captured_kwargs["ssl"] is False


# ---- aiolibdatachannel loopback tests --------------------------------------
#
# These exercise the migrated gateway against real loopback PeerConnections
# (offerer = browser role, answerer = gateway role) rather than mocking the
# WebRTC layer. ICE servers are stubbed to [] so gathering completes on host
# candidates only (fast, offline).


@pytest.fixture(scope="session")
def cert_pems() -> tuple[str, str]:
    """Generate a throwaway DTLS cert/key as PEM strings for the gateway."""
    private_key, cert = _generate_certificate()
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    return cert_pem, key_pem


def _sha256_fingerprint(cert_pem: str) -> str:
    """Compute the uppercase colon-separated SHA-256 fingerprint of a PEM certificate."""
    body = "".join(line for line in cert_pem.splitlines() if line and not line.startswith("-----"))
    der = base64.b64decode(body)
    digest = hashlib.sha256(der).hexdigest().upper()
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


class _FakeSignaling:
    """Signaling WebSocket stand-in that captures outbound JSON messages."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def send_json(self, data: dict[str, Any]) -> None:
        self.messages.append(data)

    @property
    def answers(self) -> list[dict[str, Any]]:
        return [m for m in self.messages if m.get("type") == "answer"]


class _FakeSignalingWS:
    """Signaling WebSocket stand-in that replays a scripted sequence of received frames."""

    def __init__(self, script: list[aiohttp.WSMessage]) -> None:
        self.closed = False
        self.close_code: int | None = None
        self._script = iter(script)

    async def send_json(self, data: dict[str, Any]) -> None:
        return

    async def close(self) -> None:
        self.closed = True

    def exception(self) -> BaseException | None:
        return None

    async def receive(self) -> aiohttp.WSMessage:
        msg = next(self._script)
        if msg.type == aiohttp.WSMsgType.CLOSE:
            self.close_code = msg.data
        elif msg.type == aiohttp.WSMsgType.CLOSED:
            self.closed = True
        return msg


class _FakeLocalWS:
    """Minimal aiohttp WebSocket stand-in for channel-bridging tests."""

    def __init__(self) -> None:
        self.closed = False
        self.sent: list[str | bytes] = []
        self._incoming: asyncio.Queue[SimpleNamespace | None] = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        self.sent.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True
        self._incoming.put_nowait(None)

    def feed_text(self, data: str) -> None:
        """Queue a text message as if the local server sent it."""
        self._incoming.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=data))

    def feed_bytes(self, data: bytes) -> None:
        """Queue a binary message as if the local server sent it."""
        self._incoming.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=data))

    def __aiter__(self) -> AsyncIterator[SimpleNamespace]:
        return self

    async def __anext__(self) -> SimpleNamespace:
        msg = await self._incoming.get()
        if msg is None:
            raise StopAsyncIteration
        return msg


class _FakeBidiChannel:
    """
    Async-iterable data-channel stand-in for bridging tests.

    Drives the gateway's channel->local pump without a real WebRTC handshake: feed
    inbound messages with :meth:`feed`, end the stream with :meth:`close`, and read
    what the gateway sent back on ``sent``.
    """

    def __init__(self, label: str = "ma-api", max_message_size: int = 256 * 1024) -> None:
        self.label = label
        self.is_open = True
        self.is_closed = False
        self.closed = False
        self.max_message_size = max_message_size
        self.sent: list[str | bytes] = []
        self._inbound: asyncio.Queue[str | bytes | None] = asyncio.Queue()

    async def wait_open(self) -> None:
        return

    async def send(self, data: str | bytes) -> None:
        # a real send always suspends, which is what lets concurrent senders interleave
        await asyncio.sleep(0)
        self.sent.append(data)

    def feed(self, message: str | bytes) -> None:
        """Queue an inbound message as if the browser sent it over the channel."""
        self._inbound.put_nowait(message)

    def close(self) -> None:
        self.closed = True
        self.is_closed = True
        self.is_open = False
        self._inbound.put_nowait(None)

    async def aclose(self) -> None:
        self.close()

    def __aiter__(self) -> AsyncIterator[str | bytes]:
        return self

    async def __anext__(self) -> str | bytes:
        message = await self._inbound.get()
        if message is None:
            raise StopAsyncIteration
        return message


class _FakeHttpSession:
    """ClientSession stand-in handing out one fake WebSocket per dialed url."""

    def __init__(self) -> None:
        self.dialed: list[str] = []
        self.dial_kwargs: list[dict[str, Any]] = []
        self.websockets: dict[str, _FakeLocalWS] = {}
        self.requested: list[str] = []
        self.response_body = b""
        self.bodies: dict[str, bytes] = {}

    async def ws_connect(self, url: str, **kwargs: Any) -> _FakeLocalWS:
        self.dialed.append(url)
        self.dial_kwargs.append(kwargs)
        local_ws = _FakeLocalWS()
        self.websockets[url] = local_ws
        return local_ws

    def request(self, _method: str, url: str, **_kwargs: Any) -> AsyncMock:
        """Serve this url's entry in ``bodies``, falling back to ``response_body``."""
        self.requested.append(url)
        response = AsyncMock()
        response.status = 200
        response.headers = {"Content-Type": "image/jpeg"}
        response.read = AsyncMock(return_value=self.bodies.get(url, self.response_body))
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=response)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx


class _FakePeerConnection:
    """PeerConnection stand-in that runs gateway-spawned pumps as asyncio tasks."""

    def __init__(self) -> None:
        self._tasks: list[asyncio.Task[None]] = []
        self._incoming: asyncio.Queue[_FakeBidiChannel] = asyncio.Queue()

    def spawn_task(self, coro: Coroutine[Any, Any, None]) -> None:
        self._tasks.append(asyncio.ensure_future(coro))

    def offer_channel(self, channel: _FakeBidiChannel) -> None:
        """Offer a data channel as if the browser had opened it."""
        self._incoming.put_nowait(channel)

    async def incoming_data_channels(self) -> AsyncIterator[DataChannel]:
        while True:
            yield cast("DataChannel", await self._incoming.get())

    async def aclose(self) -> None:
        for task in self._tasks:
            task.cancel()
        # await cancellation so no pump task lingers past teardown
        await asyncio.gather(*self._tasks, return_exceptions=True)


def _register_bridge_session(
    gateway: WebRTCGateway, session_id: str, channel: _FakeBidiChannel
) -> WebRTCSession:
    """Register a session backed by a fake PeerConnection and ma-api channel."""
    session = WebRTCSession(
        session_id=session_id,
        pc=cast("PeerConnection", _FakePeerConnection()),
        data_channel=cast("DataChannel", channel),
    )
    gateway.sessions[session_id] = session
    return session


def _register_routed_session(
    gateway: WebRTCGateway, session_id: str
) -> tuple[WebRTCSession, _FakePeerConnection]:
    """Register a session that routes the data channels offered to its PeerConnection."""
    pc = _FakePeerConnection()
    session = WebRTCSession(session_id=session_id, pc=cast("PeerConnection", pc))
    gateway.sessions[session_id] = session
    pc.spawn_task(gateway._accept_channels(session))
    return session, pc


async def _wait_for(predicate: Callable[[], bool], timeout: float = 15.0) -> None:
    """Poll ``predicate`` until it is true or the timeout elapses."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met within timeout")


async def test_handle_offer_answers_with_pinned_fingerprint(cert_pems: tuple[str, str]) -> None:
    """The answer SDP carries the DTLS fingerprint of the configured certificate (pinning)."""
    cert_pem, key_pem = cert_pems
    gateway = WebRTCGateway(
        http_session=Mock(),
        remote_id="TEST-REMOTE-ID",
        cert_pem=cert_pem,
        key_pem=key_pem,
    )
    signaling = _FakeSignaling()
    gateway._signaling_ws = cast("aiohttp.ClientWebSocketResponse", signaling)
    offerer = PeerConnection(RTCConfiguration())
    session_id = "fingerprint-session"
    try:
        await offerer.create_data_channel("ma-api")
        offer = await offerer.create_offer()
        with patch.object(gateway, "_get_fresh_ice_servers", AsyncMock(return_value=[])):
            await gateway._create_session(session_id)
            await asyncio.wait_for(
                gateway._handle_offer(session_id, {"sdp": offer.sdp, "type": "offer"}),
                timeout=15,
            )

        assert len(signaling.answers) == 1
        answer = signaling.answers[0]
        assert answer["sessionId"] == session_id
        assert answer["data"]["type"] == "answer"
        fingerprint_line = next(
            line for line in answer["data"]["sdp"].splitlines() if line.startswith("a=fingerprint:")
        )
        assert _sha256_fingerprint(cert_pem) in fingerprint_line
    finally:
        await pc.close()


@pytest.mark.parametrize("ended_by", ["browser", "local", "session"])
async def test_sendspin_channel_is_held_as_forwarded_while_it_is_bridged(
    cert_pems: tuple[str, str], ended_by: str
) -> None:
    """The forwarding callback spans the bridge of a channel, from before its first message."""
    http_session = _FakeHttpSession()
    # what the local WebSocket had been sent each time the callback's context was entered
    sent_on_entry: list[list[str | bytes]] = []
    held: list[tuple[str, _FakeLocalWS]] = []

    @contextlib.contextmanager
    def _forwarding(session_id: str, local_ws: aiohttp.ClientWebSocketResponse) -> Iterator[None]:
        fake_ws = cast("_FakeLocalWS", local_ws)
        sent_on_entry.append(list(fake_ws.sent))
        held.append((session_id, fake_ws))
        try:
            yield
        finally:
            held.remove((session_id, fake_ws))

    gateway = _routing_gateway(cert_pems, http_session, sendspin_forwarding_callback=_forwarding)
    _session, pc = _register_routed_session(gateway, "forwarded-session")
    channel = _FakeBidiChannel(label="sendspin")
    # the first message of the client is already waiting when the bridge comes up
    channel.feed('{"type":"client/init"}')
    pc.offer_channel(channel)
    try:
        await _wait_for(lambda: SENDSPIN_URL in http_session.websockets)
        local_ws = http_session.websockets[SENDSPIN_URL]
        await _wait_for(lambda: local_ws.sent == ['{"type":"client/init"}'])
        assert sent_on_entry == [[]]
        assert held == [("forwarded-session", local_ws)]

        if ended_by == "browser":
            channel.close()
        elif ended_by == "local":
            await local_ws.close()
        else:
            await gateway._close_session("forwarded-session")
        await _wait_for(lambda: not held)
        assert len(sent_on_entry) == 1
    finally:
        await gateway._close_session("forwarded-session")


async def test_sendspin_server_sees_a_bridged_channel_come_from_the_forwarded_address(
    cert_pems: tuple[str, str],
) -> None:
    """The Sendspin server sees a channel connect from the local address of its WebSocket."""
    seen_from: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue()
    dialed_from: list[tuple[Any, ...]] = []

    async def _sendspin_server(request: web.Request) -> web.WebSocketResponse:
        wsock = web.WebSocketResponse()
        await wsock.prepare(request)
        async for _msg in wsock:
            seen_from.put_nowait(wsock.get_extra_info("peername"))
        return wsock

    @contextlib.contextmanager
    def _forwarding(_session_id: str, local_ws: aiohttp.ClientWebSocketResponse) -> Iterator[None]:
        dialed_from.append(local_ws.get_extra_info("sockname"))
        yield

    app = web.Application()
    app.router.add_get("/sendspin", _sendspin_server)
    async with TestServer(app) as server, aiohttp.ClientSession() as http_session:
        sendspin_url = str(server.make_url("/sendspin"))

        async def _sendspin_url(_session_id: str) -> str:
            return sendspin_url

        gateway = _routing_gateway(
            cert_pems,
            http_session,
            sendspin_forwarding_callback=_forwarding,
            sendspin_url_callback=_sendspin_url,
        )
        _session, pc = _register_routed_session(gateway, "real-socket-session")
        channel = _FakeBidiChannel(label="sendspin")
        channel.feed('{"type":"client/init"}')
        pc.offer_channel(channel)
        try:
            peername = await asyncio.wait_for(seen_from.get(), 5)
            assert [address[:2] for address in dialed_from] == [peername[:2]]
        finally:
            await gateway._close_session("real-socket-session")


async def test_only_the_api_connection_the_gateway_opened_is_the_gateway_connection(
    cert_pems: tuple[str, str],
) -> None:
    """The API server tells the gateway's connection for a session from another that names it."""
    connected: asyncio.Queue[tuple[str | None, tuple[Any, ...]]] = asyncio.Queue()

    async def _api_server(request: web.Request) -> web.WebSocketResponse:
        wsock = web.WebSocketResponse()
        await wsock.prepare(request)
        connected.put_nowait(
            (request.query.get("webrtc_session_id"), wsock.get_extra_info("peername"))
        )
        async for _msg in wsock:
            pass
        return wsock

    app = web.Application()
    app.router.add_get("/ws", _api_server)
    async with TestServer(app) as server, aiohttp.ClientSession() as http_session:
        local_ws_url = str(server.make_url("/ws"))
        manager = _create_remote_access_manager()
        manager.gateway = gateway = _routing_gateway(cert_pems, http_session, local_ws_url)
        session, pc = _register_routed_session(gateway, "real-socket-session")
        pc.offer_channel(_FakeBidiChannel())
        try:
            gateway_connection = await asyncio.wait_for(connected.get(), 5)
            await _wait_for(lambda: session.local_ws is not None)
            async with http_session.ws_connect(
                f"{local_ws_url}?webrtc_session_id=real-socket-session"
            ):
                naming_connection = await asyncio.wait_for(connected.get(), 5)

                assert manager.is_gateway_connection(*gateway_connection) is True
                assert manager.is_gateway_connection(*naming_connection) is False
        finally:
            await gateway._close_session("real-socket-session")


async def test_sendspin_channel_dials_the_url_current_when_it_opens(
    cert_pems: tuple[str, str],
) -> None:
    """A sendspin channel reaches the Sendspin server on the port it moved to after startup."""
    moved_url = "ws://127.0.0.1:9027/sendspin"
    http_session = _FakeHttpSession()
    sendspin_url = SENDSPIN_URL

    async def _current_sendspin_url(_session_id: str) -> str:
        return sendspin_url

    gateway = _routing_gateway(cert_pems, http_session, sendspin_url_callback=_current_sendspin_url)
    sendspin_url = moved_url
    _session, pc = _register_routed_session(gateway, "moved-sendspin-session")
    pc.offer_channel(_FakeBidiChannel(label="sendspin"))
    try:
        await _wait_for(lambda: moved_url in http_session.websockets)
        assert SENDSPIN_URL not in http_session.websockets
    finally:
        await gateway._close_session("moved-sendspin-session")


async def test_sendspin_channel_is_held_until_its_session_has_a_url(
    cert_pems: tuple[str, str],
) -> None:
    """A sendspin channel reaches the Sendspin server only once its session got a URL."""
    http_session = _FakeHttpSession()
    signed_in = asyncio.Event()

    async def _sendspin_url(_session_id: str) -> str:
        await signed_in.wait()
        return SENDSPIN_URL

    gateway = _routing_gateway(cert_pems, http_session, sendspin_url_callback=_sendspin_url)
    session, pc = _register_routed_session(gateway, "early-sendspin-session")
    channel = _FakeBidiChannel(label="sendspin")
    pc.offer_channel(channel)
    try:
        await _wait_for(lambda: "sendspin" in session.channels)
        # what the client already sends stays on the channel until the bridge is up
        channel.feed('{"type":"client/init"}')
        await asyncio.sleep(0.1)
        assert http_session.dialed == []
        assert channel.closed is False

        signed_in.set()
        await _wait_for(lambda: SENDSPIN_URL in http_session.websockets)
        local_ws = http_session.websockets[SENDSPIN_URL]
        await _wait_for(lambda: local_ws.sent == ['{"type":"client/init"}'])
    finally:
        await gateway._close_session("early-sendspin-session")


async def test_closing_the_session_ends_a_held_sendspin_channel(
    cert_pems: tuple[str, str],
) -> None:
    """A sendspin channel still waiting for its URL goes away with its session."""
    http_session = _FakeHttpSession()
    signed_in = asyncio.Event()

    async def _sendspin_url(_session_id: str) -> str:
        await signed_in.wait()
        return SENDSPIN_URL

    gateway = _routing_gateway(cert_pems, http_session, sendspin_url_callback=_sendspin_url)
    session, pc = _register_routed_session(gateway, "closing-sendspin-session")
    pc.offer_channel(_FakeBidiChannel(label="sendspin"))
    await _wait_for(lambda: "sendspin" in session.channels)

    await gateway._close_session("closing-sendspin-session")
    signed_in.set()
    await asyncio.sleep(0.1)

    assert http_session.dialed == []
    assert not session.channels


async def test_sendspin_channel_without_a_url_is_closed(cert_pems: tuple[str, str]) -> None:
    """A sendspin channel whose session gets no URL is closed, and a later one is served."""
    http_session = _FakeHttpSession()
    sendspin_url: str | None = None
    forwarded: list[str] = []

    async def _sendspin_url(_session_id: str) -> str | None:
        return sendspin_url

    @contextlib.contextmanager
    def _forwarding(session_id: str, _local_ws: aiohttp.ClientWebSocketResponse) -> Iterator[None]:
        forwarded.append(session_id)
        yield

    gateway = _routing_gateway(
        cert_pems,
        http_session,
        sendspin_forwarding_callback=_forwarding,
        sendspin_url_callback=_sendspin_url,
    )
    session, pc = _register_routed_session(gateway, "refused-sendspin-session")
    channel = _FakeBidiChannel(label="sendspin")
    channel.feed('{"type":"client/init"}')
    pc.offer_channel(channel)
    try:
        await _wait_for(lambda: channel.closed)
        assert http_session.dialed == []
        # a client only retries after a plain close, so nothing is sent on the channel
        assert channel.sent == []
        assert "sendspin" not in session.channels
        assert forwarded == []

        sendspin_url = SENDSPIN_URL
        pc.offer_channel(_FakeBidiChannel(label="sendspin"))
        await _wait_for(lambda: SENDSPIN_URL in http_session.websockets)
        await _wait_for(lambda: forwarded == ["refused-sendspin-session"])
    finally:
        await gateway._close_session("refused-sendspin-session")


@pytest.mark.parametrize(
    "malicious_path",
    [
        "@evil.com",  # netloc becomes basic-auth creds, evil.com becomes the host
        "//evil.com",  # protocol-relative URL pointing at another host
        "@evil.com/foo",
        "//evil.com/foo",
    ],
)
async def test_http_proxy_request_cannot_change_host(
    mock_certificate: Mock, malicious_path: str
) -> None:
    """An attacker-controlled proxy path must never change the target host (SSRF guard)."""
    mock_session = Mock()
    captured_url: dict[str, str] = {}

    def fake_request(_method: str, url: str, **_kwargs: object) -> AsyncMock:
        captured_url["url"] = url
        response = AsyncMock()
        response.status = 200
        response.headers = {}
        response.read = AsyncMock(return_value=b"")
        ctx = AsyncMock()
        ctx.__aenter__ = AsyncMock(return_value=response)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    mock_session.request = fake_request

    gateway = WebRTCGateway(
        http_session=mock_session,
        remote_id="TEST-REMOTE-ID",
        certificate=mock_certificate,
        local_ws_url="ws://localhost:8095/ws",
    )
    session = WebRTCSession(session_id="s1", peer_connection=Mock())

    await gateway._handle_http_proxy_request(
        session, {"id": "1", "method": "GET", "path": malicious_path}
    )

    parsed = urlparse(captured_url["url"])
    assert parsed.hostname == "localhost"
    assert parsed.port == 8095
    assert parsed.username is None
    assert "evil.com" not in (parsed.netloc or "")
