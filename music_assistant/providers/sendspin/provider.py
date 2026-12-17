"""Player Provider for Sendspin."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from contextlib import aclosing
from copy import deepcopy
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit
from uuid import uuid4

from aiosendspin.server import ClientAddedEvent, ClientRemovedEvent, SendspinEvent, SendspinServer
from music_assistant_models.enums import ProviderFeature

from music_assistant.mass import MusicAssistant
from music_assistant.models.media_capabilities import AudioSourceMixin
from music_assistant.models.player import OWN_PROTOCOL_ROLES
from music_assistant.models.player_protocol import PlayerProtocol
from music_assistant.models.player_provider import PlayerProvider
from music_assistant.providers.sendspin.bridge_manager import (
    evaluate_bridge_of,
    evaluate_bridges_of_player,
    store_static_delay,
    stored_carrier_of,
)
from music_assistant.providers.sendspin.bridge_receiver_pair import BridgeReceiverAutoPairer
from music_assistant.providers.sendspin.bridge_role import (
    BRIDGE_BIT_DEPTH,
    BRIDGE_CHANNELS,
    BRIDGE_ROLE_ID,
    BRIDGE_SAMPLE_RATE,
    BridgePlayerRole,
)
from music_assistant.providers.sendspin.calibration import (
    CALIBRATION_SOURCE_ID,
    SendspinCalibration,
)
from music_assistant.providers.sendspin.constants import (
    CONF_ALLOW_LEGACY_CLIENTS,
    CONF_SENDSPIN_STATIC_DELAY,
    CONF_SPEAKER_CHANNEL,
    CONF_SPEAKER_CLIENT_ID,
    CONF_SPEAKER_NAME,
    CONF_SPEAKER_OUTPUT_DELAY,
    CONF_VIRTUAL_PLAYER_OWNER,
    VIRTUAL_PLAYER_ID_PREFIX,
)
from music_assistant.providers.sendspin.hass_auto_pair import HassAutoPairer
from music_assistant.providers.sendspin.helpers import (
    SecurityActionError,
    effective_pair_methods,
    error_alert,
    speaks_legacy_wire,
)
from music_assistant.providers.sendspin.player import (
    SendspinBasePlayer,
    SendspinPlayer,
    SendspinSourcePlayer,
    SendspinVisualizerPlayer,
)
from music_assistant.providers.sendspin.security import (
    IDENTITY_FILENAME,
    get_or_create_server_identity,
)
from music_assistant.providers.sendspin.sources import SendspinSources

if TYPE_CHECKING:
    from aiosendspin.models.core import ClientHelloPayload
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.event import MassEvent
    from music_assistant_models.media_items import AudioSource
    from music_assistant_models.provider import ProviderManifest
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.controllers.webserver.auth import AuthenticationManager
    from music_assistant.models.player import Player
    from music_assistant.providers.hass import HomeAssistantProvider
    from music_assistant.providers.sendspin.announce import GroupAnnouncement


SUPPORTED_FEATURES = {
    ProviderFeature.SYNC_PLAYERS,
    ProviderFeature.AUDIO_SOURCE,
    ProviderFeature.CREATE_MULTI_CHANNEL_PLAYER,
}
DEFAULT_SENDSPIN_CLIENT_PORT = 8928
DEFAULT_SENDSPIN_CLIENT_PATH = "/sendspin"
VIRTUAL_PLAYER_REGISTER_TIMEOUT = 10.0
VIRTUAL_PLAYER_CLEANUP_DELAYS = (0.0, 0.5, 2.0)
WEB_PLAYER_CONNECT_TIMEOUT = 10.0
# Grace period so a network blip keeps the pairing record.
SESSION_PAIRING_EVICTION_GRACE = 120.0
HELD_ELSEWHERE_GOODBYE_REASONS = frozenset(
    {GoodbyeReason.ANOTHER_SERVER, GoodbyeReason.CONCURRENT_ATTEMPT}
)

PIN_REQUEST_FEEDBACK_TIMEOUT = 2
PIN_RETRY_IDLE_TIMEOUT = 300


@dataclass
class PinPairingSession:
    """State of an operator PIN pairing session for one client, across retry-in-place attempts."""

    client_id: str
    method: PairMethod
    pin_future: asyncio.Future[str]
    static: bool = False
    task: asyncio.Task[None] | None = None
    pin_request_event: asyncio.Event = field(default_factory=asyncio.Event)
    gesture_event: asyncio.Event = field(default_factory=asyncio.Event)
    pin_rejected_event: asyncio.Event = field(default_factory=asyncio.Event)
    error: Exception | None = None
    retryable: bool = False

    @property
    def attempt_running(self) -> bool:
        """Whether an attempt is currently in flight."""
        return self.task is not None and not self.task.done()

    @property
    def awaiting_first_message(self) -> bool:
        """Whether the attempt is still waiting for the client's first pairing message."""
        return (
            self.attempt_running
            and not self.gesture_event.is_set()
            and not self.pin_request_event.is_set()
        )

    @property
    def awaiting_gesture(self) -> bool:
        """Whether the client reported the attempt gesture-gated and still awaits a window."""
        return (
            self.attempt_running
            and self.gesture_event.is_set()
            and not self.pin_request_event.is_set()
        )

    @property
    def awaiting_pin(self) -> bool:
        """Whether the attempt is waiting for the operator to submit a PIN."""
        return self.attempt_running and not self.pin_future.done()

    @property
    def pin_rejected(self) -> bool:
        """Whether the device rejected the submitted PIN and the attempt asks for it again."""
        return self.attempt_running and self.pin_rejected_event.is_set()

    async def wait_first_message(self) -> None:
        """Resolve once the client asks for a gesture or the PIN, or the attempt ends."""
        await self._wait_events(self.gesture_event, self.pin_request_event)

    async def wait_pin_request(self) -> None:
        """Resolve once the client asks for the PIN, or the attempt ends."""
        await self._wait_events(self.pin_request_event)

    async def wait_pin_outcome(self) -> None:
        """Resolve once the attempt ends, or the device rejects the submitted PIN."""
        await self._wait_events(self.pin_rejected_event)

    @property
    def can_retry(self) -> bool:
        """Whether a failed attempt can be retried in place."""
        return self.task is not None and self.task.done() and self.retryable

    @property
    def finished(self) -> bool:
        """Whether the session reached a terminal outcome (no retry possible)."""
        return self.task is not None and self.task.done() and not self.retryable

    async def _wait_events(self, *events: asyncio.Event) -> None:
        """Resolve on the first of ``events`` or on the attempt ending, whichever comes first."""
        waiters: list[asyncio.Future[Any]] = [
            asyncio.ensure_future(event.wait()) for event in events
        ]
        if self.task is not None:
            # Shielded: dropping this wait must never cancel the pairing attempt.
            waiters.append(asyncio.shield(self.task))
        try:
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()


async def _poll_until[T](check: Callable[[], T | None], timeout: float) -> T | None:
    """Poll ``check`` every 0.1s until it returns a value, or ``None`` once ``timeout`` lapses."""
    try:
        async with asyncio.timeout(timeout):
            while True:
                if (result := check()) is not None:
                    return result
                await asyncio.sleep(0.1)
    except TimeoutError:
        return None


def _evict_session_pairing_task_id(client_id: str) -> str:
    """Task id for a client's delayed session-scoped pairing eviction."""
    return f"sendspin_evict_session_pairing_{client_id}"


def _pin_idle_task_id(client_id: str) -> str:
    """Timer/task id for a client's pairing-retry idle timeout."""
    return f"sendspin_pin_idle_{client_id}"


async def _evict_stale_pairings(
    pairing_store: ServerPairingStore, auth: AuthenticationManager
) -> tuple[int, int]:
    """
    Remove the pairing records whose owning authorization is gone.

    Session-scoped pairings live only as long as their client's connection, and no
    connection survives a restart. Account-bound ones do survive a restart, but not an
    account that was deleted or disabled while this provider was not there to hear it.

    :return: How many session-scoped and how many account-bound records were removed.
    """
    session_scoped = 0
    orphaned = 0
    for record in await pairing_store.list_records():
        if record.owner is None:
            continue
        if is_session_scoped_owner(record.owner):
            session_scoped += 1
        else:
            if await _owner_has_access(record.owner, auth):
                continue
            orphaned += 1
        await pairing_store.remove_record(record.client_id)
    return session_scoped, orphaned


async def _owner_has_access(owner: str, auth: AuthenticationManager) -> bool:
    """Return whether the account an owner id is bound to still has access."""
    user_id = credential_owner_user_id(owner)
    if user_id is None:
        # another kind of owner, whose lifetime is not ours to judge
        return True
    # get_user answers None for a deleted as well as a disabled account
    return await auth.get_user(user_id) is not None


def _manual_client_url(address: str) -> str:
    """Convert a manually configured Sendspin host/IP to a client WebSocket URL."""
    stripped_address = address.strip()
    if not stripped_address:
        raise ValueError("Address is empty")

    if "://" in stripped_address:
        return stripped_address

    try:
        parsed_ip = ip_address(stripped_address)
    except ValueError:
        pass
    else:
        return (
            f"ws://{format_ip_for_url(str(parsed_ip))}:"
            f"{DEFAULT_SENDSPIN_CLIENT_PORT}{DEFAULT_SENDSPIN_CLIENT_PATH}"
        )

    parsed_address = urlsplit(f"//{stripped_address}")
    if parsed_address.hostname is None:
        raise ValueError("Address does not contain a host")

    return (
        f"ws://{format_ip_for_url(parsed_address.hostname)}:"
        f"{parsed_address.port or DEFAULT_SENDSPIN_CLIENT_PORT}"
        f"{parsed_address.path or DEFAULT_SENDSPIN_CLIENT_PATH}"
    )


class SendspinProvider(AudioSourceMixin, PlayerProvider):
    """Player Provider for Sendspin, which also delivers the line-ins of its clients."""

    protocol_priority: ClassVar[int | None] = 40
    reload_on_streams_network_change = True
    server_api: SendspinServer
    unregister_cbs: list[Callable[[], None]]
    _pending_unregisters: dict[str, asyncio.Event]
    _bridge_identifiers: dict[str, dict[IdentifierType, str]]
    _bridge_underlying_protocols: dict[str, str]
    _bridge_holders: dict[str, str]
    _bridge_waiters: dict[str, dict[str, Callable[[], None]]]
    _bridge_locks: dict[str, asyncio.Lock]
    _bridge_static_delay_defaults: dict[str, int]
    _client_event_versions: dict[str, int]
    _client_event_task_counts: dict[str, int]
    _clients_to_add_after_event: set[str]
    _manual_ip_config: tuple[str, ...]
    _virtual_players: dict[str, str]
    _held_elsewhere: set[str]
    _held_unapproved: set[str]
    _held_paired: set[str]
    _unencrypted_clients: set[str]
    _unloading: bool
    _hass_available: bool
    _server_start_failed: bool

    def __init__(
        self, mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
    ) -> None:
        """Initialize a new Sendspin player provider."""
        super().__init__(mass, manifest, config, SUPPORTED_FEATURES)
        # Handle config option for manual IP's. Read a default here: at construction the
        # config only carries the server defaults + stored raw values (the provider's typed
        # option entries are resolved and applied by the config controller right after this).
        manual_ip_config = cast(
            "list[str]", config.get_value(CONF_ENTRY_MANUAL_DISCOVERY_IPS.key) or []
        )
        self._manual_ip_config = tuple(address for address in manual_ip_config if address.strip())
        self._pending_unregisters = {}
        self._bridge_identifiers = {}
        self._bridge_underlying_protocols = {}
        # bridge client id -> the protocol whose bridge registered or claimed it last
        self._bridge_holders = {}
        # bridge client id -> protocol id -> what to do once its holder lets it go
        self._bridge_waiters = {}
        # player id -> the lock its bridges hand its Sendspin output over under
        self._bridge_locks = {}
        self._bridge_static_delay_defaults = {}
        self._bridge_player_types: dict[str, PlayerType] = {}
        self._client_event_versions = {}
        self._client_event_task_counts = {}
        self._clients_to_add_after_event = set()
        self._virtual_players = {}
        self._held_elsewhere = set()
        self._held_unapproved = set()
        self._held_paired = set()
        self._unencrypted_clients = set()
        self._pin_sessions: dict[str, PinPairingSession] = {}
        self._pending_pairing_evictions: set[str] = set()
        self._running_pairing_evictions: set[asyncio.Task[None]] = set()
        self._unloading = False
        self._hass_available = False
        self._server_start_failed = False
        self._hass_auto_pairer = HassAutoPairer(self)
        self.unregister_cbs = []

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return Config entries to configure this provider."""
        return (
            CONF_ENTRY_MANUAL_DISCOVERY_IPS,
            ConfigEntry(
                key=CONF_ALLOW_LEGACY_CLIENTS,
                type=ConfigEntryType.BOOLEAN,
                default_value=True,
                hidden=True,
            ),
        )

    async def handle_async_init(self) -> None:
        """Load the persistent server identity and pairing store, then create the server."""
        self._set_aiosendspin_log_level()
        self._bridge_receiver_keys = self._read_bridge_receiver_keys()
        await self.calibration.setup()
        storage_dir = Path(self.mass.storage_path) / "sendspin"
        identity_path = storage_dir / IDENTITY_FILENAME
        try:
            identity = await asyncio.to_thread(get_or_create_server_identity, storage_dir)
        except ValueError as err:
            raise SetupFailedError(
                f"The Sendspin server identity at {identity_path} is corrupt: {err}. Restore it "
                "from a backup, or remove the file to start fresh - every paired device will "
                "then need to be re-paired."
            ) from err
        except OSError as err:
            raise SetupFailedError(
                f"Could not read the Sendspin server identity at {identity_path}: {err}. Fix the "
                "file-access problem and reload; do not delete the file or every paired device "
                "will need to be re-paired."
            ) from err
        pairing_store_path = storage_dir / "pairing_store.json"
        try:
            pairing_store = await FileServerPairingStore.open(pairing_store_path)
        except (ValueError, TypeError, KeyError) as err:
            raise SetupFailedError(
                f"The Sendspin pairing store at {pairing_store_path} is corrupt: {err}. Restore it "
                "from a backup, or remove the file to start fresh - this discards all pairings and "
                "unpaired-access approvals."
            ) from err
        except OSError as err:
            raise SetupFailedError(
                f"Could not read the Sendspin pairing store at {pairing_store_path}: {err}. Fix the "
                "file-access problem and reload; do not delete the file or all pairings will be "
                "lost."
            ) from err
        session_scoped, orphaned = await _evict_stale_pairings(
            pairing_store, self.mass.webserver.auth
        )
        if session_scoped:
            self.logger.info(
                "Removed %d session-scoped pairing(s) from a previous run", session_scoped
            )
        if orphaned:
            self.logger.info("Removed %d pairing(s) of a deleted or disabled account", orphaned)
        allow_legacy_clients = cast("bool", self.config.get_value(CONF_ALLOW_LEGACY_CLIENTS, True))
        self.server_api = SendspinServer(
            self.mass.loop,
            identity,
            self.mass.webserver.server_name,
            self.mass.http_session,
            pairing_store=pairing_store,
            allow_unencrypted=allow_legacy_clients,
            allow_noncompliant_clients=allow_legacy_clients,
            languages=self._spoken_pin_languages(),
        )
        self.unregister_cbs = [
            self.server_api.add_event_listener(self.event_cb),
            # the clients that play a stream would take minutes to settle on a new rate
            self.mass.timeline_clock.add_rate_listener(pinned=self._streams_audio),
            self.mass.subscribe(self._on_providers_updated, EventType.PROVIDERS_UPDATED),
            self.mass.subscribe(self._on_queue_updated, EventType.QUEUE_UPDATED),
        ]
        # seed the hass availability snapshot so the first (un)load is seen as a change
        hass = self.mass.get_provider("hass")
        self._hass_available = hass is not None and hass.available
        if self._hass_available:
            self._hass_auto_pairer.subscribe()

    async def update_config(self, config: ProviderConfig, changed_keys: set[str]) -> None:
        """Handle logic when the config is updated."""
        await super().update_config(config, changed_keys)
        # a log level(-only) change does not reload the provider,
        # so realign aiosendspin's logger here
        if f"values/{CONF_LOG_LEVEL}" in changed_keys:
            self._set_aiosendspin_log_level()

    def event_cb(self, server: SendspinServer, event: SendspinEvent) -> None:  # noqa: PLR0915
        """Event callback registered to the sendspin server."""
        match event:
            case ClientAddedEvent(client_id):
                # Wait for any pending unregister to complete before registering
                # This prevents a race condition where a slow unregister removes
                # a newly registered player after a quick reconnect
                if pending_event := self._pending_unregisters.get(client_id):
                    self.logger.debug(
                        "Waiting for pending unregister of %s before registering", client_id
                    )
                    await pending_event.wait()
                player = SendspinPlayer(self, client_id)
                self.logger.debug("Client %s connected", client_id)
                if player.device_info.manufacturer == "ESPHome" and (
                    hass := self.mass.get_provider("hass")
                ):
                    # Try to get device name from Home Assistant for ESPHome devices
                    hass = cast("HomeAssistantProvider", hass)
                    if hass_device := await hass.get_device_by_connection(client_id):
                        player._attr_name = (
                            hass_device["name_by_user"] or hass_device["name"] or player.name
                        )
                await self.mass.players.register(player)
            case ClientRemovedEvent(client_id):
                self._set_held_elsewhere(client_id, held=False)
                self._unencrypted_clients.discard(client_id)
                event_version = self._begin_client_event(client_id)
                self.mass.create_task(self._handle_client_removed(client_id, event_version))
            case ClientUpdatedEvent(client_id):
                # a client without a protocol is set up by its add, which reads the latest hello
                if self.get_protocol(client_id) is None:
                    return
                event_version = self._begin_client_event(client_id)
                self.mass.create_task(self._handle_client_updated(client_id, event_version))
            case ClientCredentialMismatchEvent(client_id):
                # The device lost its half of the pairing; it plays again once re-paired.
                self.logger.info("Client %s can no longer use its pairing", client_id)
                self.mass.create_task(self._refresh_player(client_id))
            case ClientConnectedEvent(client_id):
                # a new connection may have lost what was sent over the one before
                self._sent_groups.pop(client_id, None)
                client = self.server_api.get_client(client_id)
                if client is not None and client.connection_security is None:
                    self._unencrypted_clients.add(client_id)
                else:
                    self._unencrypted_clients.discard(client_id)
                connection = client.connection if client is not None else None
                if connection is not None and not connection.is_server_initiated:
                    # a browser or app player comes in through the webserver, which binds the
                    # player to the API connections of that browser or app
                    self.mass.webserver.bind_forwarded_sendspin_player(
                        connection.websocket_connection.get_extra_info("peername"), client_id
                    )
                self._set_held_elsewhere(client_id, held=False)
                # A reconnect within aiosendspin's cleanup delay reuses the player, and this
                # event fires before the new connection's roles are attached.
                self.mass.loop.call_soon(self._refresh_player_state, client_id)
                self.mass.loop.call_soon(self._hass_auto_pairer.on_client_connected, client_id)
            case ClientDisconnectedEvent(client_id, goodbye_reason):
                self._set_held_elsewhere(
                    client_id, held=goodbye_reason in HELD_ELSEWHERE_GOODBYE_REASONS
                )
                self._pending_pairing_evictions.add(client_id)
                self.mass.call_later(
                    SESSION_PAIRING_EVICTION_GRACE,
                    self._evict_session_pairing,
                    client_id,
                    task_id=_evict_session_pairing_task_id(client_id),
                )
            case _:
                self.logger.error("Unknown sendspin event: %s", event)

    async def discover_players(self) -> None:
        """
        Attach the clients that are here and have no attached protocol.

        That is a connected client and a client registered in-process (a bridge, a light,
        a virtual player), whose player was removed, enabled again or whose output was
        switched on again. A bridge client that is not registered because its output is
        switched off is set up again by the bridge manager of the protocol it rides on.
        """
        for client in self.server_api.clients:
            client_id = client.client_id
            if client.is_connected or self.server_api.is_external_player(client_id):
                self._add_client_without_protocol(client_id)
        for client_id in self.mass.config.get_protocol_ids_of_provider(self.instance_id):
            underlying_id = self.mass.config.get_protocol_value(
                client_id, CONF_UNDERLYING_PLAYER_ID
            )
            if (
                isinstance(underlying_id, str)
                and self.server_api.get_client(client_id) is None
                and self.mass.players.wants_protocol(client_id)
            ):
                await evaluate_bridge_of(self.mass, underlying_id)

    def register_bridge_identifiers(
        self, client_id: str, identifiers: dict[IdentifierType, str]
    ) -> None:
        """
        Pre-register extra identifiers for a bridge client.

        Called by bridge managers (Chromecast, AirPlay) before registering an
        external player, so that the resulting SendspinPlayer carries the
        protocol-specific identifiers of the device it bridges.

        :param client_id: The bridge client_id that will be used for registration.
        :param identifiers: Extra identifiers to attach to the SendspinPlayer.
        """
        self._bridge_identifiers[client_id] = identifiers

    async def apply_bridge_claim(
        self,
        client_id: str,
        identifiers: dict[IdentifierType, str],
        bridge_hello: ClientHelloPayload,
        underlying_protocol_id: str,
    ) -> bool:
        """
        Reclassify an already-registered SendspinPlayer as a bridge client.

        This covers the restart race where the Cast JS receiver reconnects to
        Sendspin before Chromecast discovery gets a chance to register the
        external bridge player.
        """
        player = self.get_protocol(client_id)
        if not isinstance(player, SendspinPlayer):
            return False
        for id_type, id_value in identifiers.items():
            player.device_info.add_identifier(id_type, id_value)
        moves = underlying_protocol_id != player.underlying_protocol_id
        bridge_supported_commands: list[PlayerCommand] = []
        if bridge_hello.player_support:
            bridge_supported_commands = list(bridge_hello.player_support.supported_commands or [])
        player.control_features_pinned = True
        if PlayerCommand.VOLUME in bridge_supported_commands:
            player._attr_supported_features.add(PlayerFeature.VOLUME_SET)
        else:
            player._attr_supported_features.discard(PlayerFeature.VOLUME_SET)
        if PlayerCommand.MUTE in bridge_supported_commands:
            player._attr_supported_features.add(PlayerFeature.VOLUME_MUTE)
        else:
            player._attr_supported_features.discard(PlayerFeature.VOLUME_MUTE)
        player.is_web_player = False
        player._attr_hidden_by_default = False
        player._attr_private = False
        player._attr_expose_to_ha_by_default = True
        player._attr_type = PlayerType.PROTOCOL
        self.logger.info(
            "Bridge claim applied to existing SendspinPlayer %s (client_id=%s)",
            player.display_name,
            client_id,
        )
        if moves:
            # it belongs to another player now: the one of the protocol it rides on
            await self.mass.players.unregister(client_id)
        await self.mass.players.register(player)
        return True

    async def _apply_hass_name_override(self, player: SendspinPlayer, client_id: str) -> None:
        """Apply Home Assistant display name for ESPHome-backed Sendspin players."""
        if player.device_info.manufacturer != "ESPHome":
            return
        self._cancel_pin_idle_timeout(client_id)
        await self._end_pairing_quietly(client_id)
        if session.task is not None:
            client = self.server_api.get_client(client_id)
            if client is None or client.connection is None:
                # end_pairing only reaches an attached connection, so withdraw a pairing dial.
                session.task.cancel()
            await asyncio.wait((session.task,))
        if session.opened_management:
            self.exit_management(client_id)
        await self._refresh_player(client_id)

    async def pair_with_token(
        self, client_id: str, token_value: str, owner: str | None = None
    ) -> None:
        """
        Pair a connected or held client using its pasted pairing token.

        :param client_id: The client to pair.
        :param token_value: The client's pairing token.
        :param owner: Application-defined authorization id to bind the pairing to;
            ``None`` is a standalone pairing.
        """
        session = self._pin_sessions.get(client_id)
        if session is not None and session.attempt_running:
            raise SecurityActionError("pairing_error_concurrent")
        try:
            token = decode_psk_token(token_value)
        except ValueError as err:
            raise SecurityActionError("pairing_error_token_invalid") from err
        if token.client_id != self.pairing_id(client_id):
            raise SecurityActionError("pairing_error_token_mismatch")
        try:
            await self.server_api.initiate_pairing(
                client_id,
                PairingAttempt(
                    PairMethod.PAIRING_PSK,
                    client_id=token.client_id,
                    pairing_psk=token.pairing_psk,
                    owner=owner,
                ),
            )
        except PairingAbortError:
            # Token pairing is single-shot; unpark the connection before surfacing the failure.
            await self._end_pairing_quietly(client_id)
            raise
        except HandshakeAbortedError as err:
            # A client that does not recognize the token's PSK closes the connection
            # without an application-level error (spec); the server has disconnected it.
            raise PairingError(
                "the token was rejected by the device; make sure it is correct"
            ) from err
        except ValueError as err:
            # A held device that this server has no address to dial at.
            raise SecurityActionError("pairing_error_generic") from err
        await self._refresh_player(client_id)

    async def unpair_client(self, client_id: str) -> None:
        """Drop the pairing with a connected client (both sides forget the credential)."""
        await self.server_api.unpair(client_id)
        await self._refresh_player(client_id)

    async def set_trusted_unpaired(
        self, client_id: str, enabled: bool, *, allow_input: bool = False
    ) -> None:
        """
        Approve or revoke unpaired (unauthenticated) playback for a client.

        :param client_id: The client to approve or revoke.
        :param enabled: Whether the client may play without pairing.
        :param allow_input: Whether an approved client may also send its audio input.
        """
        if enabled:
            await self.server_api.trust_unpaired(
                client_id, approved_roles=frozenset({"source"} if allow_input else ())
            )
        else:
            await self.server_api.revoke_unpaired(client_id)
        await self._refresh_player(client_id)

    async def on_protocol_removed(self, protocol_id: str) -> None:
        """Drop the pairing and guest approval of a removed player's device."""
        # also reached for a bridge whose underlying protocol was never set up again
        await self.forget_bridge_receiver(protocol_id)
        if await self.server_api.pairing_store.record_by_client_id(protocol_id) is not None:
            await self._drop_pairing(protocol_id)
            self.logger.info(
                "Removed the pairing of client %s: its player was removed", protocol_id
            )
        await self.server_api.revoke_unpaired(protocol_id)
        await self._refresh_player(protocol_id)

    async def pair_web_player(self, pairing_token: str) -> None:
        """
        Pair the built-in web player that minted the given pairing token.

        :param pairing_token: The calling web player's version 0 pairing token.
        """
        # The token names the client it belongs to, so this works on every transport,
        # including Ingress where the session carries no client id at all.
        try:
            client_id = decode_psk_token(pairing_token).client_id
        except ValueError as err:
            raise InvalidCommand(
                "The pairing token is not valid",
                translation_key="pairing_error_token_invalid",
                translation_owner=self.translation_owner,
            ) from err
        player = await self._await_connected_client(client_id)
        if not player.is_web_player:
            raise InvalidCommand(f"Client {client_id} is not a built-in web player")
        security = player.api.connection_security
        # An unencrypted client cannot hold a pairing, same as the setup flow refuses it
        if security is None:
            return
        record = await self.server_api.pairing_store.record_by_client_id(client_id)
        # The pairing is bound to the caller's account: a guest's ends with their
        # session or access, a full user's with their account. Only pairings made
        # through the settings/setup flow are standalone.
        user = get_current_user()
        owner = credential_owner(user) if user is not None else None
        # We already paired this web player so no action needed. A record on its own is not
        # enough: the client can have lost its half, leaving a record it cannot authenticate.
        # A record bound to another account is re-paired instead (a browser keeps its
        # identity across logins), so the lifetime always follows the current caller.
        if (
            security.psk_category is PskCategory.LONG_TERM
            and record is not None
            and (record.owner is None or record.owner == owner)
        ):
            return
        try:
            await self.pair_with_token(client_id, pairing_token, owner=owner)
        except (
            SecurityActionError,
            PairingError,
            HandshakeAbortedError,
            TimeoutError,
            OSError,
        ) as err:
            # Report the reason without the request, which carries the pairing token.
            alert = error_alert(err)
            raise InvalidCommand(
                f"Cannot pair web player {client_id}",
                translation_key=alert.key,
                translation_args=alert.params,
                translation_owner=self.translation_owner,
            ) from err
        # The handshake takes a moment, in which an eviction can have missed this record.
        if owner is not None and not await _owner_has_access(owner, self.mass.webserver.auth):
            await self._evict_pairings_for_owner(owner)

    async def loaded_in_mass(self) -> None:
        """Call after the provider has been loaded."""
        await super().loaded_in_mass()
        self.unregister_cbs.append(
            self.mass.register_api_command(
                "sendspin/pair_web_player",
                self.pair_web_player,
                # Guests pair their own web player too, since party mode plays through Sendspin.
                required_scope=Scope.PLAYERS_READ,
            )
        )
        # Pairings bound to a user's access must not outlive it (guest access switched
        # off, account deleted, all sessions revoked).
        self.unregister_cbs.append(
            self.mass.webserver.auth.subscribe_user_access_revoked(self._on_user_access_revoked)
        )
        await self._remove_orphan_virtual_player_configs()
        self.sources.start()
        await self.calibration.start()
        # the speakers of the stored multi-channel players are known before any of them connects
        self._restore_multi_channel_players()
        zeroconf_interfaces: list[str] | None = None
        # a specific bind IP keeps the Sendspin mDNS on that address
        if self.mass.streams.bind_ip in WILDCARD_BIND_IPS:
            use_all_interfaces = (
                self.mass.config.get_raw_core_config_value(
                    "discovery", CONF_ZEROCONF_INTERFACES, "default"
                )
                == "all"
            )
            # looked up on each load, so a reload picks up the current addresses
            interfaces = get_zeroconf_args(use_all_interfaces)["interfaces"]
            if isinstance(interfaces, list):
                # the Sendspin server runs its mDNS on IPv4 only
                zeroconf_interfaces = [
                    ip for ip in interfaces if isinstance(ip_address(ip), IPv4Address)
                ] or None
        # Start server for handling incoming Sendspin connections from clients
        # and mDNS discovery of new clients
        try:
            await self.server_api.start_server(
                port=SENDSPIN_SERVER_PORT,
                host=self.mass.streams.bind_ip,
                advertise_addresses=[self.mass.streams.publish_ip],
            )
        except OSError as err:
            self._server_start_failed = True
            # without its listener every Sendspin player fails silently,
            # so surface this as a provider error the user can see
            self.unload_with_error(
                SetupFailedError(
                    f"Could not start the Sendspin server on port {SENDSPIN_SERVER_PORT}: {err}"
                )
            )
            return
        for address in self._manual_ip_config:
            try:
                url = _manual_client_url(address)
            except ValueError as err:
                self.logger.warning(
                    "Ignoring invalid manual Sendspin client address %s: %s", address, err
                )
                continue
            self.logger.debug("Connecting to manually configured Sendspin client at %s", url)
            self.server_api.connect_to_client(url, retry_initial_connection=True)

    async def unload(self, is_removed: bool = False) -> None:
        """
        Handle unload/close of the provider.

        Called when provider is deregistered (e.g. MA exiting or config reloading).

        :param is_removed: True when the provider is removed from the configuration.
        """
        self._unloading = True
        # first, while the speakers of a running calibration can still be given back
        await self.calibration.close()
        # call_later timers are not swept by mass.stop(), so cancel them explicitly here.
        for session in self._pin_sessions.values():
            if session.task is not None:
                session.task.cancel()
            self._cancel_pin_idle_timeout(session.client_id)
        self._pin_sessions.clear()
        for client_id in self._pending_pairing_evictions:
            self.mass.cancel_timer(_evict_session_pairing_task_id(client_id))
        self._pending_pairing_evictions.clear()
        for management_session in self._management_sessions.values():
            self.mass.cancel_timer(_management_idle_task_id(management_session.client_id))
        self._management_sessions.clear()
        self._pairing_config_snapshots.clear()
        self._hass_auto_pairer.close()
        if self._running_pairing_evictions:
            await asyncio.gather(*self._running_pairing_evictions, return_exceptions=True)
        player_ids = [player.player_id for player in self.players]
        # Stop the Sendspin server. A failed start already cleaned up after itself,
        # and closing it then raises (aiosendspin keeps a stale site reference).
        if not self._server_start_failed:
            await self.server_api.close()

        for cb in self.unregister_cbs:
            cb()
        self.unregister_cbs = []
        for remove_listener in self._report_listeners.values():
            remove_listener()
        self._report_listeners.clear()
        self._client_event_task_counts.clear()
        self._client_event_versions.clear()
        self._clients_to_add_after_event.clear()
        self._virtual_players.clear()
        self._multi_channel_speakers.clear()
        self._released_speakers.clear()
        self._sent_groups.clear()
        self._bridge_waiters.clear()

    async def get_audio_sources(self) -> list[AudioSource]:
        """Return the line-ins of the connected and approved held clients, and the calibration track."""
        return [*await self.sources.get_audio_sources(), self.calibration.audio_source]

    def get_player_input_sources(self, player_id: str) -> list[AudioSource]:
        """Return the line-in of the Sendspin client of the given player."""
        return self.sources.get_player_input_sources(player_id)

    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """Return the StreamDetails of a Sendspin line-in, or of the calibration track."""
        if item_id == CALIBRATION_SOURCE_ID:
            return self.calibration.get_stream_details()
        return await self.sources.get_stream_details(item_id, media_type)

    async def on_source_selected(
        self, source_id: str, player_id: str, owner_player_id: str, stream_session_id: str
    ) -> None:
        """Claim a Sendspin line-in and ask its client to start streaming."""
        if source_id == CALIBRATION_SOURCE_ID:
            self.calibration.on_source_selected(owner_player_id, stream_session_id)
            return
        await self.sources.on_source_selected(
            source_id, player_id, owner_player_id, stream_session_id
        )

    async def on_source_unselected(
        self, source_id: str, owner_player_id: str, stream_session_id: str
    ) -> None:
        """Release a Sendspin line-in when its stream is torn down."""
        if source_id == CALIBRATION_SOURCE_ID:
            self.calibration.on_source_unselected(owner_player_id, stream_session_id)
            return
        await self.sources.on_source_unselected(source_id, owner_player_id, stream_session_id)

    async def get_audio_stream(
        self, streamdetails: StreamDetails, seek_position: int = 0
    ) -> AsyncGenerator[bytes]:
        """Return the PCM of a Sendspin line-in or the calibration track; neither can seek."""
        source = (
            self.calibration.get_audio_stream()
            if streamdetails.item_id == CALIBRATION_SOURCE_ID
            else self.sources.get_audio_stream(streamdetails)
        )
        async with aclosing(source) as stream:
            async for chunk in stream:
                yield chunk

    def _static_delay_player(self, protocol_id: str) -> SendspinPlayer:
        """
        Return the Sendspin player behind a static delay read or write.

        :param protocol_id: Id of the Sendspin protocol to resolve.
        :raises PlayerUnavailableError: No available protocol with this id exists.
        :raises UnsupportedFeaturedException: The protocol is not a Sendspin player, or its
            player role does not accept a static delay.
        """
        player = self.mass.players.get_protocol(protocol_id)
        if player is None or not player.available:
            msg = f"Player {protocol_id} is not available"
            raise PlayerUnavailableError(msg)
        if not isinstance(player, SendspinPlayer):
            msg = f"Player {protocol_id} is not a Sendspin player"
            raise UnsupportedFeaturedException(msg)
        # A player whose role won't take a static delay has no config entry for it, so a
        # write would report success while changing nothing and a read would only ever
        # see the default.
        if not player.supports_static_delay:
            msg = f"Player {protocol_id} does not accept a Sendspin static delay"
            raise UnsupportedFeaturedException(msg)
        return player

    def _static_delay_carrier(self, player: SendspinPlayer) -> str | None:
        """
        Return the id of the protocol the stored static delay of an output belongs to.

        :param player: The Sendspin player of the output.
        :return: The id of the carrier, None for a Sendspin client of its own.
        """
        if (live_carrier_id := player.underlying_protocol_id) is None:
            return None
        # what is stored names the next carrier ahead of the client during a hand-over
        return stored_carrier_of(self.mass, player.protocol_id) or live_carrier_id

    @staticmethod
    def _check_static_delay_range(protocol_id: str, delay_ms: int) -> None:
        """
        Raise when a static delay falls outside the range Sendspin carries.

        :param protocol_id: Id of the Sendspin protocol the delay is for.
        :param delay_ms: The delay to check, in milliseconds.
        :raises InvalidDataError: delay_ms falls outside the supported range.
        """
        if not MIN_SENDSPIN_STATIC_DELAY <= delay_ms <= MAX_SENDSPIN_STATIC_DELAY:
            msg = (
                f"Static delay {delay_ms} ms for player {protocol_id} is outside the supported "
                f"range of {MIN_SENDSPIN_STATIC_DELAY}-{MAX_SENDSPIN_STATIC_DELAY} ms"
            )
            raise InvalidDataError(msg)

    def _set_aiosendspin_log_level(self) -> None:
        """Keep aiosendspin's (very chatty) logging quiet unless verbose logging is enabled."""
        # aiosendspin logs every protocol message of every client session at debug
        # level, so only pass that through when verbose logging is enabled
        if self.logger.isEnabledFor(VERBOSE_LOG_LEVEL):
            logging.getLogger("aiosendspin").setLevel(logging.DEBUG)
        else:
            logging.getLogger("aiosendspin").setLevel(self.logger.level + 10)

    def _streams_audio(self) -> bool:
        """Return whether the Sendspin server streams audio to any of its groups."""
        return any(client.group.has_active_stream for client in self.server_api.clients)

    def _add_client_without_protocol(self, client_id: str) -> None:
        """Add a client that has no protocol, unless its player does not want one."""
        # a speaker of a multi-channel player is left to that player
        if self.get_protocol(client_id) is not None or client_id in self._multi_channel_speakers:
            return
        if client_id in self._client_event_versions:
            # its add, update or removal that is being handled may be past its checks already,
            # so the client is looked at again once that is done
            self._clients_to_add_after_event.add(client_id)
            return
        if not self.mass.players.wants_protocol(client_id):
            return
        event_version = self._begin_client_event(client_id)
        self.mass.create_task(self._handle_client_added(client_id, event_version))

    def _begin_client_event(self, client_id: str) -> int:
        """Increment version and in-flight task count for a client event."""
        version = self._client_event_versions.get(client_id, 0) + 1
        self._client_event_versions[client_id] = version
        self._client_event_task_counts[client_id] = (
            self._client_event_task_counts.get(client_id, 0) + 1
        )
        return version

    def _finish_client_event(self, client_id: str) -> None:
        """Drop in-flight bookkeeping and prune version state when idle."""
        task_count = self._client_event_task_counts.get(client_id, 0)
        if task_count <= 1:
            self._client_event_task_counts.pop(client_id, None)
            self._client_event_versions.pop(client_id, None)
            if client_id in self._clients_to_add_after_event:
                self._clients_to_add_after_event.discard(client_id)
                client = self.server_api.get_client(client_id)
                if client is not None and (
                    client.is_connected or self.server_api.is_external_player(client_id)
                ):
                    self._add_client_without_protocol(client_id)
            return
        self._client_event_task_counts[client_id] = task_count - 1

    def _is_current_client_event(self, client_id: str, event_version: int) -> bool:
        """Return True if the event version is still the latest for the client."""
        return self._client_event_versions.get(client_id) == event_version

    async def _apply_hass_esphome_enrichment(self, players: Sequence[SendspinBasePlayer]) -> None:
        """
        Apply Home Assistant-sourced enrichment to ESPHome-backed Sendspin players.

        Applies the HA display name. Players are correlated by the MAC address they
        report.
        """
        mac_players = [
            (player, mac_address)
            for player in players
            if (mac_address := _reported_mac_address(player))
        ]
        if not mac_players:
            return
        hass = cast("HomeAssistantProvider | None", self.mass.get_provider("hass"))
        if hass is None or not hass.available:
            return
        try:
            device_infos = await hass.get_media_player_device_infos(
                [mac_address for _, mac_address in mac_players], platform="esphome"
            )
        except Exception as err:  # noqa: BLE001 - the home assistant enrichment is optional
            self.logger.warning("Failed to apply Home Assistant enrichment: %s", err)
            return
        for player, mac_address in mac_players:
            device_info = device_infos.get(mac_address)
            if device_info is not None and device_info["name"]:
                player._attr_name = device_info["name"]

    async def _refresh_hass_esphome_enrichment(self) -> None:
        """Re-apply the HA enrichment to all registered players that report a MAC address (in place)."""
        players = [
            player
            for player in self.players
            if isinstance(player, SendspinBasePlayer) and _reported_mac_address(player)
        ]
        if not players:
            return
        await self._apply_hass_esphome_enrichment(players)
        for player in players:
            player.update_state()

    async def _handle_client_added(self, client_id: str, event_version: int) -> None:  # noqa: PLR0915
        """Handle a new client connection asynchronously."""
        try:
            if self._unloading:
                return
            sendspin_client = self.server_api.get_client(client_id)
            if sendspin_client is None:
                self.logger.debug("Client %s disconnected before add handling started", client_id)
                return
            bridge_hello_snapshot = None
            if (
                client_id in self._bridge_identifiers
                and (bridge_hello := sendspin_client.info_or_none) is not None
            ):
                # Snapshot the bridges hello before a reconnect can overwrite it
                bridge_hello_snapshot = deepcopy(bridge_hello)
            if pending_event := self._pending_unregisters.get(client_id):
                self.logger.debug(
                    "Waiting for pending unregister of %s before registering", client_id
                )
                await pending_event.wait()
                if not self._is_current_client_event(client_id, event_version):
                    self.logger.debug("Skipping stale add event for %s after waiting", client_id)
                    return
            # Check if client still exists (may have disconnected while waiting)
            sendspin_client = self.server_api.get_client(client_id)
            if sendspin_client is None:
                self.logger.debug("Client %s disconnected before hello completed", client_id)
                return
            if not await self._await_client_hello(client_id, sendspin_client):
                return
            if not self._is_current_client_event(client_id, event_version):
                self.logger.debug("Skipping stale add event for %s", client_id)
                return
            if client_id in self._multi_channel_speakers:
                # a speaker of a multi-channel player is no protocol of its own
                await self._auto_trust_guest_access(client_id, sendspin_client, event_version)
                self._refresh_speaker(client_id)
                return
            await self._auto_trust_guest_access(client_id, sendspin_client, event_version)
            existing_player = self.mass.players.get_player(client_id)
            preserved_identifiers = (
                dict(existing_player.device_info.identifiers) if existing_player is not None else {}
            )
            if existing_player is not None:
                # the new object takes the place of the attached one on its player
                self.logger.debug("Refreshing existing player object for %s", client_id)
                await self.mass.players.unregister(client_id)
                if not self._is_current_client_event(client_id, event_version):
                    self.logger.debug("Skipping stale add event for %s after unregister", client_id)
                    return
                sendspin_client = self.server_api.get_client(client_id)
                if sendspin_client is None:
                    self.logger.debug("Client %s disconnected after unregister", client_id)
                    return

            extra_ids = self._bridge_identifiers.pop(client_id, None)
            player = SendspinPlayer(self, client_id, initial_hello=bridge_hello_snapshot)
            if isinstance(existing_player, SendspinPlayer):
                player.preserve_control_features_from(existing_player)
            # Apply any bridge identifiers that were pre-registered by the bridge manager.
            # This enables cross-protocol matching (e.g., Sendspin ↔ Chromecast via CAST_UUID).
            if extra_ids:
                for id_type, id_value in extra_ids.items():
                    player.device_info.add_identifier(id_type, id_value)
            for id_type, id_value in preserved_identifiers.items():
                player.device_info.add_identifier(id_type, id_value)
            # asked with the object: a browser is no output of the player its config names
            if not self.mass.players.wants_protocol(client_id, player):
                # nothing is set up for a client of a disabled player or a switched off output
                self.logger.debug("Ignoring disabled sendspin client: %s", client_id)
                return
            # the client can report its state before the attach, while the protocol does not
            # follow it yet, and a later connection of it may not report it again
            if isinstance(player, SendspinPlayer):
                player.take_volume_reports()
            try:
                await self._auto_trust_guest_access(client_id, sendspin_client, event_version)
                self.logger.debug("Client %s connected", client_id)
                await self._apply_hass_esphome_enrichment([player])
                if not self._is_current_client_event(client_id, event_version):
                    self.logger.debug(
                        "Skipping stale add event for %s after HA enrichment", client_id
                    )
                    return
                if client_id in self._multi_channel_speakers:
                    # it went up in a multi-channel player meanwhile
                    return
                await self.mass.players.register(player)
            except AlreadyRegisteredError:
                self.logger.debug(
                    "Client %s already registered while handling add event", client_id
                )
                player._unsubscribe_client_callbacks()
            else:
                # register skips a disabled player and any player during shutdown
                if mac_player_id and self.mass.players.get_player(client_id) is player:
                    self.mass.players.delete_player_config(
                        mac_player_id, replacement_player_id=client_id
                    )
        finally:
            self._finish_client_event(client_id)

    async def _await_client_hello(self, client_id: str, sendspin_client: SendspinClient) -> bool:
        """
        Wait for a just-connected client's hello, reporting whether it arrived.

        ``ClientAddedEvent`` fires before the hello handshake completes, so everything
        that reads the client's advertisement has to wait for it first.

        :param client_id: The connected client, for logging.
        :param sendspin_client: The client whose hello is awaited.
        """
        for _ in range(50):  # Wait up to 5 seconds
            if sendspin_client.info_or_none is not None:
                return True
            await asyncio.sleep(0.1)
        self.logger.warning("Client %s hello not received within timeout", client_id)
        return False

    async def _auto_trust_guest_access(
        self, client_id: str, sendspin_client: SendspinClient, event_version: int
    ) -> None:
        """
        Approve a device that offers guest access, so it plays without any setup step.

        This approval only carries playback and the device stays free to withdraw it,
        so there is nothing for the user to decide. A device with a role that needs pairing,
        such as a line-in, is left to the setup step instead.

        :param client_id: The connected client to approve.
        :param sendspin_client: That client, for its hello and negotiated roles.
        :param event_version: The client event this runs for, re-checked before writing.
        """
        info = sendspin_client.info_or_none
        if info is None or not info.unpaired_access.enabled:
            return
        # A live long-term handshake is the only proof of a pairing: a record can outlive the
        # client's own half, and that device reconnects as a guest needing approval again.
        security = sendspin_client.connection_security
        if security is not None and security.psk_category is PskCategory.LONG_TERM:
            return
        if any(role_requires_pairing(role_id) for role_id in sendspin_client.negotiated_role_ids):
            return
        if await self.server_api.pairing_store.trusted_unpaired(client_id) is not None:
            return
        if not self._is_current_client_event(client_id, event_version):
            # the store reads above suspended; the hello this decision rests on may be gone
            self.logger.debug("Skipping stale guest approval for %s", client_id)
            return
        self.logger.debug("Approving guest access for %s", client_id)
        await self.server_api.trust_unpaired(client_id)

    async def _handle_client_removed(self, client_id: str, event_version: int) -> None:
        """Handle a client disconnection asynchronously."""
        try:
            if self._unloading:
                return
            self.logger.debug("Client %s disconnected", client_id)
            if not self._is_current_client_event(client_id, event_version):
                self.logger.debug("Skipping stale remove event for %s", client_id)
                return
            unregister_event = asyncio.Event()
            self._pending_unregisters[client_id] = unregister_event
            try:
                await self.mass.players.unregister(client_id)
            finally:
                self._pending_unregisters.pop(client_id, None)
                unregister_event.set()
        finally:
            self._finish_client_event(client_id)

    async def _handle_client_updated(self, client_id: str, event_version: int) -> None:
        """Handle a client whose hello payload changed on reconnect."""
        try:
            if self._unloading:
                return
            if pending_event := self._pending_unregisters.get(client_id):
                self.logger.debug("Waiting for pending unregister of %s before updating", client_id)
                await pending_event.wait()
                if not self._is_current_client_event(client_id, event_version):
                    self.logger.debug("Skipping stale update event for %s after waiting", client_id)
                    return
            sendspin_client = self.server_api.get_client(client_id)
            if sendspin_client is None:
                return
            if not self._is_current_client_event(client_id, event_version):
                self.logger.debug("Skipping stale update event for %s", client_id)
                return
            existing_player = self.get_protocol(client_id)
            if not isinstance(existing_player, SendspinBasePlayer):
                return
            previous_device_info = existing_player.device_info
            was_session_only = existing_player.session_only
            existing_player._refresh_client_info(sendspin_client)
            await self._auto_trust_guest_access(client_id, sendspin_client, event_version)
            if isinstance(existing_player, SendspinPlayer):
                existing_player.restore_bridge_identity(previous_device_info)
            await self._apply_hass_esphome_enrichment([existing_player])
            if not self._is_current_client_event(client_id, event_version):
                self.logger.debug("Skipping stale update event for %s after refresh", client_id)
                return
            if client_id in self._multi_channel_speakers:
                # it went up in a multi-channel player meanwhile
                return
            if was_session_only != existing_player.session_only:
                # whether it is a player of its own while connected is fixed at attach
                existing_player._attr_underlying_protocol_id = None
                existing_player._attr_role = (
                    ProtocolRole.NATIVE
                    if existing_player.session_only
                    else self._device_role(existing_player)
                )
                await self.mass.players.unregister(client_id)
            await self.mass.players.register(existing_player)
        finally:
            self._finish_client_event(client_id)

    def _get_virtual_player_config_owner(self, player_id: str) -> str | None:
        """Return the owner instance id from a stored virtual player config, if any."""
        raw_conf = self.mass.config.get_protocol_record(player_id)
        if raw_conf is None or raw_conf.get("provider") != self.instance_id:
            return None
        values = raw_conf.get("values")
        if not isinstance(values, dict):
            return None
        return cast("str | None", values.get(CONF_VIRTUAL_PLAYER_OWNER))

    async def loaded_in_mass(self) -> None:
        """Call after the provider has been loaded."""
        await super().loaded_in_mass()
        # Start server for handling incoming Sendspin connections from clients
        # and mDNS discovery of new clients
        await self.server_api.start_server(
            port=8927,
            host=self.mass.streams.bind_ip,
            advertise_addresses=[cast("str", self.mass.streams.publish_ip)],
        )
        for address in self._manual_ip_config:
            try:
                url = _manual_client_url(address)
            except ValueError as err:
                self.logger.warning(
                    "Ignoring invalid manual Sendspin client address %s: %s", address, err
                )
                continue
            self.logger.debug("Connecting to manually configured Sendspin client at %s", url)
            self.server_api.connect_to_client(
                url,
                retry_initial_connection=True,
                retry_indefinitely=True,
            )

    async def unload(self, is_removed: bool = False) -> None:
        """
        Handle unload/close of the provider.

        Called when provider is deregistered (e.g. MA exiting or config reloading).

        :param is_removed: True when the provider is removed from the configuration.
        """
        # Disconnect all clients before stopping the server
        clients = list(self.server_api.clients)
        disconnect_tasks = []
        for client in clients:
            self.logger.debug("Disconnecting client %s", client.client_id)
            disconnect_tasks.append(client.disconnect(retry_connection=False))
        if disconnect_tasks:
            results = await asyncio.gather(*disconnect_tasks, return_exceptions=True)
            for client, result in zip(clients, results, strict=True):
                if isinstance(result, Exception):
                    self.logger.warning(
                        "Error disconnecting client %s: %s", client.client_id, result
                    )

        # Stop the Sendspin server
        await self.server_api.close()

        for cb in self.unregister_cbs:
            cb()
        self.unregister_cbs = []
