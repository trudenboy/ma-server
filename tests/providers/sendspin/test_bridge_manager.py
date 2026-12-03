"""Tests for the shared Sendspin bridge manager lifecycle reconciliation."""

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.errors import PlayerCommandFailed

from music_assistant.constants import CONF_PROTOCOL_EXPERIMENTAL_NOTE, CONF_PROTOCOL_PARENT_ID
from music_assistant.providers.chromecast import sendspin_bridge as bridge_module
from music_assistant.providers.chromecast.constants import (
    CONF_SENDSPIN_OPT_OUT_PENDING,
    CONF_SENDSPIN_UNSUPPORTED,
    SENDSPIN_CAST_EXPERIMENTAL_NOTE,
)
from music_assistant.providers.chromecast.sendspin_bridge import (
    SendspinBridgeManager as CastSendspinBridgeManager,
)
from music_assistant.providers.sendspin import constants as sendspin_constants
from music_assistant.providers.sendspin.bridge_manager import SendspinBridgeManagerBase


class FakeBridge:
    """Minimal Sendspin bridge implementation for testing."""

    def __init__(self, sendspin_server: Any, protocol: Any = None) -> None:
        """Initialize the fake bridge."""
        self.sendspin_server = sendspin_server
        self.protocol = protocol
        self.started = False
        self.stopped = False

    @property
    def is_registered(self) -> bool:
        """Return whether the bridge is registered with Sendspin."""
        return self.started and not self.stopped

    async def start(self) -> None:
        """Register the bridge as an external Sendspin client."""
        self.started = True

    async def stop(self) -> None:
        """Stop and unregister the bridge."""
        self.stopped = True


class FakeBridgeManager(SendspinBridgeManagerBase[FakeBridge]):
    """Concrete bridge manager with controllable policy for testing."""

    policy_result = True

    def qualifies(self, protocol: Any) -> bool:
        """Return whether provider policy wants a bridge for this protocol."""
        return self.policy_result

    def _own_client_id(self, protocol: Any) -> str | None:
        """Return the Sendspin client_id a bridge gives the device of the given protocol."""
        return f"spb_{protocol.protocol_id}"

    def _create_bridge(self, protocol: Any) -> FakeBridge:
        """Create a (not yet started) bridge instance for the given protocol."""
        return FakeBridge(self.sendspin_server, protocol)


class _Environment:
    """A bridge manager with a mocked server around it."""

    def __init__(self) -> None:
        """Build the manager and one attached protocol of its provider."""
        # the protocols the controller holds, the protocol records, the player records
        self.protocols: dict[str, Any] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.player_records: dict[str, Any] = {f"players/{PLAYER_ID}": {"enabled": True}}
        # the protocols the server does not want attached (switched off, player disabled)
        self.unwanted: set[str] = set()
        mass = MagicMock()
        mass.subscribe = MagicMock(return_value=MagicMock())
        mass.players.subscribe_player_state_update = MagicMock(return_value=MagicMock())
        mass.create_task = MagicMock()
        mass.config.get_raw_player_config_value = MagicMock(return_value=None)
        external_clients: set[str] = set()
        sendspin_server = mass.get_provider.return_value.server_api
        sendspin_server.is_external_player = MagicMock(side_effect=external_clients.__contains__)
        mass.external_clients = external_clients
        provider = MagicMock()
        provider.mass = mass
        provider.get_protocol = lambda protocol_id: self.protocols.get(protocol_id)
        provider.logger = logging.getLogger("test.bridge_manager")
        self.provider = provider
        self.manager = FakeBridgeManager(provider)
        provider.bridge_manager = self.manager
        self.protocol = self.attach(BASE_ID)

    def attach(self, protocol_id: str) -> Any:
        """
        Attach a new protocol object of the provider to the player.

        :param protocol_id: Id of the protocol.
        """
        protocol = MagicMock()
        protocol.protocol_id = protocol_id
        protocol.display_name = "Test Player"
        protocol.provider = self.provider
        protocol.player = self.player
        protocol._on_detach_callbacks = []
        self.protocols[protocol_id] = protocol
        self.player.attached_protocols[protocol_id] = protocol
        self.provider.protocols = list(self.protocols.values())
        return protocol

    def detach(self, protocol: Any) -> None:
        """
        Detach a protocol the way the controller does: it runs the detach callbacks.

        :param protocol: The protocol object to detach.
        """
        self.protocols.pop(protocol.protocol_id, None)
        self.player.attached_protocols.pop(protocol.protocol_id, None)
        protocol.player = None
        callbacks, protocol._on_detach_callbacks = protocol._on_detach_callbacks, []
        for callback in callbacks:
            callback()

    def store_client(self, *, underlying_id: str = BASE_ID, enabled: bool = True) -> None:
        """
        Store the protocol record of the bridge client, as its attach does.

        :param underlying_id: The protocol the client rides on.
        :param enabled: Whether its output is switched on.
        """
        self.records[CLIENT_ID] = {
            "protocol_id": CLIENT_ID,
            "provider": "sendspin",
            "player_id": PLAYER_ID,
            "enabled": enabled,
            "values": {CONF_UNDERLYING_PLAYER_ID: underlying_id},
        }


async def test_bridge_created_for_an_attached_protocol() -> None:
    """A protocol attached to its player gets a bridge while Sendspin is loaded."""
    env = _Environment()

    await env.manager.evaluate_bridge(env.protocol)

    bridge = env.manager.get_bridge(BASE_ID)
    assert bridge is not None
    assert bridge.is_registered


    def test_denied_while_airplay_bridge_holds_the_other_mac_form(self) -> None:
        """Test the deny also holds before AirPlay discovery has linked the device."""
        manager, mass, cast_player = self._make_cast_environment()
        parent = MagicMock()
        parent.get_output_protocol_by_domain = MagicMock(return_value=None)
        mass.players.get_player = MagicMock(return_value=parent)
        # AirPlay's bridge registers under the locally-administered form (0xAA ^ 0x02)
        mass.external_clients.add("spb_a8bbccddeeff")

        assert manager._should_have_bridge(cast_player) is False

    @pytest.mark.asyncio
    async def test_bridge_client_under_the_same_mac_is_left_alone(self) -> None:
        """Test a client another bridge registered under the same id is neither claimed nor replaced."""
        manager, mass, cast_player = self._make_cast_environment()
        parent = MagicMock()
        parent.get_output_protocol_by_domain = MagicMock(return_value=None)
        mass.players.get_player = MagicMock(
            side_effect=lambda player_id, *_: parent if player_id == "parent_1" else cast_player
        )
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        mass.external_clients.add(client_id)

        with patch.object(manager, "_create_bridge", return_value=AsyncMock()) as create_bridge:
            await manager.setup_bridge(cast_player)

        create_bridge.assert_not_called()
        assert not manager._claimed_clients

    def test_own_bridge_is_not_denied(self) -> None:
        """Test the Cast bridge's own registered client does not deny the bridge."""
        manager, mass, cast_player = self._make_cast_environment()
        parent = MagicMock()
        parent.get_output_protocol_by_domain = MagicMock(return_value=None)
        mass.players.get_player = MagicMock(return_value=parent)
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        mass.external_clients.add(client_id)
        manager._bridges[cast_player.player_id] = MagicMock()

        assert manager._should_have_bridge(cast_player) is True

    @pytest.mark.asyncio
    async def test_self_connected_receiver_is_claimed(self) -> None:
        """Test a Cast receiver that reconnected on its own is adopted."""
        manager, mass, cast_player = self._make_cast_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        mass.get_provider.return_value.apply_bridge_claim = AsyncMock(return_value=True)

        assert await manager._try_claim_existing(cast_player) is True
        assert manager._claimed_clients == {cast_player.player_id: client_id}

    def test_denied_after_the_device_reported_it_cannot_run_sendspin(self) -> None:
        """Test a device that failed once is not offered the bridge again at all."""
        manager, mass, cast_player = self._make_cast_environment()
        parent = MagicMock()
        parent.get_output_protocol_by_domain = MagicMock(return_value=None)
        mass.players.get_player = MagicMock(return_value=parent)
        assert manager._should_have_bridge(cast_player) is True

        mass.config.get_raw_player_config_value = MagicMock(
            side_effect=lambda _player_id, key, default=None: (
                True if key == CONF_SENDSPIN_UNSUPPORTED else default
            )
        )

        assert manager._should_have_bridge(cast_player) is False

    def test_unsupported_skip_is_logged_once_at_info(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test a device flagged unsupported logs why its bridge is skipped, once."""
        manager, mass, cast_player = self._make_cast_environment()
        mass.config.get_raw_player_config_value = MagicMock(
            side_effect=lambda _player_id, key, default=None: (
                True if key == CONF_SENDSPIN_UNSUPPORTED else default
            )
        )

        with caplog.at_level(logging.INFO, logger=manager.logger.name):
            assert manager._should_have_bridge(cast_player) is False
            assert manager._should_have_bridge(cast_player) is False

        records = [r for r in caplog.records if "cannot run Sendspin" in r.message]
        assert len(records) == 1
        assert records[0].levelno == logging.INFO

    def test_blocklist_message_only_repeats_after_policy_change(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test repeated blocklist checks only log when the policy result changes."""
        manager, _, cast_player = self._make_cast_environment()
        cast_player.device_info.manufacturer = "Harman Luxury Audio"
        cast_player.protocol_parent_id = None

    await env.manager.evaluate_bridge(env.protocol)

    assert env.manager.get_bridge(BASE_ID) is None


async def test_no_bridge_for_an_object_that_is_not_the_attached_one() -> None:
    """An object the controller does not hold under its id gets no bridge."""
    env = _Environment()
    del env.protocols[BASE_ID]

    await env.manager.evaluate_bridge(env.protocol)

    assert env.manager.get_bridge(BASE_ID) is None


async def test_no_bridge_without_sendspin() -> None:
    """Without the Sendspin provider there is no server to register a bridge with."""
    env = _Environment()
    env.mass.get_provider = MagicMock(return_value=None)

    await env.manager.evaluate_bridge(env.protocol)

    assert env.manager.get_bridge(BASE_ID) is None


async def test_bridge_stops_when_its_protocol_is_detached() -> None:
    """A device that is gone, a disabled player or an unloading provider takes the bridge along."""
    env = _Environment()
    await env.manager.evaluate_bridge(env.protocol)
    bridge = env.manager.get_bridge(BASE_ID)
    assert bridge is not None

    env.detach(env.protocol)
    await asyncio.sleep(0)

    assert env.manager.get_bridge(BASE_ID) is None
    assert bridge.stopped
    env.mass.players.remove_protocol.assert_not_awaited()


async def test_protocol_attached_again_gets_a_new_bridge() -> None:
    """The bridge of a protocol found again is built anew, after the old one went."""
    env = _Environment()
    await env.manager.evaluate_bridge(env.protocol)
    old_bridge = env.manager.get_bridge(BASE_ID)
    assert old_bridge is not None

    env.detach(env.protocol)
    new_protocol = env.attach(BASE_ID)
    await env.manager.evaluate_bridge(new_protocol)

    new_bridge = env.manager.get_bridge(BASE_ID)
    assert old_bridge.stopped
    assert new_bridge is not None
    assert new_bridge.protocol is new_protocol


async def test_bridge_stops_when_its_output_is_switched_off() -> None:
    """The user switching the Sendspin output off takes the bridge away, its config stays."""
    env = _Environment()
    await env.manager.evaluate_bridge(env.protocol)
    bridge = env.manager.get_bridge(BASE_ID)
    assert bridge is not None

    env.store_client(enabled=False)
    env.unwanted.add(CLIENT_ID)
    # what the Sendspin protocol of the bridge asks for when it is detached
    await evaluate_bridge_of(env.mass, BASE_ID)

        assert evaluate_mock.await_count == 2
        assert not manager._pending_bridge_evaluations


class TestCastBridgeOptIn:
    """Tests for the experimental opt-in of the Sendspin Cast bridge."""

    @staticmethod
    def _make_environment() -> tuple[
        CastSendspinBridgeManager, MagicMock, MagicMock, dict[str, Any], list[Any], list[str]
    ]:
        """
        Build a cast bridge manager with dict-backed player configs.

        :return: Tuple of (manager, mass, cast_player, player_configs, scheduled, write_order).
        """
        manager, mass, cast_player = TestCastBridgePolicy._make_cast_environment()
        # a device with AirPlay is hard-denied by policy, so give it a plain Cast parent
        parent = MagicMock()
        parent.get_output_protocol_by_domain = MagicMock(return_value=None)
        mass.players.get_player = MagicMock(return_value=parent)
        player_configs: dict[str, Any] = {}
        scheduled: list[Any] = []
        # both config writes land in one log, so a test can assert their relative order
        write_order: list[str] = []

        def get_raw(player_id: str, key: str, default: Any = None) -> Any:
            values = (player_configs.get(f"players/{player_id}") or {}).get("values", {})
            return values.get(key, default)

        def set_raw(player_id: str, key: str, value: Any) -> None:
            conf = player_configs.setdefault(f"players/{player_id}", {})
            conf.setdefault("values", {})[key] = value
            if key == CONF_PROTOCOL_EXPERIMENTAL_NOTE:
                write_order.append("note")

        async def save(player_id: str, values: dict[str, Any]) -> None:
            player_configs.setdefault(f"players/{player_id}", {}).update(values)
            write_order.append("save")

        mass.config.get = MagicMock(
            side_effect=lambda key, default=None: player_configs.get(key, default)
        )
        mass.config.get_raw_player_config_value = MagicMock(side_effect=get_raw)
        mass.config.set_raw_player_config_value = MagicMock(side_effect=set_raw)
        mass.config.save_player_config = AsyncMock(side_effect=save)
        mass.create_task = MagicMock(
            side_effect=lambda target, *_a, **_kw: scheduled.append(target)
        )
        return manager, mass, cast_player, player_configs, scheduled, write_order

    @pytest.mark.asyncio
    async def test_new_device_is_flagged_and_left_switched_off(self) -> None:
        """Test a device that never had the bridge keeps it off for the user to opt in."""
        manager, _, cast_player, player_configs, scheduled, order = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None

        player_configs[f"players/{cast_player.player_id}"] = {"enabled": True}

        async def fake_super(player: Any) -> None:
            """Register the bridge the way a real setup would, link included."""
            player_configs[f"players/{client_id}"] = {
                "enabled": True,
                "values": {"protocol_parent_id": "parent_1"},
            }
            player_configs["players/parent_1"] = {"enabled": True}
            manager._bridges[player.player_id] = MagicMock()

        with patch.object(SendspinBridgeManagerBase, "evaluate_bridge", side_effect=fake_super):
            await manager.evaluate_bridge(cast_player)
        assert len(scheduled) == 1
        await scheduled[0]

        assert player_configs[f"players/{client_id}"]["enabled"] is False
        assert (
            player_configs[f"players/{client_id}"]["values"][CONF_PROTOCOL_EXPERIMENTAL_NOTE]
            == SENDSPIN_CAST_EXPERIMENTAL_NOTE
        )
        # the note is what stops the next evaluation from retrying, so it must come last
        assert order == ["save", "note"]

    @pytest.mark.asyncio
    async def test_device_that_already_had_the_bridge_keeps_it_on(self) -> None:
        """Test an existing setup is flagged as experimental but not switched off."""
        manager, mass, cast_player, player_configs, scheduled, _ = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        player_configs[f"players/{cast_player.player_id}"] = {"enabled": True}
        player_configs[f"players/{client_id}"] = {
            "enabled": True,
            "values": {"protocol_parent_id": "parent_1"},
        }
        player_configs["players/parent_1"] = {"enabled": True}

        async def fake_super(player: Any) -> None:
            manager._bridges[player.player_id] = MagicMock()

        with patch.object(SendspinBridgeManagerBase, "evaluate_bridge", side_effect=fake_super):
            await manager.evaluate_bridge(cast_player)
        assert len(scheduled) == 1
        await scheduled[0]

        assert player_configs[f"players/{client_id}"]["enabled"] is True
        mass.config.save_player_config.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_already_flagged_device_is_left_alone(self) -> None:
        """Test a device that carries the warning already does no further work."""
        manager, mass, cast_player, player_configs, scheduled, _ = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        player_configs[f"players/{client_id}"] = {
            "enabled": False,
            "values": {
                "protocol_parent_id": "parent_1",
                CONF_PROTOCOL_EXPERIMENTAL_NOTE: SENDSPIN_CAST_EXPERIMENTAL_NOTE,
            },
        }
        manager._bridges[cast_player.player_id] = MagicMock()

        with patch.object(SendspinBridgeManagerBase, "evaluate_bridge", new=AsyncMock()):
            await manager.evaluate_bridge(cast_player)

        assert not scheduled
        mass.config.set_raw_player_config_value.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_warning_text_is_authored(self) -> None:
        """Test the note the output renders resolves to a string that exists."""
        manager, _, cast_player, player_configs, _, _ = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        player_configs[f"players/{client_id}"] = {
            "enabled": True,
            "values": {"protocol_parent_id": "parent_1"},
        }
        player_configs["players/parent_1"] = {"enabled": True}
        manager._bridges[cast_player.player_id] = MagicMock()

        await manager._flag_bridge_experimental(cast_player.player_id, client_id, disable=False)

        values = player_configs[f"players/{client_id}"]["values"]
        assert values[CONF_PROTOCOL_EXPERIMENTAL_NOTE] == SENDSPIN_CAST_EXPERIMENTAL_NOTE
        # the note is rendered as an alert, so guard the authored string against drift
        strings = json.loads(
            (Path(sendspin_constants.__file__).resolve().parent / "strings.json").read_text(
                encoding="utf-8"
            )
        )
        assert SENDSPIN_CAST_EXPERIMENTAL_NOTE in strings["config_entries"]

    @pytest.mark.asyncio
    async def test_bridge_without_a_persisted_link_is_not_switched_off(self) -> None:
        """Test the bridge stays as-is while there is no toggle to opt back in with."""
        manager, mass, cast_player, player_configs, _, _ = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        player_configs[f"players/{client_id}"] = {"enabled": True}
        manager._bridges[cast_player.player_id] = MagicMock()

        manager._bridges[cast_player.player_id] = MagicMock()
        with (
            patch.object(bridge_module, "SENDSPIN_LINK_WAIT_TRIES", 2),
            patch.object(bridge_module, "SENDSPIN_LINK_WAIT_INTERVAL", 0),
        ):
            await manager._flag_bridge_experimental(cast_player.player_id, client_id, disable=True)

        assert player_configs[f"players/{client_id}"]["enabled"] is True
        assert CONF_PROTOCOL_EXPERIMENTAL_NOTE not in player_configs[f"players/{client_id}"].get(
            "values", {}
        )
        mass.config.save_player_config.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_missed_opt_out_is_retried_on_the_next_evaluation(self) -> None:
        """Test a device whose link never landed still gets switched off later."""
        manager, _, cast_player, player_configs, scheduled, _ = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        # what a previous run left behind: bridged and marked, but never switched off
        # because its protocol link had not been persisted yet
        player_configs[f"players/{cast_player.player_id}"] = {
            "enabled": True,
            "values": {CONF_SENDSPIN_OPT_OUT_PENDING: True},
        }
        player_configs[f"players/{client_id}"] = {
            "enabled": True,
            "values": {"protocol_parent_id": "parent_1"},
        }
        player_configs["players/parent_1"] = {"enabled": True}

        async def fake_super(player: Any) -> None:
            manager._bridges[player.player_id] = MagicMock()

        with patch.object(SendspinBridgeManagerBase, "evaluate_bridge", side_effect=fake_super):
            await manager.evaluate_bridge(cast_player)
        assert len(scheduled) == 1
        await scheduled[0]

        assert player_configs[f"players/{client_id}"]["enabled"] is False
        # settled now, so the marker is cleared and nothing retries again
        assert not player_configs[f"players/{cast_player.player_id}"]["values"][
            CONF_SENDSPIN_OPT_OUT_PENDING
        ]

    @pytest.mark.asyncio
    async def test_the_wait_gives_up_as_soon_as_the_bridge_is_taken_away(self) -> None:
        """Test a bridge denied mid-wait stops the poll instead of running it out."""
        manager, mass, cast_player, player_configs, _, _ = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        player_configs[f"players/{client_id}"] = {"enabled": True}
        polls = 0

        def get_raw(_player_id: str, key: str, default: Any = None) -> Any:
            nonlocal polls
            if key == CONF_PROTOCOL_PARENT_ID:
                polls += 1
                # the device turns out to speak AirPlay too, so policy pulls the bridge
                manager._bridges.pop(cast_player.player_id, None)
            return default

        manager._bridges[cast_player.player_id] = MagicMock()
        mass.config.get_raw_player_config_value = MagicMock(side_effect=get_raw)

        with patch.object(bridge_module, "SENDSPIN_LINK_WAIT_INTERVAL", 0):
            assert await manager._wait_for_protocol_link(cast_player.player_id, client_id) is False

        # one look for the link, then the next round sees the bridge is gone and stops
        assert polls == 1

    @pytest.mark.asyncio
    async def test_bridge_gone_after_the_wait_is_not_written_to(self) -> None:
        """Test a bridge that went away is not switched off, since its config may be gone."""
        manager, mass, cast_player, player_configs, _, _ = self._make_environment()
        client_id = manager._bridge_client_id(cast_player)
        assert client_id is not None
        player_configs[f"players/{client_id}"] = {
            "enabled": True,
            "values": {"protocol_parent_id": "parent_1"},
        }
        player_configs["players/parent_1"] = {"enabled": True}

        await manager._flag_bridge_experimental(cast_player.player_id, client_id, disable=True)

        mass.config.set_raw_player_config_value.assert_not_called()
        mass.config.save_player_config.assert_not_awaited()


class TestCastFatalAudioError:
    """Tests for a Cast device that reports it cannot run the Sendspin receiver."""

    @pytest.mark.asyncio
    async def test_unsupported_device_is_not_offered_the_bridge_again(self) -> None:
        """Test the device is recorded as unsupported and its bridge re-evaluated away."""
        raw_values: dict[tuple[str, str], Any] = {}
        # the resolve and the re-evaluation share one log: the re-evaluation tears the
        # bridge down, which cancels the future the play command waits on
        order: list[str] = []

        mass = MagicMock()
        mass.config.set_raw_player_config_value = MagicMock(
            side_effect=lambda player_id, key, value: raw_values.__setitem__(
                (player_id, key), value
            )
        )

        async def evaluate(_player: Any) -> None:
            order.append("evaluate")

        bridge = MagicMock(spec=bridge_module.SendspinChromecastBridge)
        bridge.mass = mass
        bridge.logger = logging.getLogger("test.cast_bridge")
        bridge._bridge_client_id = "spb_aabbccddeeff"
        bridge.cast_player = MagicMock()
        bridge.cast_player.player_id = "cc_player"
        bridge.cast_player.display_name = "Cast Speaker"
        bridge.provider = MagicMock()
        bridge.provider.bridge_manager.evaluate_bridge = AsyncMock(side_effect=evaluate)
        resolved: list[BaseException | None] = []

        def resolve(error: BaseException | None) -> None:
            resolved.append(error)
            order.append("resolve")

        bridge._resolve_cast_app_ready = MagicMock(side_effect=resolve)

        await bridge_module.SendspinChromecastBridge._handle_fatal_audio_error(bridge)

        # recorded on the Cast player: the bridge config goes away with the bridge
        assert raw_values[("cc_player", CONF_SENDSPIN_UNSUPPORTED)] is True
        assert isinstance(resolved[0], PlayerCommandFailed)
        assert order == ["resolve", "evaluate"]
