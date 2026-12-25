"""Sync Group Player implementation."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING, Any, cast

from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption
from music_assistant_models.constants import PLAYER_CONTROL_FAKE
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    PlaybackState,
    PlayerFeature,
    PlayerType,
    ProtocolRole,
)
from music_assistant_models.errors import (
    PlayerCommandFailed,
    ResourceBusyError,
    UnsupportedFeaturedException,
)
from propcache import under_cached_property as cached_property

from music_assistant.constants import (
    APPLICATION_NAME,
    ATTR_GROUP_MEMBERS,
    CONF_DYNAMIC_GROUP_MEMBERS,
    CONF_GROUP_MEMBERS,
    CONF_POWER_CONTROL,
    PlaybackMethod,
)
from music_assistant.controllers.players.constants import PlayerLockPurpose
from music_assistant.helpers.config_entries import PLAYBACK_TARGET_TYPES
from music_assistant.models.player import DeviceInfo, Player, PlayerMedia

from .constants import (
    CONF_ENTRY_SGP_NOTE,
    CONF_MEMBERS_FILTER,
    EXTRA_FEATURES_FROM_MEMBERS,
    PROVIDERS_WITH_DYNAMIC_LEADER_SWITCH,
    REFORM_DEBOUNCE_SECONDS,
    RELEASED_MEMBER_RETURN_TIMEOUT,
    STUCK_MEMBER_TIMEOUT,
    VOLUME_FEATURES_FROM_MEMBERS,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from music_assistant_models.enums import RepeatMode
    from music_assistant_models.player import PlayerSource

    from music_assistant.models.player import Player

    from .provider import SyncGroupProvider


def _is_online(player: Player) -> bool:
    """Return whether a player takes part and its device is on the network."""
    return player.available and not player.offline_by_power_control


def _plays_own_input(player: Player) -> bool:
    """Return whether a player plays an input of its own, such as a soundbar its TV."""
    return player.playback_state == PlaybackState.PLAYING and any(
        source.is_input and source.id == player.active_source for source in player.source_list
    )


class SyncGroupPlayer(PlayerProtocol):
    """Sync Group Player implementation."""

    _attr_type: PlayerType = PlayerType.GROUP
    _attr_role = ProtocolRole.VIRTUAL
    sync_leader: Player | None = None
    """The player of the member that leads this syncgroup while it is formed."""

    def __init__(self, provider: SyncGroupProvider, protocol_id: str) -> None:
        """
        Initialize SyncGroupPlayer instance.

        :param provider: The sync group provider.
        :param protocol_id: Id of the protocol of the group, whose config is stored.
        """
        super().__init__(provider, protocol_id)
        # the default name, not the custom one: the player's name already prefers the
        # custom name, while update_state persists this one as the default name
        self._attr_name = self.config.default_name or f"SyncGroup {protocol_id}"
        self._attr_available = True
        self._attr_device_info = DeviceInfo(model=provider.name, manufacturer=APPLICATION_NAME)
        self._attr_powered = False  # group players are always powered off by default
        self._attr_needs_poll = True
        self._update_attributes()

    @cached_property
    def is_dynamic(self) -> bool:
        """Return if the player is a dynamic group player."""
        return bool(self.config.get_value(CONF_DYNAMIC_GROUP_MEMBERS, False))

    @property
    def synced_to(self) -> str | None:
        """Return the id of the player this player is synced to (sync leader)."""
        # groups can't be synced
        return None

    @property
    def is_active_session(self) -> bool:
        """
        Return whether this sync group is currently holding its members.

        The session is considered active while a sync leader is set (formed and
        potentially playing/paused), while the idle grace timer is still
        pending, or while a debounced re-form is pending. The state derivation
        reads this to decide whether the configured members should be marked as
        ``active_group`` for this group.
        """
        return (
            self.sync_leader is not None
            or self._idle_grace_task is not None
            or self._reform_task is not None
        )

    async def on_config_updated(self) -> None:
        """Handle logic when the PlayerConfig is first loaded or updated."""
        # Config is only available after the player was registered
        self._cache.clear()  # clear to prevent loading old is_dynamic
        preset_members = cast("list[str]", self.config.get_value(CONF_GROUP_MEMBERS, []))
        if self.is_dynamic:
            # In dynamic mode the configured members act as a preset: they are
            # pulled in when the group is powered on
            self._attr_static_group_members = []
            self._attr_supported_features.add(PlayerFeature.SET_MEMBERS)
        else:
            self._attr_static_group_members = list(preset_members)
            self._attr_supported_features.discard(PlayerFeature.SET_MEMBERS)
        # Only realign the effective member list to the preset when we are
        # dormant. Otherwise a config save (e.g. user toggling an unrelated
        # field) would wipe any dynamic joins that happened during this session.
        if not self.is_active_session:
            self._attr_group_members = list(preset_members)

    @property
    def supported_features(self) -> set[PlayerFeature]:
        """Return the supported features of the player."""
        # by default we don't have any features, except play_media and power
        # but we can gain some features based on the capabilities of the members
        # NOTE: set_members is only supported if it's a dynamic group
        # we use the power feature as a proxy for "is group active/formed"
        base_features: set[PlayerFeature] = {PlayerFeature.PLAY_MEDIA, PlayerFeature.POWER}
        if self.is_dynamic:
            base_features.add(PlayerFeature.SET_MEMBERS)
        if self.sync_leader:
            # playback capabilities (enqueue, gapless, DSP) and the transport of a source
            # the leader plays itself stay bound to the sync leader: those commands are
            # only ever forwarded there
            base_features.update(
                (EXTRA_FEATURES_FROM_MEMBERS | FEATURES_FROM_LEADER)
                & self.sync_leader.supported_features
            )
            member_features = VOLUME_FEATURES_FROM_MEMBERS
        else:
            member_features = EXTRA_FEATURES_FROM_MEMBERS
        # Volume and mute are fanned out to every capable member of the live session,
        # so an active sync leader that lacks a control must not hide it from the
        # group. A dormant group derives all of its features from the configured members.
        for member_id in self.group_members:
            member_player = self.mass.players.get_player(member_id)
            if member_player and _is_online(member_player):
                for feature in member_features:
                    if feature in member_player.supported_features:
                        base_features.add(feature)
        return base_features

    @property
    def playback_methods(self) -> set[PlaybackMethod]:
        """Return the continuous stream only while the sync leader plays its queue as one."""
        # the group plays with the playback method of its leader, it has no setting of its own
        if (leader := self.sync_leader) and leader.flow_mode:
            return {PlaybackMethod.CONTINUOUS}
        return {PlaybackMethod.PLAYER_QUEUE, PlaybackMethod.CONTINUOUS}

    @property
    def active_source(self) -> str | None:
        """Return the active source id of the current media (if any)."""
        # NOTE: Not using 'state' here as we need the 'raw' value provided by the sync leader player
        if not self.sync_leader or not (device := self.sync_leader.device_protocol):
            return None
        # deal with output protocols on the sync leader
        output_protocol_domain: str | None = None
        if (session := self._active_session_protocol()) is not device and session:
            output_protocol_domain = session.provider.domain
        # active source as reported by the player itself
        if (
            (active_source := device.active_source)
            # try to catch cases where player reports an active source
            # that is actually from an active output protocol (e.g. AirPlay)
            and active_source.lower() != output_protocol_domain
            and not (
                # try to handle sendspin bridge where the player itself
                # is reporting the bridged protocol as active source
                # we need to ignore that
                output_protocol_domain == "sendspin"
                and (active_source.lower() in ("airplay", "cast", "chromecast", "network"))
            )
        ):
            return active_source
        return None

    @property
    def trusts_reported_source(self) -> bool:
        """Return whether an input the sync leader plays counts as a takeover of the group."""
        if not (leader := self.sync_leader) or not (device := leader.device_protocol):
            return False
        # next to another output the report of the device can be stale, and an input that is
        # passive or can play is not selected again by a resume, such as after an announcement
        return (
            device.trusts_reported_source
            and self._active_session_protocol() is device
            and any(
                x.is_input and not x.passive and not x.can_play_pause
                for x in device.source_list
                if x.id == device.active_source
            )
        )

    @property
    def source_list(self) -> list[PlayerSource]:
        """
        Return list of available (native) sources for this player.

        These are the sources of the sync leader's device, whose inputs belong to the leader.
        While the group is not formed, that is the member that would lead it.
        """
        # NOTE: Not using 'state' here as we need the 'raw' value provided by the sync leader player
        if (leader := self._input_leader()) and (device := leader.device_protocol):
            return [
                replace(source, owner_player_id=leader.player_id)
                if source.is_input and source.owner_player_id is None
                else source
                for source in device.source_list
            ]
        return []

    @property
    def can_group_with(self) -> set[str]:
        """Return the id's of players this player can group with."""
        if not self.is_dynamic:
            # in case of static members,
            # we can only group with the players defined in the config, so we return those directly
            return set(self._attr_static_group_members)
        members_filter = (
            cast("list[str]", self.config.get_value(CONF_MEMBERS_FILTER, []))
            if self.is_dynamic
            else []
        )
        # Aggregate can_group_with from ALL current group members (not just the leader).
        # A sync group can accommodate protocol switches, so a player compatible with
        # ANY current member is a valid candidate to join.
        member_ids = self._attr_group_members if self._attr_group_members else []
        if member_ids:
            can_group_with: set[str] = set()
            for member_id in member_ids:
                if member_id in members_filter:
                    continue
                member_player = self.mass.players.get_player(member_id)
                if member_player and member_player.state.available:
                    can_group_with.add(member_player.player_id)
                    can_group_with.update(member_player.state.can_group_with)
            return can_group_with.difference(members_filter)
        # Empty dynamic groups can potentially group with any compatible players
        # Actual compatibility is validated when adding members
        group_player_id = self.player.player_id if self.player else None
        can_group_with = set()
        for player in self.mass.players.iter_players(return_unavailable=False):
            if not _is_online(player) or player.type == PlayerType.GROUP:
                # let's avoid showing group players as options to group with
                continue
            if PlayerFeature.SET_MEMBERS not in player.state.supported_features:
                continue
            if (active_group := player.state.active_group) and active_group != self.player_id:
                # captured by another group player. A (possibly stale) claim by this group
                # itself is fine: a former member keeps reporting it for a few seconds
                # after the group dissolved.
                continue
            # A slaved player reports an empty can_group_with while it is synced, but it is
            # group-capable all the same and joining it takes it over from its current
            # leader (see the same exemption in get_config_entries).
            if not (player.state.can_group_with or player.state.synced_to):
                continue
            can_group_with.add(player.player_id)
        return {pid for pid in can_group_with if self._is_member_allowed(pid)}

    @property
    def group_members(self) -> list[str]:
        """Return the live or configured members of this sync group."""
        if sync_leader := self.sync_leader:
            # Use state.group_members here so protocol-specific ids get correctly
            # translated. An active leader with no live children is still the sole
            # member; configured members must not be presented as live in that state.
            return sync_leader.state.group_members or [sync_leader.player_id]
        # While dormant, retain the configured list so saved groups remain visible
        # and can be formed again on the next playback start.
        return self._attr_group_members

    async def get_config_entries(self) -> list[ConfigEntry]:
        """Return all (provider/player specific) Config Entries for the given player (if any)."""
        # keep saved player ids so the UI can render a user friendly name
        # prevents the bug where only the player ids show up during playback
        saved_ids = {
            *cast("list[str]", self.config.get_value(CONF_GROUP_MEMBERS, []) or []),
            *cast("list[str]", self.config.get_value(CONF_ALLOWED_MEMBERS, []) or []),
        }
        possible_players = sorted(
            [
                ConfigValueOption(x.player_id, title=x.name)
                for x in self.mass.players.all_players(True, False)
                if x.type != PlayerType.GROUP
                and (
                    x.player_id in saved_ids
                    or (
                        PlayerFeature.SET_MEMBERS in x.supported_features
                        # also include synced followers: can_group_with returns empty
                        # while slaved, but the player is still group-capable
                        and (x.can_group_with or x.synced_to)
                    )
                )
            ],
            key=lambda x: x.title or "",
        )
        entries: list[ConfigEntry] = [
            # syncgroup specific entries
            CONF_ENTRY_SGP_NOTE,
            ConfigEntry(
                key=CONF_GROUP_MEMBERS,
                type=ConfigEntryType.STRING,
                multi_value=True,
                default_value=[],
                required=False,  # needed for dynamic members (which allows empty members list)
                options=possible_players,
            ),
            ConfigEntry(
                key=CONF_DYNAMIC_GROUP_MEMBERS,
                type=ConfigEntryType.BOOLEAN,
                default_value=False,
                required=False,
            ),
            ConfigEntry(
                key=CONF_ALLOWED_MEMBERS,
                type=ConfigEntryType.STRING,
                multi_value=True,
                default_value=[],
                required=False,
                options=possible_players,
                depends_on=CONF_DYNAMIC_GROUP_MEMBERS,
                advanced=True,
            ),
        ]
        return entries

    @asynccontextmanager
    async def prepare_play_media(self) -> AsyncIterator[None]:
        """Keep fake-power formation's takeover transaction scoped to playback."""
        self._preparing_play_media = True
        try:
            yield
        finally:
            self._preparing_play_media = False
            if self._pending_content_takeover is not None:
                owner, token = self._pending_content_takeover
                self._pending_content_takeover = None
                await owner.on_group_content_takeover_aborted(token)

    async def power(self, powered: bool) -> None:
        """Handle POWER command to group player."""
        # always stop at power off
        if not powered and self.playback_state in (
            PlaybackState.PLAYING,
            PlaybackState.PAUSED,
        ):
            await self.stop()

        if powered:
            # form syncgroup when powering on
            await self._form_syncgroup()
        else:
            # dissolve syncgroup when powering off
            await self._dissolve_syncgroup()

        if self._attr_powered != powered:
            self._attr_powered = powered
            self._update_attributes()
            self.update_state()

    async def stop(self) -> None:
        """
        Send STOP command to given player.

        An explicit stop on the group dissolves the syncgroup immediately so the
        members are released back to individual control. The idle grace timer is
        intentionally only used when the queue ends naturally (playback_state
        transitions to IDLE without a stop command). Users who want the group
        to stay formed across stops can assign Fake power control and use that
        to pin the group as 'active'.
        """
        self._cancel_idle_grace_timer()
        # an explicit stop also voids any pending debounced re-form and the
        # startup marker — the user asked for silence
        self._cancel_reform_timer()
        self._playback_start_at = float("-inf")
        self._attr_current_media = None
        if sync_leader := self.sync_leader:
            # Use internal handler to target the sync leader directly,
            # bypassing group/sync redirect that would loop back to this player.
            await self.mass.players._handle_cmd_stop(sync_leader.player_id)

    async def hold(self) -> None:
        """
        Silence the group while what it plays is paused, keeping its members together.

        A play_media plays on with the same members.
        """
        if session := self._active_session_protocol():
            await session.hold()

    async def play(self) -> None:
        """Send PLAY (unpause) command to given player."""
        # a source the leader plays itself is resumed on the leader, not streamed by us
        if (leader := self.sync_leader) and any(
            source.id == self.active_source for source in self.source_list
        ):
            await self.mass.players._handle_cmd_play(leader.player_id)
            return
        # The controller has already powered us on, but the group may not be
        # formed (e.g. after _dissolve_and_reform left us powered with no leader).
        # _form_syncgroup is idempotent so calling it here is cheap when already formed.
        await self._form_syncgroup()
        # Hold the group's playback lock until the leader actually reports playing
        # so a concurrent (un)group command can't race the in-flight start — which
        # would otherwise leave a player streaming outside the group.
        async with self._await_leader_playback():
            await self.mass.players.cmd_resume(
                self._group_player.player_id, self._attr_active_source, self._attr_current_media
            )

    async def poll(self) -> None:
        """Poll player for state updates."""
        self._update_attributes()
        self.update_state()

    async def play_media(self, media: PlayerMedia) -> None:
        """Handle PLAY MEDIA on given player."""
        previous_media = self._attr_current_media
        new_content = previous_media is None or (
            previous_media.uri,
            previous_media.source_id,
            previous_media.queue_item_id,
        ) != (media.uri, media.source_id, media.queue_item_id)
        self._attr_current_media = media
        self._attr_active_source = media.source_id or None
        # The controller has already powered us on, but the group may not be
        # formed (e.g. after _dissolve_and_reform left us powered with no leader).
        # _form_syncgroup is idempotent so calling it here is cheap when already formed.
        takeover = self._pending_content_takeover
        self._pending_content_takeover = None
        playback_started = False
        try:
            if takeover is None:
                takeover = await self._form_syncgroup(new_content=new_content)
            if sync_leader := self.sync_leader:
                # Use internal handler to target the sync leader directly,
                # bypassing group/sync redirect that would loop back to this player.
                # Hold the group's playback lock until the leader confirms playback
                # (see play()) so a concurrent (un)group command can't race the start.
                async with (
                    self.mass.players.get_player_lock(
                        sync_leader.player_id, PlayerLockPurpose.PLAYBACK
                    ),
                    self._await_leader_playback(),
                ):
                    await self.mass.players._handle_play_media(sync_leader.player_id, media)
                playback_started = True
            else:
                raise RuntimeError(
                    "An empty group cannot play media, consider adding members first"
                )
        finally:
            if takeover is not None:
                takeover_owner, takeover_token = takeover
                if playback_started:
                    await takeover_owner.on_group_content_takeover_finished(takeover_token)
                else:
                    await takeover_owner.on_group_content_takeover_aborted(takeover_token)

    async def enqueue_next_media(self, media: PlayerMedia) -> None:
        """Handle enqueuing of a next media item on the player."""
        if sync_leader := self.sync_leader:
            if PlayerFeature.ENQUEUE not in sync_leader.supported_features:
                # this may happen in race conditions where we just switched sync leaders
                # and the new leader doesn't support enqueueing next media.
                return
            # the leader is commanded from under the group's lock, like play_media does,
            # so leader-scoped work such as a member re-join cannot interleave with it.
            # A busy leader drops the handover, like the handover's own lock does
            async with self.mass.players.get_player_lock(
                sync_leader.player_id, PlayerLockPurpose.PLAYBACK
            ):
                if self.sync_leader is not sync_leader:
                    # the group was re-led while we waited: the new leader gets its own
                    # handover from the queue, this one is for a leader that is gone
                    return
                # Use internal handler to bypass group redirect logic and avoid infinite loop
                await self.mass.players._handle_enqueue_next_media(sync_leader.player_id, media)

    async def pause(self) -> None:
        """Send PAUSE command to given player."""
        await self.mass.players._handle_cmd_pause(self._require_sync_leader().player_id)

    async def seek(self, position: int) -> None:
        """
        Send SEEK command to given player.

        :param position: The position to seek to, in seconds.
        """
        await self._require_leader_protocol().seek(position)

    async def next_track(self) -> None:
        """Send NEXT_TRACK command to given player."""
        await self._require_leader_protocol().next_track()

    async def previous_track(self) -> None:
        """Send PREVIOUS_TRACK command to given player."""
        await self._require_leader_protocol().previous_track()

    async def set_shuffle(self, shuffle_enabled: bool) -> None:
        """
        Send SET SHUFFLE command to given player.

        :param shuffle_enabled: Whether the source should play its content shuffled.
        """
        await self._require_leader_protocol().set_shuffle(shuffle_enabled)

    async def set_repeat(self, repeat_mode: RepeatMode) -> None:
        """
        Send SET REPEAT command to given player.

        :param repeat_mode: The repeat mode the source should apply.
        """
        await self._require_leader_protocol().set_repeat(repeat_mode)

    @asynccontextmanager
    async def prepare_select_source(self, source: str) -> AsyncIterator[None]:
        """
        Keep offering the inputs of the same member while other members power on.

        :param source: The source(id) that is about to be selected.
        """
        if not any(x.id == source for x in self.source_list):
            yield
            return
        self._selected_input_leader = self._input_leader()
        try:
            yield
        finally:
            self._selected_input_leader = None

    async def select_source(self, source: str) -> None:
        """
        Handle SELECT SOURCE command on the group.

        The sources of the group are those of its sync leader, which switches to the source.
        A group that is not formed yet is formed first.

        :param source: The source(id) to select, as defined in the source_list.
        """
        if self.sync_leader is None:
            await self._form_syncgroup()
        sync_leader = self._require_sync_leader()
        try:
            # Use internal handler to target the sync leader directly,
            # bypassing group/sync redirect that would loop back to this player.
            async with self.mass.players.get_player_lock(
                sync_leader.player_id, PlayerLockPurpose.PLAYBACK
            ):
                await self.mass.players._handle_select_source(sync_leader.player_id, source)
        finally:
            self._schedule_idle_grace_unless_playing()

    async def set_members(  # noqa: C901, PLR0912, PLR0915
        self,
        player_ids_to_add: list[str] | None = None,
        player_ids_to_remove: list[str] | None = None,
    ) -> None:
        """
        Handle SET_MEMBERS command on the player.

        :param player_ids_to_add: Ids of the players to add to the group.
        :param player_ids_to_remove: Ids of the players to remove from the group.
        """
        if not self.is_dynamic:
            raise UnsupportedFeaturedException(
                f"Group {self.display_name} does not allow dynamically adding/removing members!",
                translation_key="not_dynamic",
                translation_owner=self.translation_owner,
                translation_args=[self.display_name],
            )
        sync_leader = self.sync_leader or self._select_sync_leader(new_members=player_ids_to_add)
        # A start that was just issued to the leader may not be reflected in the
        # (transient) device state yet, so treat the startup window as playing —
        # otherwise a (un)group command racing an in-flight start misreads the
        # group as idle and skips the resume. An explicit pause always wins:
        # PAUSED is deliberate user intent, never startup noise.
        was_playing = self.playback_state == PlaybackState.PLAYING or (
            self.playback_state != PlaybackState.PAUSED and self._playback_recently_started
        )

        # the requested members are staged, and recorded only once the leader's lock is
        # held: a change that cannot get it leaves the group as it was
        members = self._attr_group_members.copy()
        # handle additions
        final_players_to_add: list[str] = []
        can_group_with = sync_leader.state.can_group_with.copy() if sync_leader else set()
        # A leader that still reports being slaved has no compatibility list yet (it is
        # empty while synced), so it can't tell us anything about the other joiners.
        # Accept them here and let the form drop the incompatible ones again once the
        # leader has settled and can be asked.
        leader_settling = bool(
            sync_leader and not sync_leader.state.can_group_with and sync_leader.state.synced_to
        )
        for member_id in player_ids_to_add or []:
            if member_id == group_player_id:
                continue  # can not add self as member
            if not self._is_member_allowed(member_id):
                self.logger.warning(
                    "Player %s is not allowed to join group %s by the configured player filters, "
                    "skipping adding it as a member to the group",
                    member_id,
                    self.display_name,
                )
                continue
            member = self.mass.players.get_player(member_id)
            if member is None or not _is_online(member):
                continue
            if not sync_leader:
                # no leader yet (e.g. empty group) - just register the member
                # the leader and protocol selection happen on the next form/play
                if member_id not in members:
                    members.append(member_id)
                continue
            if (
                member_id != sync_leader.player_id
                and not leader_settling
                and member_id not in can_group_with
            ):
                # incompatible with the current leader's protocols - do NOT register
                # the member or it would sit in _attr_group_members, reported as part
                # of the group, without ever actually being synced.
                self.logger.debug(
                    "Cannot add %s to group %s since it's "
                    "not compatible with the (current) sync leader",
                    member.name,
                    self.display_name,
                )
                continue
            if member_id not in members:
                members.append(member_id)
            if member_id != sync_leader.player_id:
                final_players_to_add.append(member_id)

        # handle removals
        final_players_to_remove: list[str] = []
        leader_removed = False
        for member_id in player_ids_to_remove or []:
            if member_id not in members:
                # Fallback for a member that was grouped to the sync leader
                # outside of MA (e.g. via the Sonos app): it isn't part of our
                # tracked member list but does show up in group_members via the
                # leader's live state. Forward its removal to the sync leader
                # instead of silently skipping it.
                if (
                    self.sync_leader
                    and member_id != self.sync_leader.player_id
                    and member_id in self.sync_leader.group_members
                ):
                    final_players_to_remove.append(member_id)
                continue
            if member_id in self._attr_static_group_members:
                # static members can not be removed from the group
                raise PlayerCommandFailed(
                    f"Cannot remove {member_id} from group {self.display_name} "
                    "since it's a static member!"
                )
            if self.sync_leader and member_id == self.sync_leader.player_id:
                leader_removed = True
                continue
            if member_id == group_player_id:
                raise PlayerCommandFailed(
                    f"Cannot remove {self.display_name} from itself as a member!",
                    translation_key="remove_self",
                    translation_owner=self.translation_owner,
                    translation_args=[self.display_name],
                )
            members.remove(member_id)
            final_players_to_remove.append(member_id)

        if self.sync_leader and leader_removed and self._attr_group_members:
            # we removed the current sync leader, but we still have members in the group
            old_leader_id = self.sync_leader.player_id
            session_player = self._active_session_player()
            supports_handoff = (
                session_player is not None
                and session_player.provider.domain in PROVIDERS_WITH_DYNAMIC_LEADER_SWITCH
            )

            if was_playing and supports_handoff:
                # protocol supports dynamic leader switching: try to remove
                # only the departing leader and keep remaining members playing.
                # _dynamic_leader_switch will fall back to dissolve+reform
                # automatically if no remaining member is part of the live
                # session (e.g. only freshly-added players are left).
                await self._dynamic_leader_switch(old_leader_id)
            else:
                # protocol doesn't support dynamic leader switching or not playing
                await self._dissolve_and_reform(old_leader_id, resume_playback=was_playing)
        elif (leader := self.sync_leader) and (leader_removed or not self._attr_group_members):
            # we removed the current sync leader, and we have no members left in the group
            # or we just removed the last member from the group, so we dissolve the syncgroup
            # Use internal handler to stop the sync leader directly,
            # bypassing group redirect that would loop back to this player.
            await self._stop_departing_leader(leader)
            await self._dissolve_syncgroup()

        elif leader := self.sync_leader:
            # just a regular member(s) added/removed action,
            # we can simply update the syncgroup members on the sync leader.
            # `active_protocol_domain` is derived from live state, so the
            # group will naturally downshift once it re-forms if every
            # remaining member can play on the leader's native protocol.
            # use _handle_set_members directly to avoid the redirect loop
            # (cmd_set_members redirects sync-leader targets back to this syncgroup)
            async with self.mass.players.get_player_lock(
                leader.player_id, PlayerLockPurpose.PLAYBACK
            ):
                current_leader: Player | None = self.sync_leader
                if current_leader is not leader:
                    # the group dissolved or picked another leader while we waited for
                    # this one's lock, so the member change no longer applies to it.
                    # A (re-)form syncs the recorded member list, which covers the
                    # additions but not the removal of a member that was grouped to
                    # the leader outside of MA.
                    self.logger.debug(
                        "Sync leader of group %s changed from %s to %s while waiting for its "
                        "lock; leaving the member change to the (re-)form",
                        self.display_name,
                        leader.display_name,
                        current_leader.display_name if current_leader else None,
                    )
                    if (
                        current_leader is None
                        and self._reform_task is not None
                        and self._attr_group_members
                    ):
                        # a re-form only runs while the group is leaderless
                        self._schedule_reform_timer()
                else:
                    await self.mass.players._handle_set_members(
                        leader,
                        player_ids_to_add=final_players_to_add,
                        player_ids_to_remove=final_players_to_remove,
                    )
        elif self._reform_task is not None:
            if self._attr_group_members:
                # leaderless with a debounced re-form pending: membership just changed,
                # so re-arm the window — the re-form picks up the final member list.
                self._schedule_reform_timer()
            else:
                # nothing left to re-form for: dropping the pending re-form also
                # ends the group's claim on the session
                self._cancel_reform_timer()
        # NOTE: If we weren't playing before, we don't need to do anything else,
        # since the syncing will be done once playback starts
        self.mass.players.trigger_player_update(group_player_id)

    def counts_in(self, player_id: str) -> bool:
        """
        Return whether a player belongs to the session of this group player.

        :param player_id: Id of the player.
        """
        return self.is_active_session and player_id in self._attr_group_members

    def lets_out_for_announcement(self, player_id: str) -> bool:
        """
        Return whether this group plays on without a member while that plays an announcement.

        It does for a member that follows its leader: the group keeps it, as a member that
        dropped off, and takes it back afterwards.

        :param player_id: Id of the member.
        """
        return (
            (leader := self.sync_leader) is not None
            and player_id != leader.player_id
            and player_id in leader.group_members
        )

    async def take_out_for_announcement(self, player_id: str) -> None:
        """
        Take a member off the sync leader, while the group plays on without it.

        :param player_id: Id of the member.
        """
        leader = self._require_sync_leader()
        async with self.mass.players.get_player_lock(leader.player_id, PlayerLockPurpose.PLAYBACK):
            await self.mass.players._handle_set_members(leader, player_ids_to_remove=[player_id])

    async def take_back_after_announcement(self, player_id: str) -> None:
        """
        Add a member that was taken out for an announcement back to the sync leader.

        When this fails, the group takes the member back as any member that dropped off.

        :param player_id: Id of the member.
        """
        if (leader := self.sync_leader) is None or player_id in leader.group_members:
            return
        async with self.mass.players.get_player_lock(leader.player_id, PlayerLockPurpose.PLAYBACK):
            await self.mass.players._handle_set_members(leader, player_ids_to_add=[player_id])

    def on_group_member_updated(
        self, member_player: Player, changed_values: dict[str, tuple[Any, Any]]
    ) -> None:
        """Handle callback when a group member of the group player is updated."""
        if member_player is self.sync_leader and ATTR_GROUP_MEMBERS in changed_values:
            self._take_joined_members(*changed_values[ATTR_GROUP_MEMBERS])
            self._note_left_members(*changed_values[ATTR_GROUP_MEMBERS])
        # A member can reconnect before we judge why it left the leader.
        if not _is_online(member_player):
            self._left_member_ids.discard(member_player.player_id)
        self._update_attributes()
        super().on_group_member_updated(member_player, changed_values)
        if not self.is_dynamic and self.sync_leader is not None:
            self._schedule_rejoin_missing_members()

    async def _form_syncgroup(self) -> None:
        """Form syncgroup by syncing all (possible) members."""
        self.logger.debug(
            "Forming syncgroup %s, _attr_group_members=%s, sync_leader=%s",
            self.display_name,
            self._attr_group_members,
            self.sync_leader.display_name if self.sync_leader else None,
        )
        # always ensure static members are part of the group members,
        # even if they were (temporarily) removed by un unjoin
        self._attr_group_members = [
            *self._attr_static_group_members,
            *[x for x in self._attr_group_members if x not in self._attr_static_group_members],
        ]

        # select new sync leader if needed
        if not self.sync_leader:
            self.sync_leader = self._select_sync_leader()

        :raises ResourceBusyError: When the leader stays busy; the group is then left as it was.
        :raises PlayerCommandFailed: When the leader refuses members; a group that was not
            formed yet is then dissolved again.
        """
        # select new sync leader if needed; pin the leader ref: a concurrent command (e.g. a
        # dissolve) may clear or replace self.sync_leader while we await below
        leader = self.sync_leader or self._selected_input_leader or self._select_sync_leader()
        if not leader:
            # we have no members in the group, so we can't form a syncgroup
            return None

        # ensure the sync leader is first in the list
        self._attr_group_members = [
            leader.player_id,
            *[x for x in self._attr_group_members if x != leader.player_id],
        ]
        # Translate the leader's group_members (may be protocol IDs) to parent IDs
        # so we can compare against our _attr_group_members (always parent IDs)
        already_synced = set(self._translate_to_parent_ids(leader.state.group_members))
        members_to_sync = [
            x for x in self._attr_group_members if x != leader.player_id and x not in already_synced
        ]
        if members_to_sync:
            # If the sync leader is playing something independently, stop it first
            # to prevent protocol switching from trying to resume the previous playback
            # (we're about to start new playback on the syncgroup).
            # Wait for the leader to actually reach IDLE before adding members,
            # since some providers reject set_members while still playing.
            if leader.state.playback_state == PlaybackState.PLAYING:
                async with self.mass.players.wait_for_player_update(
                    leader.player_id,
                    attribute_name="playback_state",
                    attribute_value=PlaybackState.IDLE,
                    timeout=5,
                ):
                    await self.mass.players._handle_cmd_stop(leader.player_id)
                if self.sync_leader is not leader:
                    # the group was dissolved or re-led while we waited —
                    # this form attempt is stale, abort
                    return None
            # use _handle_set_members directly to avoid the redirect loop
            # (cmd_set_members redirects sync-leader targets back to this syncgroup)
            async with self.mass.players.get_player_lock(
                leader.player_id, PlayerLockPurpose.PLAYBACK
            ):
                return await self.mass.players._handle_set_members(
                    leader, player_ids_to_add=members_to_sync, new_content=new_content
                )
        return None

    @asynccontextmanager
    async def _await_leader_playback(self) -> AsyncIterator[None]:
        """
        Wait for the sync leader to confirm playback for the command run in the body.

        Wrap the play/resume call that targets the leader in this context manager.
        The group's playback lock (held by the caller) then stays acquired until the
        leader actually reports playing, so a concurrent (un)group command cannot
        race a start that has not yet taken effect at the device. A no-op when there
        is no leader to wait on.
        """
        if (leader := self.sync_leader) is None:
            yield
            return
        # stamp the start: device state is unreliable while a start settles, so
        # group-command decisions treat this window as playing (see set_members)
        self._playback_start_at = time.monotonic()
        try:
            async with self.mass.players.wait_for_player_update(
                leader.player_id,
                attribute_name="playback_state",
                attribute_value=PlaybackState.PLAYING,
                timeout=PLAYBACK_START_TIMEOUT,
            ):
                yield
        finally:
            self._schedule_idle_grace_unless_playing()

    async def _dissolve_syncgroup(self, leader_to_stop: Player | None = None) -> None:
        """
        Dissolve the current syncgroup by ungrouping all members.

        :param leader_to_stop: The leader to stop once the members are ungrouped, if any.
        :raises ResourceBusyError: When the leader stays busy; the group then keeps its
            session as it was.
        """
        sync_leader = self.sync_leader
        # dissolve the temporary syncgroup from the player that holds the members:
        # ungrouping from a leader that no longer holds them is a no-op and would
        # leave the members grouped and streaming with no way back
        group_leader = self._protocol_group_leader(sync_leader) if sync_leader else None
        # the leader's lock comes before anything of the dissolve, so one that cannot get
        # it leaves the group with the session it can still dissolve later; a provider that
        # handed the members to another player has that one's lock taken as well
        async with (
            self.mass.players.get_player_lock(sync_leader.player_id, PlayerLockPurpose.PLAYBACK)
            if sync_leader
            else nullcontext(),
            self.mass.players.get_player_lock(group_leader.player_id, PlayerLockPurpose.PLAYBACK)
            if group_leader and group_leader is not sync_leader
            else nullcontext(),
        ):
            # a dissolve is happening now — any pending grace or re-form timer is no
            # longer needed (_dissolve_and_reform re-arms the re-form right after)
            # and the session whose start the marker tracked is gone
            self._cancel_idle_grace_timer()
            self._cancel_reform_timer()
            self._playback_start_at = float("-inf")
            if group_leader:
                sync_children = [
                    x for x in group_leader.group_members if x != group_leader.player_id
                ]
                if sync_children:
                    # a leader that dropped off the network can't ungroup its members; the
                    # provider (or a later form) releases them, so the dissolve carries on
                    try:
                        # wait for the leader's state to reflect the ungroup
                        # use _handle_set_members directly to avoid the redirect loop
                        # (cmd_set_members redirects sync-leader targets back to this syncgroup)
                        async with self.mass.players.wait_for_player_update(
                            group_leader.player_id, timeout=5
                        ):
                            await self.mass.players._handle_set_members(
                                group_leader, player_ids_to_remove=sync_children
                            )
                    except Exception as err:  # noqa: BLE001 - the dissolve carries on either way
                        self.logger.log(
                            logging.WARNING if _is_online(group_leader) else logging.DEBUG,
                            "Could not ungroup the members of %s while dissolving group %s: %s",
                            group_leader.name,
                            self.display_name,
                            err,
                        )
                if group_leader is not sync_leader:
                    # our callers only ever stop the leader we track, so a provider-promoted
                    # one would keep streaming on its own once the members are released
                    await self._stop_departing_leader(group_leader, wait_for_update=False)
                    self.mass.players.schedule_active_output_protocol_clear(group_leader)
            if leader_to_stop:
                await self._stop_departing_leader(leader_to_stop)
                # the group sees its leader go idle, which schedules it again
                self._cancel_idle_grace_timer()
            # Clear the leader's active protocol once it stops playing; the controller's
            # clearing in _handle_cmd_stop is skipped for a still-grouped protocol player.
            if sync_leader:
                self.mass.players.schedule_active_output_protocol_clear(sync_leader)
            self.sync_leader = None
            self._update_attributes()
            self.update_state()
            # members derive active_group from our session; when the dissolve leaves our own
            # state unchanged (idle grace after the queue ended) no event would refresh them
            for member_id in self._attr_group_members:
                self.mass.players.trigger_player_update(member_id)

    def _release_session(self) -> None:
        """Forget the session of this group, leaving its players as they are."""
        self._cancel_idle_grace_timer()
        self._cancel_reform_timer()
        self._playback_start_at = float("-inf")
        if sync_leader := self.sync_leader:
            # dissolve the temporary syncgroup from the player that holds the members:
            # ungrouping from a leader that no longer holds them is a no-op and would
            # leave the members grouped and streaming with no way back
            group_leader = self._protocol_group_leader(sync_leader)
            sync_children = [
                x for x in group_leader.state.group_members if x != group_leader.player_id
            ]
            if sync_children:
                # a leader that dropped off the network can't ungroup its members; the provider
                # (or a later form) releases them, so the dissolve carries on
                try:
                    # wait for the leader's state to reflect the ungroup
                    # use _handle_set_members directly to avoid the redirect loop
                    # (cmd_set_members redirects sync-leader targets back to this syncgroup)
                    async with (
                        self.mass.players.wait_for_player_update(group_leader.player_id, timeout=5),
                        self.mass.players.get_player_lock(
                            group_leader.player_id, PlayerLockPurpose.PLAYBACK
                        ),
                    ):
                        await self.mass.players._handle_set_members(
                            group_leader, player_ids_to_remove=sync_children
                        )
                except Exception as err:
                    self.logger.log(
                        logging.WARNING if group_leader.state.available else logging.DEBUG,
                        "Could not ungroup the members of %s while dissolving group %s: %s",
                        group_leader.display_name,
                        self.display_name,
                        err,
                    )
            if group_leader is not sync_leader:
                # our callers only ever stop the leader we track, so a provider-promoted
                # one would keep streaming on its own once the members are released
                await self._stop_departing_leader(group_leader, wait_for_update=False)
                self.mass.players.schedule_active_output_protocol_clear(group_leader)
        # Clear the leader's active protocol once it stops playing; the controller's
        # clearing in _handle_cmd_stop is skipped for a still-grouped protocol player.
        if sync_leader:
            self.mass.players.schedule_active_output_protocol_clear(sync_leader)
        self.sync_leader = None
        self._update_attributes()
        self.update_state()
        # members derive active_group from our session; when the dissolve leaves our own
        # state unchanged (idle grace after the queue ended) no event would refresh them
        for member_id in self._attr_group_members:
            self.mass.players.trigger_player_update(member_id)

    def _select_sync_leader(
        self,
        new_members: list[str] | None = None,
        preferred_protocol_domain: str | None = None,
        preferred_member_ids: Collection[str] | None = None,
    ) -> Player | None:
        """
        Select a (new) sync leader, preferring session and protocol continuity.

        Among equally preferred members the first one leads, unless it is at rest and
        can group with none of the other members while a later one can.

        :param new_members: Optional list of newly added member ids to consider
            when no current/static members are available. They count as members
            the leader should be able to group with.
        :param preferred_protocol_domain: If provided, prefer members that
            support this protocol domain so playback keeps using the same
            protocol.
        :param preferred_member_ids: If provided, prefer members from this
            collection (e.g. the ones a live session already feeds). Outranks
            ``preferred_protocol_domain``.
        """
        if self.group_members and self.sync_leader and _is_online(self.sync_leader):
            # current leader is still available, no need to select a new one
            return self.sync_leader
        leader, reason = self._find_sync_leader(
            new_members, preferred_protocol_domain, preferred_member_ids
        )
        if leader:
            self.logger.debug(
                "Auto-selected %s as sync leader for group %s (%s)",
                leader.name,
                self.display_name,
                reason,
            )
        return leader

    def _input_leader(self) -> Player | None:
        """Return the member whose inputs the group offers: its leader, or the one to be."""
        if self.sync_leader or (selected := self._selected_input_leader) is None:
            return self.sync_leader or self._find_sync_leader()[0]
        # a member that is taken out of the group meanwhile takes its inputs with it
        return selected if selected.player_id in self._attr_group_members else None

    def _find_sync_leader(
        self,
        new_members: list[str] | None = None,
        preferred_protocol_domain: str | None = None,
        preferred_member_ids: Collection[str] | None = None,
    ) -> tuple[Player | None, str]:
        """Return the member that would lead a new session, and why (see _select_sync_leader)."""
        # with selecting a new leader, we prioritize the static group members
        group_members = self.static_group_members or self.group_members or new_members or []
        # display, visualizer and lighting members can follow the group but never host it
        candidates = [
            member_player
            for member_id in group_members
            if (member_player := self.mass.players.get_player(member_id))
            and member_player.state.available
            and member_player.state.type in PLAYBACK_TARGET_TYPES
        ]
        # a member that plays an input of its own, such as a soundbar its TV, is left to it
        # while another one can lead
        if any(not _plays_own_input(x) for x in candidates):
            candidates = [x for x in candidates if not _plays_own_input(x)]
        preferred_ids = set(preferred_member_ids or ())
        member_ids = {*group_members, *(new_members or ())}

        def _can_lead(candidate: Player) -> bool:
            # the list forming the group goes by; it never holds the candidate itself
            return not member_ids.isdisjoint(candidate.can_group_with)

        # preference tiers, most specific first: a member that is already fed by the
        # live session can take it over without restarting playback, and one that
        # supports the active protocol at least keeps the session on that protocol
        for reason, matches in (
            (
                "takes part in the live session",
                [x for x in candidates if x.player_id in preferred_ids],
            ),
            (
                f"supports active protocol {preferred_protocol_domain}",
                [
                    x
                    for x in candidates
                    if preferred_protocol_domain
                    and self._member_supports_protocol_domain(x, preferred_protocol_domain)
                ],
            ),
            ("first available member", candidates),
        ):
            if not matches:
                continue
            leader = matches[0]
            # what a member can group with only shows in full while it is at rest: the
            # list is empty while it follows another player, and what it plays itself
            # can narrow it
            if (
                not leader.synced_to
                and leader.playback_state not in (PlaybackState.PLAYING, PlaybackState.PAUSED)
                and not _can_lead(leader)
            ):
                # a member that leads players of its own is left to that
                leader = next(
                    (
                        x
                        for x in matches[1:]
                        if _can_lead(x) and not set(x.group_members) - {x.player_id}
                    ),
                    leader,
                )
            return leader, reason
        return None, "no available member"

    def _translate_to_parent_ids(self, player_ids: list[str]) -> list[str]:
        """
        Translate the ids a protocol reports for its group to the ids of their players.

        An id that names no player passes through unchanged.

        :param protocol_ids: Ids of protocols (or players), as a protocol reports them.
        """
        result: list[str] = []
        for protocol_id in protocol_ids:
            player = self.mass.players.get_player_by_protocol(protocol_id)
            player_id = player.player_id if player else protocol_id
            if player_id not in result:
                result.append(player_id)
        return result

    def _member_supports_protocol_domain(self, player: Player, domain: str) -> bool:
        """
        Check if a player can be reached on the given protocol domain right now.

        :param player: The player to check.
        :param domain: The protocol domain string (e.g. "airplay", "sonos").
        """
        return domain in player.playback_domains

    def _all_members_can_play_on_domain(self, domain: str) -> bool:
        """
        Return True if every current member has a playback path on the given domain.

        Members that are unavailable or expose no playback path at all are
        ignored, so they never hold the group on a protocol.

        :param domain: The playback path domain to check (e.g. "airplay", "sonos").
        """
        for member_id in self._attr_group_members:
            member = self.mass.players.get_player(member_id)
            if member is None or not _is_online(member):
                continue
            paths = member.playback_domains
            if paths and domain not in paths:
                return False
        return True

    def _active_session_protocol(self) -> PlayerProtocol | None:
        """
        Return the protocol that owns the live sync session.

        That is the protocol of the sync leader's active output, else the protocol of
        its device. Returns ``None`` if there is no leader.
        """
        if not (leader := self.sync_leader):
            return None
        return leader.resolve_output_protocol() or leader.device_protocol

    def _align_members_with_session(self, session: PlayerProtocol | None) -> None:
        """
        Re-order the tracked members to match the live session's member order.

        Members that are not part of the live session keep their relative order at
        the end of the list.

        :param session: The protocol that owns the live sync session.
        """
        if session is None:
            return
        # the provider's own group_members, not the player's: the latter is
        # set-derived and loses the member order. Not live_session_members either:
        # that answers who is in the session, not in which order, and a provider may
        # derive it without preserving any.
        session_order = [
            x for x in self._to_player_ids(session.group_members) if x in self._attr_group_members
        ]
        if not session_order:
            return
        self._attr_group_members = [
            *session_order,
            *[x for x in self._attr_group_members if x not in session_order],
        ]

    def _protocol_group_leader(self, sync_leader: Player) -> Player:
        """
        Return the member that currently holds the protocol-level group.

        This is normally the sync leader itself, but a provider may have promoted a
        different member at the protocol level. Falls back to the sync leader when no
        member reports holding others.

        :param sync_leader: The sync leader tracked by this group.
        """
        if sync_leader.group_members:
            return sync_leader
        for member_id in self._attr_group_members:
            if member_id == sync_leader.player_id:
                continue
            member = self.mass.players.get_player(member_id)
            if member is None or not _is_online(member):
                continue
            # a leader always lists itself alongside its members; only adopt one that
            # holds members of this group, never a group formed outside of MA
            held = [x for x in member.group_members if x != member_id]
            if held and not set(held).isdisjoint(self._attr_group_members):
                self.logger.warning(
                    "Syncgroup %s tracks %s as leader but %s holds the group members",
                    self.display_name,
                    sync_leader.name,
                    member.name,
                )
                return member
        return sync_leader

    def _update_attributes(self) -> None:
        """Update dynamic attributes."""
        # NOTE: Always read the *raw* attributes (not `.state.*`) from the sync leader.
        # The leader's `state.playback_state` is derived through __final_playback_state which,
        # when this group is powered, treats us as the leader's active_group and routes its
        # state back to ours - creating a circular dependency that strands both at IDLE.
        if (sync_leader := self.sync_leader) is None:
            # no sync leader, reset playback-related attributes to default values
            self._attr_playback_state = PlaybackState.IDLE
            self._attr_elapsed_time = None
            self._attr_elapsed_time_last_updated = None
            self._attr_current_media = None
            self._attr_active_source = None
            self._attr_poll_interval = 30
            return
        self._attr_playback_state = sync_leader.state.playback_state
        self._attr_elapsed_time = sync_leader.state.elapsed_time
        self._attr_elapsed_time_last_updated = sync_leader.state.elapsed_time_last_updated
        # don't use 'state' for current_media here since that points back to this group
        # player when we're active_group, we need the 'raw' value from the sync leader
        # itself to avoid circular dependency and ensure it reflects the actual media
        # on the leader rather than the group.
        self._attr_current_media = sync_leader.current_media
        self._attr_active_source = sync_leader.active_source
        self._attr_poll_interval = 1 if self._attr_playback_state == PlaybackState.PLAYING else 30

    async def _dissolve_and_reform(
        self,
        old_leader_id: str,
        leader_to_stop: Player | None = None,
        resume_playback: bool = True,
    ) -> None:
        """
        Stop the current sync session, dissolve the syncgroup and schedule a re-form.

        Used when a seamless handoff isn't possible (e.g. the new leader is not
        part of the live session). The stop/dissolve happens immediately; the
        re-form (with resume) is debounced so cascaded unjoins coalesce into a
        single restart with the final member list.

        :param old_leader_id: The player_id of the departing leader.
        :param leader_to_stop: The player to stop. Defaults
            to ``self.sync_leader`` but callers should pass the old leader
            explicitly when ``self.sync_leader`` has already been cleared.
        :param resume_playback: If True, schedule the debounced re-form which
            restarts playback on the new leader. Pass False when the group was
            not actively playing (e.g. paused or idle).
        """
        leader_to_stop = leader_to_stop or self.sync_leader
        if leader_to_stop:
            self.logger.info(
                "Dissolving syncgroup %s (leader %s) and re-forming with a new leader",
                self.display_name,
                leader_to_stop.name,
            )
            await self._stop_departing_leader(leader_to_stop)
        await self._dissolve_syncgroup()
        if old_leader_id in self._attr_group_members:
            self._attr_group_members.remove(old_leader_id)
        if resume_playback and self._attr_group_members:
            # Wait for the remaining members to report as unsynced before
            # re-forming. Providers like Sonos propagate group state
            # asynchronously — the children can still report synced_to for
            # a few seconds after the leader's ungroup command returns.
            await asyncio.gather(
                *(self._wait_member_unsynced(m) for m in self._attr_group_members),
                return_exceptions=True,
            )
            await self.play()

    async def _wait_member_unsynced(self, member_id: str, timeout: float = 5.0) -> None:
        """Wait until the given member reports as unsynced (synced_to is None)."""
        async with self.mass.players.wait_for_player_update(
            member_id,
            attribute_name="synced_to",
            attribute_value=None,
            timeout=timeout,
        ):
            pass

    async def _dynamic_leader_switch(
        self, old_leader_id: str, leaving_ids: list[str] | None = None
    ) -> tuple[list[str], Player, PlayerProtocol] | None:
        """
        Switch the sync leader without tearing down the stream session.

        Used when the protocol of the live session can hand it over (see
        `PlayerProtocol.can_hand_over_session`). The old leader is removed from the live
        session and the remaining members keep playing uninterrupted on a newly selected leader.
        Members it holds outside that session are released, for the caller to let them join
        the session (see `_join_released_members`).

        If no remaining member takes part in the live session (e.g. only
        freshly-added players are left), a seamless handoff isn't possible. In
        that case we fall back to dissolve + reform, accepting a brief audio gap.

        :param old_leader_id: The player_id of the leader being removed.
        :param leaving_ids: The player ids of other members that leave the group along with it.
        :return: The ids of the released members, the new leader and its protocol in the
            session; None when no member was released or the session was not handed over.
        """
        old_leader = self.sync_leader
        assert old_leader is not None

        self.logger.info(
            "Dynamic leader switch: removing %s from group %s, remaining members keep playing",
            old_leader.name,
            self.display_name,
        )
        if leaving_ids:
            # the handoff below only takes the old leader itself out of the session
            await self.mass.players._handle_set_members(
                old_leader, player_ids_to_remove=leaving_ids
            )

        # Snapshot the currently active protocol and session before clearing
        # the leader — we need both for new-leader selection and for the
        # handoff-eligibility check.
        preferred_domain = self.active_protocol_domain
        session = self._active_session_protocol()
        # The domain the live session actually runs on. It differs from
        # `preferred_domain` once the group is due to downshift to native, and
        # a seamless handoff must stay on the protocol carrying the stream.
        session_domain = session.provider.domain if session else None
        # The members the session feeds right now: only a member from this set can take
        # it over without a restart. Tracked membership is not enough — a member can be
        # dropped from the session (or never make it in) while still being listed.
        live_member_ids = self._to_player_ids(session.live_session_members) if session else []

        # The members the old leader holds outside the session are released before its stream
        # ends (see _stop_and_dissolve). Without a member to take the session over, the dissolve
        # below does so.
        outside_ids: list[str] = []
        if (
            session is not None
            and _is_online(old_leader)
            and any(x != old_leader_id and x in live_member_ids for x in self._attr_group_members)
            and (outside_ids := self._members_outside_session(old_leader))
        ):
            await self._release_members(old_leader, outside_ids)
            # that can take a while, so the session may have dropped members by now
            live_member_ids = self._to_player_ids(session.live_session_members)

        # Remove the old leader from our group members list
        if old_leader_id in self._attr_group_members:
            self._attr_group_members.remove(old_leader_id)

        # A provider may hand the live session to its own first remaining member, so our
        # member order has to match the session's before we pick from it — otherwise we
        # end up tracking a different leader than the one that inherits the session.
        self._align_members_with_session(session)

        # Pick a new leader, preferring one that is already fed by the live session
        # so the session continuation is seamless.
        self.sync_leader = None
        new_leader = self._select_sync_leader(
            preferred_protocol_domain=session_domain,
            preferred_member_ids=live_member_ids,
        )

        if not new_leader:
            # No remaining members to take over — stop the old leader's
            # session and dissolve the group entirely. Restore sync_leader
            # so _dissolve_syncgroup can properly ungroup protocol members.
            self.sync_leader = old_leader
            self.logger.info(
                "No remaining members for group %s after removing %s, stopping",
                self.display_name,
                old_leader.name,
            )
            await self._stop_departing_leader(old_leader)
            await self._dissolve_syncgroup()
            return

        # A seamless handoff requires the new leader to already be a sync_client of
        # the live session. Selection prefers such a member, so reaching this means
        # no remaining member has a stream to inherit: fall back to dissolve + reform.
        if new_leader.player_id not in live_member_ids:
            self.logger.info(
                "New leader %s is not in the live session; dissolving and re-forming syncgroup %s",
                new_leader.name,
                self.display_name,
            )
            # Restore sync_leader so _dissolve_and_reform -> _dissolve_syncgroup
            # can properly ungroup protocol-level members.
            self.sync_leader = old_leader
            await self._dissolve_and_reform(old_leader_id, leader_to_stop=old_leader)
            return

        self._session_changes_hands = True
        try:
            new_leader, new_target = await self._move_session(
                session, old_leader, new_leader, session_domain, outside_ids
            )
        finally:
            self._session_changes_hands = False

        self._update_attributes()
        self.update_state()

        # 3. The members the old leader released join the session that plays on, by the caller.
        if outside_ids and new_target is not None:
            return outside_ids, new_leader, new_target
        return None

    async def _move_session(
        self,
        session: PlayerProtocol | None,
        old_leader: Player,
        new_leader: Player,
        session_domain: str | None,
        outside_ids: list[str],
    ) -> tuple[Player, PlayerProtocol | None]:
        """
        Let the leader step out of the live session, which a member leads from then on.

        :param session: The protocol that owns the live session.
        :param old_leader: The leader that steps out.
        :param new_leader: The member picked to lead it.
        :param session_domain: The protocol domain of the session.
        :param outside_ids: Player ids of the members that are not in the session.
        :return: The member that leads the session, and its protocol in the session, if any.
        """
        # the output the member has that is picked, which it keeps unless it leads the session
        picked_output = new_leader.active_output_protocol
        new_target = await self._lead_session(new_leader, session_domain)
        self.logger.info(
            "Dynamic leader switch complete: %s is now leader of group %s",
            new_leader.name,
            self.display_name,
        )

        # Hand off at the protocol level. We already know:
        # - the old session protocol (the protocol that owns the live session)
        # - the domain that session runs on
        # - the new leader (a player whose protocol is in the session)
        # So we can talk to the protocols directly and skip the controller's
        # protocol-translation overhead in cmd_set_members.
        remaining_protocol_ids = self._session_member_ids(new_leader, session_domain, outside_ids)

        # 1. Old leader's session protocol steps out of the session.
        # Direct call (the controller's cmd_set_members would interpret this
        # self-removal as "dissolve the entire group"). The provider's set_members
        # keeps the live session running for the members that stay behind and releases
        # them, so they are briefly without a leader until step 2 picks them back up.
        if session is not None:
            await session.set_members(player_ids_to_remove=[session.protocol_id])
            # it plays nothing anymore, so its own protocol is its output again
            self.mass.players.schedule_active_output_protocol_clear(old_leader)
            # a provider may hand its session to a member of its own choice
            holder = self._session_holder(new_leader, session_domain)
            if holder is not new_leader:
                self.logger.info(
                    "%s holds the session of group %s, so it leads the group instead of %s",
                    holder.name,
                    self.display_name,
                    new_leader.name,
                )
                # the member that was picked follows the session as it did before
                new_leader.set_active_output_protocol(picked_output)
                new_leader = holder
                new_target = await self._lead_session(holder, session_domain)
                remaining_protocol_ids = self._session_member_ids(
                    holder, session_domain, outside_ids
                )

        # 2. New leader's protocol takes over ownership tracking of the
        # remaining members. The members are already in the live session at the
        # protocol level (sync_clients), this just transfers the bookkeeping so
        # the new leader's protocol reports them as its group members.
        if remaining_protocol_ids and new_target is not None:
            await new_target.set_members(player_ids_to_add=remaining_protocol_ids)
        return new_leader, new_target

    async def _release_members(self, leader: Player, member_ids: list[str]) -> None:
        """
        Let a leader release members and wait for their report, without raising when it can't.

        :param leader: The leader.
        :param member_ids: The player ids of the members to release.
        """

        async def _wait_released(member_id: str) -> None:
            async with self.mass.players.wait_for_player_update(
                member_id, attribute_name="synced_to", attribute_value=None, timeout=5
            ):
                pass

        try:
            await self.mass.players._handle_set_members(leader, player_ids_to_remove=member_ids)
            await asyncio.gather(*(_wait_released(member_id) for member_id in member_ids))
        except Exception as err:  # noqa: BLE001 - the handover carries on either way
            self.logger.warning(
                "Could not release %s from departing leader %s of group %s: %s",
                member_ids,
                leader.name,
                self.display_name,
                err,
            )

    async def _join_released_members(
        self, member_ids: list[str], leader: Player, target: PlayerProtocol
    ) -> None:
        """
        Let members that the previous leader released join the live session of the new one.

        A member that is not back on the protocol of the session within a few seconds leaves
        the group.

        :param member_ids: The player ids of the members.
        :param leader: The new leader.
        :param target: The protocol of the new leader in the session.
        """
        domain = target.provider.domain
        await asyncio.gather(
            *(self._wait_for_session_protocol(member_id, domain) for member_id in member_ids)
        )
        if self.sync_leader is not leader:
            # the session changed hands meanwhile; the members stay for the next formation
            return
        joining: dict[str, Player] = {}
        for member_id in member_ids:
            member = self.mass.players.get_player(member_id)
            if member is None or member_id not in self._attr_group_members:
                continue
            protocol = self._resolve_session_target(member, domain)
            if protocol is None or not self._member_supports_protocol_domain(member, domain):
                self.logger.warning(
                    "Removing %s from group %s: it can not be grouped with %s",
                    member.name,
                    self.display_name,
                    leader.name,
                )
                self._attr_group_members.remove(member_id)
            elif (
                member.synced_to is not None
                or member.active_group not in (None, self._group_player.player_id)
                or member.powered is False
                or member.playback_state == PlaybackState.PLAYING
            ):
                # not let go of, or the user took it for something else meanwhile
                self.logger.warning(
                    "%s is not free, so it does not play along with group %s for now",
                    member.name,
                    self.display_name,
                )
            else:
                joining[protocol.protocol_id] = member
        if not joining:
            return
        try:
            for protocol_id, member in joining.items():
                await self.mass.players._activate_output_protocol(member, protocol_id)
            await target.set_members(player_ids_to_add=list(joining))
        except Exception as err:  # noqa: BLE001 - the group plays on without them
            self.logger.warning(
                "Could not add %s to group %s: %s",
                ", ".join(member.name for member in joining.values()),
                self.display_name,
                err,
            )

    async def _wait_for_session_protocol(self, member_id: str, domain: str) -> None:
        """Wait a few seconds for a released member to be back on the protocol of the session."""
        deadline = time.monotonic() + RELEASED_MEMBER_RETURN_TIMEOUT
        while (remaining := deadline - time.monotonic()) > 0:
            member = self.mass.players.get_player(member_id)
            # nothing to wait for once it plays on that protocol, never had it, or follows a leader
            if (
                member is None
                or member_id not in self._attr_group_members
                or member.synced_to is not None
                or member.get_output_protocol_by_domain(domain) is None
                or (
                    self._resolve_session_target(member, domain) is not None
                    and self._member_supports_protocol_domain(member, domain)
                )
            ):
                return
            async with self.mass.players.wait_for_player_update(
                member_id, attribute_name="output_protocols", timeout=remaining
            ):
                pass

    async def _hand_over_lost_session(self, old_leader: Player, session: PlayerProtocol) -> bool:
        """
        Hand the live session over to a member it still feeds, after its leader lost its stream.

        Without such a member the group keeps the leader it has.

        :param old_leader: The sync leader, which stays a member.
        :param session: The protocol of the leader, which lost its stream.
        :return: Whether the session was handed over.
        """
        domain = session.provider.domain
        # a set that lost one of its speakers is still fed on the others
        live_ids = [x for x in session.live_session_members if x != session.protocol_id]
        self._align_members_with_session(session)
        target = await self._elect_live_leader(old_leader, live_ids, domain)
        if target is None:
            return False
        # last in line to lead again
        self._attr_group_members.sort(key=lambda x: x == old_leader.player_id)
        await session.set_members(player_ids_to_remove=[session.protocol_id])
        # each step can take a while, and what cost the leader its stream may have hit more
        # members: go by who is fed now, and leave the others to their own return
        while target.protocol_id not in (live_ids := self._still_live(live_ids)):
            if target.player is not None:
                self.mass.players.schedule_active_output_protocol_clear(target.player)
            target = await self._elect_live_leader(old_leader, live_ids, domain)
            if target is None:
                return False
        if remaining_ids := [x for x in live_ids if x != target.protocol_id]:
            await target.set_members(player_ids_to_add=remaining_ids)
        self.logger.info(
            "Dynamic leader switch: %s lost its stream, remaining members of group %s "
            "keep playing, led by %s",
            old_leader.name,
            self.display_name,
            target.display_name,
        )
        self._update_attributes()
        self.update_state()
        return True

    async def _elect_live_leader(
        self, old_leader: Player, live_ids: list[str], domain: str
    ) -> PlayerProtocol | None:
        """
        Make a member that the live session feeds the sync leader.

        :param old_leader: The player that leads the group without such a member.
        :param live_ids: Ids of the protocols the session feeds.
        :param domain: The protocol domain of the session.
        :return: The protocol of the new leader in the session, if there is a new leader.
        """
        live_member_ids = self._to_player_ids(live_ids)
        self.sync_leader = None
        new_leader = self._select_sync_leader(
            preferred_protocol_domain=domain, preferred_member_ids=live_member_ids
        )
        if new_leader is None or new_leader.player_id not in live_member_ids:
            self.sync_leader = old_leader
            return None
        return await self._lead_session(new_leader, domain)

    async def _lead_session(self, leader: Player, domain: str | None) -> PlayerProtocol | None:
        """
        Make a member of the live session the sync leader.

        :param leader: The member.
        :param domain: The protocol domain of the session.
        :return: The protocol of the member that takes part in the session, if any.
        """
        self.sync_leader = leader
        # Ensure the new leader is first in the members list
        self._attr_group_members = [
            leader.player_id,
            *[x for x in self._attr_group_members if x != leader.player_id],
        ]
        target = self._resolve_session_target(leader, domain)
        if target is not None and (
            leader.active_output_protocol is None or leader.resolve_output_protocol() is not target
        ):
            # a member that was put back into the session does not have it as its output, and
            # neither does one that followed its leader on its own protocol: without an
            # active output, a pause of the group would stop it
            await self.mass.players._activate_output_protocol(leader, target.protocol_id)
        return target

    def _session_member_ids(
        self, leader: Player, domain: str | None, outside_ids: list[str]
    ) -> list[str]:
        """
        Return the ids of the protocols of the members that a leader leads in the live session.

        :param leader: The member that leads the session.
        :param domain: The protocol domain of the session.
        :param outside_ids: Player ids of the members that are not in the session.
        """
        protocol_ids: list[str] = []
        for member_id in self._attr_group_members:
            if member_id == leader.player_id or member_id in outside_ids:
                continue
            if member := self.mass.players.get_player(member_id):
                target = self._resolve_session_target(member, domain)
                # one that lost its stream is left to its own return, one that left stays out
                if (
                    target
                    and not target.rejoins_group(self._group_player.player_id)
                    and not self._left_by_itself(member_id, target)
                ):
                    protocol_ids.append(target.protocol_id)
        return protocol_ids

    def _take_joined_members(self, previous: list[str] | None, current: list[str] | None) -> None:
        """
        Make the players that joined the sync leader outside this group members of it.

        Only a group whose members can change takes them.

        :param previous: Ids of the players the sync leader held before.
        :param current: Ids of the players it holds now.
        """
        if not self.is_dynamic:
            return
        # a member this group added itself is listed before its leader holds it, and one it
        # removed is still held for a moment: only a player the leader gains counts
        for player_id in current or []:
            if (
                player_id not in (previous or [])
                and player_id not in self._attr_group_members
                and self._is_member_allowed(player_id)
            ):
                self.logger.debug(
                    "%s joined the leader of group %s outside Music Assistant, "
                    "taking it as a member",
                    player_id,
                    self.display_name,
                )
                self._attr_group_members.append(player_id)

    def _note_left_members(self, previous: list[str] | None, current: list[str] | None) -> None:
        """Note the members the sync leader let go of outside a command on the group."""
        if (leader := self.sync_leader) is None:
            return
        # a command on the group changes what its leader holds itself
        if self.mass.players.is_player_locked(self._group_player.player_id):
            return
        left = {
            player_id
            for player_id in previous or []
            if player_id not in (current or [])
            and player_id != leader.player_id
            and player_id in self._attr_group_members
            and (member := self.mass.players.get_player(player_id)) is not None
            and _is_online(member)
        }
        if left:
            self._left_member_ids |= left
            self._schedule_drop_left_members(leader)

    def _schedule_drop_left_members(self, leader: Player) -> None:
        """Debounce judging the members that left the sync leader."""
        self.mass.call_later(
            REFORM_DEBOUNCE_SECONDS,
            self._drop_left_members,
            leader,
            task_id=f"sync_group_drop_left_{self.protocol_id}",
        )

    def _drop_left_members(self, leader: Player) -> None:
        """Judge the noted members that are still out of the leader's group and do not rejoin it."""
        if self.is_dynamic and self.sync_leader is not leader:
            self._left_member_ids.clear()
            return
        # a group with fixed members judges them by the leader it has by now
        if (current_leader := self.sync_leader) is None:
            return
        group_id = self._group_player.player_id
        if self.mass.players.is_player_locked(group_id):
            # a command works on the group: judge them once it is done
            self._schedule_drop_left_members(current_leader)
            return
        session = self._active_session_protocol()
        domain = session.provider.domain if session else None
        left, self._left_member_ids = self._left_member_ids, set()
        dropped = False
        for member_id in left:
            if (
                member_id not in self._attr_group_members
                or member_id == current_leader.player_id
                or member_id in current_leader.group_members
            ):
                continue
            member = self.mass.players.get_player(member_id)
            if member is None or not _is_online(member):
                # a member that dropped off the network stays in the group until it is back
                continue
            target = self._resolve_session_target(member, domain)
            if target and target.rejoins_group(group_id):
                continue
            if not self.is_dynamic:
                self.logger.debug(
                    "%s left the leader of group %s outside Music Assistant, leaving it out "
                    "until the group plays again",
                    member_id,
                    self.display_name,
                )
                self._kept_out_member_ids.add(member_id)
                continue
            self.logger.info(
                "%s left the leader of group %s outside Music Assistant, dropping it as a member",
                member_id,
                self.display_name,
            )
            self._attr_group_members.remove(member_id)
            dropped = True
        if dropped:
            self.update_state()

    def _session_holder(self, picked: Player, domain: str | None) -> Player:
        """
        Return the member that holds the live session once its leader stepped out of it.

        That is the member picked to lead it, unless the protocol of another member lists
        that one among the members of its group.

        :param picked: The member that was picked to lead the session.
        :param domain: The protocol domain of the session.
        """
        if (target := self._resolve_session_target(picked, domain)) is None:
            return picked
        for member_id in self._attr_group_members:
            if member_id == picked.player_id:
                continue
            if (member := self.mass.players.get_player(member_id)) is None:
                continue
            protocol = self._resolve_session_target(member, domain)
            if protocol is not None and target.protocol_id in protocol.group_members:
                return member
        return picked

    def _still_live(self, protocol_ids: list[str]) -> list[str]:
        """
        Return the ids of the protocols the live session feeds by now.

        :param protocol_ids: Ids of the protocols it fed before.
        """
        for protocol_id in protocol_ids:
            if (protocol := self.mass.players.get_protocol(protocol_id)) and protocol_id in (
                live_ids := protocol.live_session_members
            ):
                return live_ids
        return []

    def _resolve_session_target(self, player: Player, domain: str | None) -> Player | None:
        """
        Resolve the protocol of a player that participates in the live session for ``domain``.

        Returns ``None`` when the player has no protocol of that domain.

        :param player: The player to resolve.
        :param domain: The protocol domain string of the active session
            (e.g. "airplay"). May be None, in which case the protocol of the
            player's device is returned.
        """
        if domain is None:
            return player.device_protocol
        return next(
            (
                protocol
                for protocol in player.attached_protocols.values()
                if protocol.provider.domain == domain
            ),
            None,
        )
