"""Constants for the Sonos (S2) provider."""

from __future__ import annotations

from enum import StrEnum
from typing import NamedTuple

from aiosonos.api.models import PlayBackState as SonosPlayBackState
from music_assistant_models.enums import PlaybackState, PlayerFeature

from music_assistant.models.player import PlayerSource

PLAYBACK_STATE_MAP = {
    SonosPlayBackState.PLAYBACK_STATE_BUFFERING: PlaybackState.PLAYING,
    SonosPlayBackState.PLAYBACK_STATE_IDLE: PlaybackState.IDLE,
    SonosPlayBackState.PLAYBACK_STATE_PAUSED: PlaybackState.PAUSED,
    SonosPlayBackState.PLAYBACK_STATE_PLAYING: PlaybackState.PLAYING,
}

PLAYER_FEATURES_BASE = {
    PlayerFeature.SET_MEMBERS,
    PlayerFeature.PAUSE,
    PlayerFeature.ENQUEUE,
    PlayerFeature.NEXT_PREVIOUS,
    PlayerFeature.SEEK,
    PlayerFeature.SELECT_SOURCE,
    PlayerFeature.GAPLESS_PLAYBACK,
}

SOURCE_LINE_IN = "line_in"
# the line-in of a speaker of the household, followed by the id of that speaker: one id on
# every speaker, so a group member that follows its coordinator finds it in its own list
SOURCE_LINE_IN_OF = f"{SOURCE_LINE_IN}@"
SOURCE_AIRPLAY = "airplay"
SOURCE_SPOTIFY = "spotify"
SOURCE_UNKNOWN = "unknown"
# playback another controller loaded over UPnP, for which the speaker names no source
SOURCE_EXTERNAL = "external"
SOURCE_TV = "tv"
SOURCE_RADIO = "radio"
# a Music Assistant session this server did not start, such as another server's
SOURCE_MUSIC_ASSISTANT = "music_assistant"

PLAYER_SOURCE_MAP = {
    SOURCE_LINE_IN: PlayerSource(
        id=SOURCE_LINE_IN,
        name="Line-in",
        passive=False,
        is_input=True,
        can_play_pause=False,
        can_next_previous=False,
        can_seek=False,
    ),
    SOURCE_TV: PlayerSource(
        id=SOURCE_TV,
        name="TV",
        passive=False,
        is_input=True,
        can_play_pause=False,
        can_next_previous=False,
        can_seek=False,
    ),
    SOURCE_AIRPLAY: PlayerSource(
        id=SOURCE_AIRPLAY,
        name="AirPlay",
        passive=True,
        can_play_pause=True,
        can_next_previous=True,
        can_seek=True,
    ),
    SOURCE_SPOTIFY: PlayerSource(
        id=SOURCE_SPOTIFY,
        name="Spotify",
        passive=True,
        can_play_pause=True,
        can_next_previous=True,
        can_seek=True,
    ),
    SOURCE_RADIO: PlayerSource(
        id=SOURCE_RADIO,
        name="Radio",
        passive=True,
        can_play_pause=True,
        can_next_previous=True,
        can_seek=True,
    ),
    SOURCE_MUSIC_ASSISTANT: PlayerSource(
        id=SOURCE_MUSIC_ASSISTANT,
        name="Music Assistant",
        passive=True,
        can_play_pause=True,
        can_next_previous=True,
        # a Music Assistant queue offers no seeking on Sonos
        can_seek=False,
    ),
}

UNSUPPORTED_MODELS_NATIVE_ANNOUNCEMENTS = ("Play:1",)
