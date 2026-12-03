"""Pandora music provider support for Music Assistant."""

from __future__ import annotations

from typing import TYPE_CHECKING

from music_assistant_models.enums import ProviderFeature

from .provider import PandoraProvider

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.provider import ProviderManifest

    from music_assistant import MusicAssistant
    from music_assistant.models import ProviderInstanceType

# Supported Features - stations are exposed as dynamic radio stations; a like or dislike on a
# station track is sent to Pandora as thumbs up/down; search covers Pandora's catalogue too when
# the account can play on demand
SUPPORTED_FEATURES = {
    ProviderFeature.BROWSE,
    ProviderFeature.SEARCH,
    ProviderFeature.LIBRARY_RADIOS,
    ProviderFeature.FAVORITE_TRACKS_EDIT,
}


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """Initialize provider instance with given configuration."""
    return PandoraProvider(mass, manifest, config, SUPPORTED_FEATURES)


async def get_config_entries(
    mass: MusicAssistant,
    instance_id: str | None = None,
    action: str | None = None,
    values: dict[str, ConfigValueType] | None = None,
) -> tuple[ConfigEntry, ...]:
    """Return configuration entries for this provider."""
    # ruff: noqa: ARG001
    if action == CONF_TAKEOVER_ACTION and instance_id:
        provider = cast("PandoraProvider|None", mass.get_provider(instance_id))
        if provider is not None:
            await provider.takeover_stream()

    return (
        CONF_ENTRY_UNOFFICIAL_PROVIDER,
        ConfigEntry(
            key=CONF_USERNAME,
            type=ConfigEntryType.STRING,
            label="Username",
            description="Your Pandora username or email address",
            required=True,
        ),
        ConfigEntry(
            key=CONF_PASSWORD,
            type=ConfigEntryType.SECURE_STRING,
            label="Password",
            description="Your Pandora password",
            required=True,
        ),
        ConfigEntry(
            key=CONF_SOCKS_URL,
            type=ConfigEntryType.STRING,
            label="Socks proxy server",
            description="This socks proxy is only used to route Pandora network traffic through."
            "\n\nThe server address should be written as:\n"
            "<code>ip_address:port</code> (or <code>socks5://ip_address:port</code>)",
            required=False,
            default_value="",
            advanced=True,
        ),
    )
