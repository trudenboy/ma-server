"""Tests for webserver authentication and user management."""

import asyncio
import hashlib
import logging
import pathlib
import threading
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import partial
from sqlite3 import IntegrityError, OperationalError
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock, PropertyMock, patch

import pytest
from music_assistant_models.auth import AuthProviderType, UserRole
from music_assistant_models.errors import InsufficientPermissions, InvalidDataError

from music_assistant.constants import (
    CONF_PROVIDERS,
    DB_TABLE_BOOKMARKS,
    DB_TABLE_MEDIA_PROGRESS,
    DB_TABLE_PLAY_HISTORY,
    HOMEASSISTANT_SYSTEM_USER,
)
from music_assistant.controllers.config import ConfigController
from music_assistant.controllers.translations import TranslationController
from music_assistant.controllers.webserver.auth import (
    JOIN_CODE_COOLDOWN_SECONDS,
    JOIN_CODE_FAILURE_CEILING,
    JOIN_CODE_LENGTH,
    TOKEN_ABSOLUTE_MAX_EXPIRATION,
    TOKEN_GUEST_EXPIRATION,
    TOKEN_LIST_LIMIT,
    TOKEN_LONG_LIVED_EXPIRATION,
    TOKEN_SHORT_LIVED_EXPIRATION,
    AuthenticationManager,
)
from music_assistant.controllers.webserver.controller import WebserverController
from music_assistant.controllers.webserver.helpers.auth_middleware import (
    get_current_user,
    is_system_user_allowed_admin_command,
    resolve_username_workaround,
    set_current_token,
    set_current_user,
    set_impersonated_user,
)
from music_assistant.controllers.webserver.helpers.auth_providers import (
    CREDENTIAL_MAX_LENGTH,
    DEFAULT_DELAY_TIERS,
    PRUNE_THRESHOLD,
    AuthFailure,
    AuthResult,
    BuiltinLoginProvider,
    LoginRateLimiter,
)
from music_assistant.controllers.webserver.helpers.auth_providers import (
    DEFAULT_LOGIN_DELAY_TIERS,
    BuiltinLoginProvider,
    LoginRateLimiter,
)
from music_assistant.helpers.datetime import utc
from music_assistant.helpers.json import json_dumps, json_loads
from music_assistant.helpers.pkce import pkce_challenge
from music_assistant.mass import MusicAssistant
from tests.common import set_music_source_access

# the port of every stub websocket connection, so that one from the address the stub gateway
# dials from is the gateway's own connection
CLIENT_PORT = 54321
# a client's PKCE pair, and the arguments of a valid sign-in for the remote app
CLIENT_VERIFIER = "client-verifier-" + "v" * 40
CLIENT_CHALLENGE = pkce_challenge(CLIENT_VERIFIER)
APP_SIGN_IN_ARGS = {
    "code_challenge": CLIENT_CHALLENGE,
    "code_challenge_method": "S256",
    "redirect_target": "app",
}


@pytest.fixture
async def mass_minimal(tmp_path: pathlib.Path) -> AsyncGenerator[MusicAssistant]:
    """
    Create a minimal Music Assistant instance for auth testing without starting the webserver.

    :param tmp_path: Temporary directory for test data.
    """
    storage_path = tmp_path / "data"
    cache_path = tmp_path / "cache"
    storage_path.mkdir(parents=True)
    cache_path.mkdir(parents=True)

    # Suppress aiosqlite debug logging
    logging.getLogger("aiosqlite").level = logging.INFO

    mass_instance = MusicAssistant(str(storage_path), str(cache_path))

    # Initialize the minimum required for auth testing
    mass_instance.loop = asyncio.get_running_loop()
    # fixture runs on the event loop thread, like MusicAssistant.start()
    mass_instance.loop_thread_id = threading.get_ident()

    # Create config controller
    mass_instance.config = ConfigController(mass_instance)
    await mass_instance.config.setup()

    # Create webserver controller (but don't start the actual server)
    webserver = WebserverController(mass_instance)
    mass_instance.webserver = webserver

    # Get webserver config and manually set it (avoids starting the server)
    webserver_config = await mass_instance.config.get_core_config("webserver")
    webserver.config = webserver_config

    # Setup auth manager only (not the full webserver with routes/sockets)
    await webserver.auth.setup()

    try:
        yield mass_instance
    finally:
        # Cleanup
        await webserver.auth.close()
        await mass_instance.config.close()


@pytest.fixture
async def auth_manager(mass_minimal: MusicAssistant) -> AuthenticationManager:
    """
    Get authentication manager from mass instance.

    :param mass_minimal: Minimal MusicAssistant instance.
    """
    # deleting a user releases its playlists and drops its favorites through the music
    # controller, which the minimal server does not run
    mass_minimal.music = MagicMock()
    music_database = MagicMock()
    music_database.delete = AsyncMock()
    mass_minimal.music.database = music_database
    mass_minimal.music.playlists.release_user_playlists = AsyncMock()
    mass_minimal.music.favorites = AsyncMock()
    return mass_minimal.webserver.auth


async def test_auth_manager_initialization(auth_manager: AuthenticationManager) -> None:
    """
    Test that the authentication manager initializes correctly.

    :param auth_manager: AuthenticationManager instance.
    """
    assert auth_manager is not None
    assert auth_manager.database is not None
    assert "builtin" in auth_manager.login_providers
    assert isinstance(auth_manager.login_providers["builtin"], BuiltinLoginProvider)


async def test_has_users_initially_empty(auth_manager: AuthenticationManager) -> None:
    """
    Test that has_users returns False when no users exist.

    :param auth_manager: AuthenticationManager instance.
    """
    has_users = auth_manager.has_users
    assert has_users is False


async def test_setup_database_stops_when_the_schema_version_can_not_be_read(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that a failing read of the stored schema version stops the setup and keeps the users.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="keepme")

    with (
        patch.object(
            auth_manager.database,
            "get_row",
            AsyncMock(side_effect=OperationalError("database is locked")),
        ),
        pytest.raises(SetupFailedError, match="database is locked"),
    ):
        await auth_manager._setup_database()

    assert await auth_manager.get_user(user.user_id) is not None


@pytest.mark.parametrize("stored_version", ["not-a-number", None])
async def test_setup_database_stops_on_an_invalid_schema_version(
    auth_manager: AuthenticationManager, stored_version: str | None
) -> None:
    """
    Test that a stored schema version that is not a number stops the setup and changes nothing.

    :param auth_manager: AuthenticationManager instance.
    :param stored_version: The invalid value stored as schema version.
    """
    user = await auth_manager.create_user(username="keepme")
    await _store_auth_schema_version(auth_manager, stored_version)

    with pytest.raises(SetupFailedError, match="schema version"):
        await auth_manager._setup_database()

    assert await auth_manager.get_user(user.user_id) is not None
    row = await auth_manager.database.get_row("settings", {"key": "schema_version"})
    assert row is not None
    assert row["value"] == stored_version


@pytest.mark.parametrize("stored_version", [*range(2, DB_SCHEMA_VERSION + 1), "missing"])
async def test_setup_database_keeps_the_users_of_a_valid_schema_version(
    auth_manager: AuthenticationManager, stored_version: int | str
) -> None:
    """
    Test that the setup migrates from every valid stored schema version and keeps the users.

    :param auth_manager: AuthenticationManager instance.
    :param stored_version: The stored schema version, or "missing" when none is stored.
    """
    user = await auth_manager.create_user(username="keepme")
    if stored_version == "missing":
        await auth_manager.database.delete("settings", {"key": "schema_version"})
        await auth_manager.database.commit()
    else:
        await _store_auth_schema_version(auth_manager, str(stored_version))

    await auth_manager._setup_database()

    assert await auth_manager.get_user(user.user_id) is not None
    row = await auth_manager.database.get_row("settings", {"key": "schema_version"})
    assert row is not None
    assert row["value"] == str(DB_SCHEMA_VERSION)


async def test_create_user(auth_manager: AuthenticationManager) -> None:
    """
    Test creating a new user.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(
        username="testuser",
        role=UserRole.USER,
        display_name="Test User",
    )

    assert user is not None
    assert user.username == "testuser"
    assert user.role == UserRole.USER
    assert user.display_name == "Test User"
    assert user.enabled is True
    assert user.user_id is not None

    # Verify user exists in database
    has_users = auth_manager.has_users
    assert has_users is True


async def test_get_user(auth_manager: AuthenticationManager) -> None:
    """
    Test retrieving a user by ID.

    :param auth_manager: AuthenticationManager instance.
    """
    # Create a user first
    created_user = await auth_manager.create_user(username="getuser", role=UserRole.USER)

    # Set current user for authorization (get_user requires admin role)
    admin_user = await auth_manager.create_user(username="admin", role=UserRole.ADMIN)
    set_current_user(admin_user)

    # Retrieve the user
    retrieved_user = await auth_manager.get_user(created_user.user_id)

    assert retrieved_user is not None
    assert retrieved_user.user_id == created_user.user_id
    assert retrieved_user.username == created_user.username


async def test_create_user_with_builtin_provider(auth_manager: AuthenticationManager) -> None:
    """
    Test creating a user with built-in authentication.

    :param auth_manager: AuthenticationManager instance.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert builtin_provider is not None
    assert isinstance(builtin_provider, BuiltinLoginProvider)

    user = await builtin_provider.create_user_with_password(
        username="testuser2",
        password="testpassword123",
        role=UserRole.USER,
    )

    assert user is not None
    assert user.username == "testuser2"


async def test_authenticate_with_password(auth_manager: AuthenticationManager) -> None:
    """
    Test authenticating with username and password.

    :param auth_manager: AuthenticationManager instance.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert builtin_provider is not None
    assert isinstance(builtin_provider, BuiltinLoginProvider)

    # Create user with password
    await builtin_provider.create_user_with_password(
        username="authtest",
        password="secure_password_123",
        role=UserRole.USER,
    )

    # Test successful authentication
    result = await auth_manager.authenticate_with_credentials(
        "builtin",
        {"username": "authtest", "password": "secure_password_123"},
    )

    assert result.success is True
    assert result.user is not None
    assert result.user.username == "authtest"
    # Note: Built-in provider doesn't auto-generate access token on login,
    # that's done by the web login flow. We just verify authentication succeeds.

    # Test failed authentication with wrong password
    result = await auth_manager.authenticate_with_credentials(
        "builtin",
        {"username": "authtest", "password": "wrong_password"},
    )

    assert result.success is False
    assert result.user is None
    assert result.error is not None


async def test_authenticate_with_unknown_username_still_hashes_the_password(
    auth_manager: AuthenticationManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test that a login with an unknown username costs a password hash like a known one.

    :param auth_manager: AuthenticationManager instance.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert isinstance(builtin_provider, BuiltinLoginProvider)
    hash_password = AsyncMock(wraps=builtin_provider._hash_password)
    monkeypatch.setattr(builtin_provider, "_hash_password", hash_password)

    result = await auth_manager.authenticate_with_credentials(
        "builtin", {"username": "nosuchuser", "password": "some_password"}
    )

    assert result == AuthResult(
        success=False,
        error="Invalid username or password",
        translation_key="login_failed",
    )
    hash_password.assert_awaited_once()


async def test_password_sign_in_attempts_started_together_share_one_limit(
    auth_manager: AuthenticationManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test that every password sign-in counts from the moment it starts.

    :param auth_manager: AuthenticationManager instance.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    builtin_provider = auth_manager.login_providers["builtin"]
    assert isinstance(builtin_provider, BuiltinLoginProvider)
    await builtin_provider.create_user_with_password("alice", "secure_password_123")
    hash_password = AsyncMock(wraps=builtin_provider._hash_password)
    monkeypatch.setattr(builtin_provider, "_hash_password", hash_password)

    results = await asyncio.gather(
        *(
            builtin_provider.authenticate({"username": "alice", "password": f"wrong_{index}"})
            for index in range(20)
        ),
        builtin_provider.authenticate({"username": "alice", "password": "secure_password_123"}),
    )

    allowed_attempts = DEFAULT_DELAY_TIERS[0][0]
    evaluated = hash_password.await_count
    assert evaluated == allowed_attempts, (
        f"{evaluated} attempts evaluated, {allowed_attempts} allowed"
    )
    assert [result.translation_key for result in results] == (
        ["login_failed"] * allowed_attempts + ["rate_limited"] * (21 - allowed_attempts)
    )


async def test_password_sign_in_after_the_delay_clears_the_count(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that the right password signs in once the delay is over and clears the count.

    :param auth_manager: AuthenticationManager instance.
    """
    builtin_provider = auth_manager.login_providers["builtin"]
    assert isinstance(builtin_provider, BuiltinLoginProvider)
    await builtin_provider.create_user_with_password("alice", "secure_password_123")
    right = {"username": "alice", "password": "secure_password_123"}
    allowed_attempts, delay = DEFAULT_DELAY_TIERS[0]

    for _ in range(allowed_attempts):
        result = await builtin_provider.authenticate({"username": "alice", "password": "wrong"})
        assert result.translation_key == "login_failed"
    assert (await builtin_provider.authenticate(right)).translation_key == "rate_limited"
    assert builtin_provider._rate_limiter.get_attempt_count("alice") == allowed_attempts

    later = utc() + timedelta(seconds=delay)
    with patch(
        "music_assistant.controllers.webserver.helpers.auth_providers.utc", return_value=later
    ):
        assert (await builtin_provider.authenticate(right)).success is True
        assert builtin_provider._rate_limiter.get_attempt_count("alice") == 0


@pytest.mark.parametrize(
    ("username", "password"),
    [
        ("u" * (CREDENTIAL_MAX_LENGTH + 1), "some_password"),
        ("alice", "p" * (CREDENTIAL_MAX_LENGTH + 1)),
    ],
    ids=["username", "password"],
)
async def test_password_sign_in_refuses_a_too_long_value(
    auth_manager: AuthenticationManager,
    caplog: pytest.LogCaptureFixture,
    username: str,
    password: str,
) -> None:
    """
    Test that a too long username or password is answered as a wrong one, and not kept or logged.

    :param auth_manager: AuthenticationManager instance.
    :param caplog: Pytest log capture fixture.
    :param username: The username to sign in with.
    :param password: The password to sign in with.
    """
    builtin_provider = auth_manager.login_providers["builtin"]
    assert isinstance(builtin_provider, BuiltinLoginProvider)
    caplog.set_level(logging.DEBUG)
    caplog.clear()

    for _ in range(DEFAULT_DELAY_TIERS[0][0] + 1):
        result = await builtin_provider.authenticate({"username": username, "password": password})
        assert result == AuthResult(
            success=False, error="Invalid username or password", translation_key="login_failed"
        )

    assert builtin_provider._rate_limiter._failed_attempts == {}
    assert username not in caplog.text
    assert password not in caplog.text


async def test_password_hashing_runs_at_most_two_at_a_time(
    auth_manager: AuthenticationManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test that a third password hash waits until one of two running hashes is done.

    :param auth_manager: AuthenticationManager instance.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert isinstance(builtin_provider, BuiltinLoginProvider)
    release = threading.Event()
    started = threading.Semaphore(0)
    running = 0
    peak = 0
    lock = threading.Lock()

    def blocking_hash(*_args: Any) -> bytes:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        started.release()
        release.wait(5)
        with lock:
            running -= 1
        return b"hash"

    monkeypatch.setattr(hashlib, "pbkdf2_hmac", blocking_hash)
    tasks = [
        asyncio.create_task(builtin_provider._hash_password("password", f"user{idx}"))
        for idx in range(3)
    ]
    for _ in range(2):
        assert await asyncio.to_thread(started.acquire, True, 5)
    # the third hash must not start while the first two still run, also when the caller of
    # a running hash is cancelled
    assert not await asyncio.to_thread(started.acquire, True, 0.2)
    tasks[0].cancel()
    assert not await asyncio.to_thread(started.acquire, True, 0.2)
    assert peak == 2

    release.set()
    await asyncio.gather(*tasks[1:])
    assert peak == 2


async def test_authenticate_with_password_refuses_a_disabled_user(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that a disabled user is told so only after giving the right password.

    :param auth_manager: AuthenticationManager instance.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert isinstance(builtin_provider, BuiltinLoginProvider)
    admin = await auth_manager.create_user(username="disabledloginadmin", role=UserRole.ADMIN)
    user = await builtin_provider.create_user_with_password(
        username="disabledlogin", password="secure_password_123"
    )
    set_current_user(admin)
    await auth_manager.disable_user(user.user_id)

    result = await auth_manager.authenticate_with_credentials(
        "builtin", {"username": "disabledlogin", "password": "secure_password_123"}
    )
    assert result == AuthResult(
        success=False, error="User account is disabled", translation_key="user_account_disabled"
    )

    result = await auth_manager.authenticate_with_credentials(
        "builtin", {"username": "disabledlogin", "password": "wrong_password"}
    )
    assert result == AuthResult(
        success=False,
        error="Invalid username or password",
        translation_key="login_failed",
    )


async def test_create_token(auth_manager: AuthenticationManager) -> None:
    """
    Test creating access tokens.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="tokenuser", role=UserRole.USER)

    # Create short-lived token
    short_token = await auth_manager.create_token(user, "Test Device", is_long_lived=False)
    assert short_token is not None
    assert len(short_token) > 0

    # Create long-lived token
    long_token = await auth_manager.create_token(user, "API Key", is_long_lived=True)
    assert long_token is not None
    assert len(long_token) > 0
    assert long_token != short_token


async def test_authenticate_with_token(auth_manager: AuthenticationManager) -> None:
    """
    Test authenticating with an access token.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="tokenauth", role=UserRole.USER)
    token = await auth_manager.create_token(user, "Test Token", is_long_lived=False)

    # Authenticate with token
    authenticated_user = await auth_manager.authenticate_with_token(token)

    assert authenticated_user is not None
    assert authenticated_user.user_id == user.user_id
    assert authenticated_user.username == user.username


async def test_token_expiration(auth_manager: AuthenticationManager) -> None:
    """
    Test that expired tokens are rejected.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="expireuser", role=UserRole.USER)
    token = await auth_manager.create_token(user, "Expire Test", is_long_lived=False)

    # Hash the token to look it up
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None

    # Manually expire the token by setting expires_at in the past
    past_time = utc() - timedelta(days=1)
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": token_row["token_id"]},
        {"expires_at": past_time.isoformat()},
    )

    # Try to authenticate with expired token
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is None


async def test_update_user_profile(auth_manager: AuthenticationManager) -> None:
    """
    Test updating user profile information.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(
        username="updateuser",
        role=UserRole.USER,
        display_name="Original Name",
    )

    # Update user profile
    updated_user = await auth_manager.update_user(
        user,
        display_name="New Name",
        avatar_url="https://example.com/avatar.jpg",
    )

    assert updated_user is not None
    assert updated_user.display_name == "New Name"
    assert updated_user.avatar_url == "https://example.com/avatar.jpg"
    assert updated_user.username == user.username


async def test_change_password(auth_manager: AuthenticationManager) -> None:
    """
    Test changing user password.

    :param auth_manager: AuthenticationManager instance.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert builtin_provider is not None
    assert isinstance(builtin_provider, BuiltinLoginProvider)

    # Create user with password
    user = await builtin_provider.create_user_with_password(
        username="pwdchange",
        password="old_password_123",
        role=UserRole.USER,
    )

    # Change password
    success = await builtin_provider.change_password(
        user,
        "old_password_123",
        "new_password_456",
    )
    assert success is True

    # Verify old password no longer works
    result = await auth_manager.authenticate_with_credentials(
        "builtin",
        {"username": "pwdchange", "password": "old_password_123"},
    )
    assert result.success is False

    # Verify new password works
    result = await auth_manager.authenticate_with_credentials(
        "builtin",
        {"username": "pwdchange", "password": "new_password_456"},
    )
    assert result.success is True


async def test_revoke_token(auth_manager: AuthenticationManager) -> None:
    """
    Test revoking an access token.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="revokeuser", role=UserRole.USER)
    token = await auth_manager.create_token(user, "Revoke Test", is_long_lived=False)

    # Set current user context for authorization
    set_current_user(user)

    # Get token_id
    token_id = await auth_manager.get_token_id_from_token(token)
    assert token_id is not None

    # Token should work before revocation
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is not None

    # Revoke the token
    await auth_manager.revoke_token(token_id)

    # Token should not work after revocation
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is None


async def test_list_users(auth_manager: AuthenticationManager) -> None:
    """
    Test listing all users (requires the users.read scope).

    :param auth_manager: AuthenticationManager instance.
    """
    # Create admin user and set as current
    admin = await auth_manager.create_user(username="listadmin", role=UserRole.ADMIN)
    set_current_user(admin)

    # Create some test users
    await auth_manager.create_user(username="user1", role=UserRole.USER)
    await auth_manager.create_user(username="user2", role=UserRole.USER)
    system_user = await auth_manager.get_homeassistant_system_user()

    # List all users
    users = await auth_manager.list_users()

    usernames = [u.username for u in users]
    assert "listadmin" in usernames
    assert "user1" in usernames
    assert "user2" in usernames
    # the Home Assistant system user is listed with its service role
    listed_system_user = next(u for u in users if u.user_id == system_user.user_id)
    assert listed_system_user.role == UserRole.SERVICE


async def test_disable_enable_user(auth_manager: AuthenticationManager) -> None:
    """
    Test disabling and enabling user accounts.

    :param auth_manager: AuthenticationManager instance.
    """
    # Create admin and regular user
    admin = await auth_manager.create_user(username="disableadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="disableuser", role=UserRole.USER)

    # Set admin as current user
    set_current_user(admin)

    # Disable the user
    await auth_manager.disable_user(user.user_id)

    # Verify user is disabled
    disabled_user = await auth_manager.get_user(user.user_id)
    assert disabled_user is None  # get_user filters out disabled users

    # Enable the user
    await auth_manager.enable_user(user.user_id)

    # Verify user is enabled
    enabled_user = await auth_manager.get_user(user.user_id)
    assert enabled_user is not None


async def test_user_lookups_include_a_disabled_user_only_on_request(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that the user lookups only return a disabled user when asked to include it.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="lookupadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="lookupuser", role=UserRole.USER)
    await auth_manager.link_user_to_provider(user, AuthProviderType.HOME_ASSISTANT, "ha_lookup")
    set_current_user(admin)
    await auth_manager.disable_user(user.user_id)

    assert await auth_manager.get_user(user.user_id) is None
    assert await auth_manager.get_user_by_username("lookupuser") is None
    assert (
        await auth_manager.get_user_by_provider_link(AuthProviderType.HOME_ASSISTANT, "ha_lookup")
        is None
    )
    for found in (
        await auth_manager.get_user(user.user_id, include_disabled=True),
        await auth_manager.get_user_by_username("LookupUser", include_disabled=True),
        await auth_manager.get_user_by_provider_link(
            AuthProviderType.HOME_ASSISTANT, "ha_lookup", include_disabled=True
        ),
    ):
        assert found is not None
        assert found.user_id == user.user_id
        assert not found.enabled


async def test_cannot_disable_own_account(auth_manager: AuthenticationManager) -> None:
    """
    Test that users cannot disable their own account.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="selfadmin", role=UserRole.ADMIN)
    set_current_user(admin)

    # Try to disable own account
    with pytest.raises(InvalidDataError, match="Cannot disable your own account"):
        await auth_manager.disable_user(admin.user_id)


@pytest.mark.parametrize("operation", ["disable", "delete"])
async def test_admins_removing_each_other_at_once_keep_one_enabled_admin(
    auth_manager: AuthenticationManager, operation: str
) -> None:
    """
    Test that two admins disabling or deleting each other at once leave one enabled admin.

    :param auth_manager: AuthenticationManager instance.
    :param operation: Whether the admins disable or delete each other.
    """
    first = await auth_manager.create_user(username="firstadmin", role=UserRole.ADMIN)
    second = await auth_manager.create_user(username="secondadmin", role=UserRole.ADMIN)

    async def remove(acting_admin: User, target: User) -> None:
        set_current_user(acting_admin)
        if operation == "disable":
            await auth_manager.disable_user(target.user_id)
        else:
            await auth_manager.delete_user(target.user_id)

    results = await asyncio.gather(
        remove(first, second), remove(second, first), return_exceptions=True
    )

    refused = [result for result in results if isinstance(result, InvalidDataError)]
    assert len(refused) == 1
    assert refused[0].translation_key == "last_admin"
    assert (
        await auth_manager.database.get_count_from_query(
            "SELECT user_id FROM users WHERE role = :role AND enabled = 1",
            {"role": UserRole.ADMIN.value},
        )
        == 1
    )


async def test_user_preferences(auth_manager: AuthenticationManager) -> None:
    """
    Test updating user preferences.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="prefuser", role=UserRole.USER)

    # Update preferences
    preferences = {"theme": "dark", "language": "en"}
    updated_user = await auth_manager.update_user_preferences(user, preferences)

    assert updated_user is not None
    assert updated_user.preferences == preferences


async def test_user_preferences_update_is_announced(
    auth_manager: AuthenticationManager, mass_minimal: MusicAssistant
) -> None:
    """
    Test that a preferences update tells the clients of that user that the user changed.

    :param auth_manager: AuthenticationManager instance.
    :param mass_minimal: Minimal MusicAssistant instance.
    """
    user = await auth_manager.create_user(username="prefuser", role=UserRole.USER)
    announced: list[str | None] = []
    mass_minimal.subscribe(lambda event: announced.append(event.object_id), EventType.USER_UPDATED)

    await auth_manager.update_user_preferences(user, {"theme": "dark"})
    await asyncio.sleep(0)

    assert announced == [user.user_id]


async def test_link_user_to_provider(auth_manager: AuthenticationManager) -> None:
    """
    Test linking user to authentication provider.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="linkuser", role=UserRole.USER)

    # Link to provider
    link = await auth_manager.link_user_to_provider(
        user,
        AuthProviderType.HOME_ASSISTANT,
        "ha_user_123",
    )

    assert link is not None
    assert link.user_id == user.user_id
    assert link.provider_type == AuthProviderType.HOME_ASSISTANT
    assert link.provider_user_id == "ha_user_123"

    # Retrieve user by provider link
    retrieved_user = await auth_manager.get_user_by_provider_link(
        AuthProviderType.HOME_ASSISTANT,
        "ha_user_123",
    )

    assert retrieved_user is not None
    assert retrieved_user.user_id == user.user_id


async def test_get_my_providers_hides_the_builtin_password_hash(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that the provider links listing leaves out the builtin password hash.

    :param auth_manager: AuthenticationManager instance.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert isinstance(builtin_provider, BuiltinLoginProvider)
    user = await builtin_provider.create_user_with_password(
        username="providersuser", password="testpassword123", role=UserRole.USER
    )
    await auth_manager.link_user_to_provider(user, AuthProviderType.HOME_ASSISTANT, "ha_user_456")
    set_current_user(user)

    providers = {p["provider_type"]: p for p in await auth_manager.get_my_providers()}

    assert providers[AuthProviderType.BUILTIN]["provider_user_id"] == ""
    assert providers[AuthProviderType.HOME_ASSISTANT]["provider_user_id"] == "ha_user_456"
    # the stored link keeps the hash, so the password still works
    result = await auth_manager.authenticate_with_credentials(
        "builtin", {"username": "providersuser", "password": "testpassword123"}
    )
    assert result.success is True


async def test_homeassistant_system_user(auth_manager: AuthenticationManager) -> None:
    """
    Test Home Assistant system user creation.

    :param auth_manager: AuthenticationManager instance.
    """
    # Get or create system user
    system_user = await auth_manager.get_homeassistant_system_user()

    assert system_user is not None
    assert system_user.username == HOMEASSISTANT_SYSTEM_USER
    assert system_user.display_name == "Home Assistant Integration"
    assert system_user.role == UserRole.SERVICE

    # Getting it again should return the same user
    system_user2 = await auth_manager.get_homeassistant_system_user()
    assert system_user2.user_id == system_user.user_id


async def test_homeassistant_system_user_token_stable_across_restarts(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that a valid Home Assistant integration token is reused on repeated announces.

    The addon announces on every startup; re-minting each time would invalidate the
    token the HA integration still holds (issue #158174). Repeated calls must return
    the exact same token so the re-announce is idempotent.

    :param auth_manager: AuthenticationManager instance.
    """
    token1 = await auth_manager.get_homeassistant_system_user_token()
    assert token1 is not None

    # A later startup (restart) returns the same token unchanged.
    token2 = await auth_manager.get_homeassistant_system_user_token()
    assert token2 == token1

    user = await auth_manager.authenticate_with_token(token1)
    assert user is not None
    assert user.username == HOMEASSISTANT_SYSTEM_USER


async def test_homeassistant_system_user_token_reissued_when_invalid(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that a fresh token is minted once the existing one is revoked or gone.

    :param auth_manager: AuthenticationManager instance.
    """
    token1 = await auth_manager.get_homeassistant_system_user_token()

    # Drop the token row, as would happen if it expired or was revoked.
    token_id = auth_manager.jwt_helper.get_token_id(token1)
    await auth_manager.database.delete("auth_tokens", {"token_id": token_id})

    token2 = await auth_manager.get_homeassistant_system_user_token()
    assert token2 != token1
    assert await auth_manager.authenticate_with_token(token2) is not None
    assert await auth_manager.authenticate_with_token(token1) is None


async def test_homeassistant_system_user_token_rotated_before_absolute_max(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that the Home Assistant integration token is rotated before its absolute cap.

    The integration cannot reauth while running as an addon, so the token must be
    replaced (and re-announced) before the absolute lifetime cap silently strands
    the integration (issue #171938). The superseded token must remain valid so the
    integration keeps working until it reloads with the new one.

    :param auth_manager: AuthenticationManager instance.
    """
    token1 = await auth_manager.get_homeassistant_system_user_token()
    token_id = auth_manager.jwt_helper.get_token_id(token1)

    # Age the token into the rotation window (close to the absolute cap, still valid).
    now = utc()
    created_at = now - timedelta(days=TOKEN_ABSOLUTE_MAX_EXPIRATION - 1)
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": token_id},
        {
            "created_at": created_at.isoformat(),
            "expires_at": (now + timedelta(days=1)).isoformat(),
        },
    )

    # The next (periodic) announce must mint a replacement.
    token2 = await auth_manager.get_homeassistant_system_user_token()
    assert token2 != token1

    # Both tokens work: the old one until it expires, the new one going forward.
    assert await auth_manager.authenticate_with_token(token1) is not None
    assert await auth_manager.authenticate_with_token(token2) is not None

    # The new token is stable again on subsequent announces.
    assert await auth_manager.get_homeassistant_system_user_token() == token2


async def test_homeassistant_system_user_token_cleans_up_expired_rows(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that expired Home Assistant integration token rows are removed on rotation.

    :param auth_manager: AuthenticationManager instance.
    """
    token1 = await auth_manager.get_homeassistant_system_user_token()
    token_id = auth_manager.jwt_helper.get_token_id(token1)

    # Expire the token entirely so the next announce mints a replacement.
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": token_id},
        {"expires_at": (utc() - timedelta(days=1)).isoformat()},
    )

    token2 = await auth_manager.get_homeassistant_system_user_token()
    assert token2 != token1
    assert await auth_manager.database.get_row("auth_tokens", {"token_id": token_id}) is None


async def test_update_user_role(auth_manager: AuthenticationManager) -> None:
    """
    Test updating user role (admin only).

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="roleadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="roleuser", role=UserRole.USER)

    # Update role
    success = await auth_manager.update_user_role(user.user_id, UserRole.ADMIN, admin)
    assert success is True

    # Verify role was updated
    set_current_user(admin)
    updated_user = await auth_manager.get_user(user.user_id)
    assert updated_user is not None
    assert updated_user.role == UserRole.ADMIN


async def test_a_source_owner_can_not_be_made_a_guest(auth_manager: AuthenticationManager) -> None:
    """
    Test that a user owning music sources can not be made a guest.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="guestadmin", role=UserRole.ADMIN)
    owner = await auth_manager.create_user(username="sourceowner", role=UserRole.USER)
    member = await auth_manager.create_user(username="sharedmember", role=UserRole.USER)
    set_music_source_access(
        auth_manager.mass,
        {
            "spotify--owned": ProviderAccess(
                owner=owner.user_id,
                sharing=ProviderSharing.SELECTED,
                shared_users=[member.user_id],
            ),
        },
    )

    with pytest.raises(InvalidDataError, match="can not own a music source") as excinfo:
        await auth_manager.update_user_role(owner.user_id, UserRole.GUEST, admin)
    assert excinfo.value.translation_key == "role_can_not_own_music_sources"

    # a place on a share list is no obstacle, a guest may be given one
    assert await auth_manager.update_user_role(member.user_id, UserRole.GUEST, admin) is True

    set_current_user(admin)
    for user, role in ((owner, UserRole.USER), (member, UserRole.GUEST)):
        updated_user = await auth_manager.get_user(user.user_id)
        assert updated_user is not None
        assert updated_user.role == role


async def test_delete_user(auth_manager: AuthenticationManager) -> None:
    """
    Test deleting a user account.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="deleteadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="deleteuser", role=UserRole.USER)

    # Set admin as current user
    set_current_user(admin)

    # Delete the user
    await auth_manager.delete_user(user.user_id)

    # Verify user is deleted
    deleted_user = await auth_manager.get_user(user.user_id)
    assert deleted_user is None


async def test_delete_user_removes_dependent_rows(
    auth_manager: AuthenticationManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test that deleting a user takes its tokens, join codes and provider links with it.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="cascadeadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="cascadeuser", role=UserRole.GUEST)
    await auth_manager.create_token(user, "Device", is_long_lived=False)
    await auth_manager.link_user_to_provider(user, AuthProviderType.BUILTIN, "provider-uid")
    await auth_manager.generate_join_code(user)
    progress_delete = AsyncMock()
    monkeypatch.setattr(auth_manager.mass.music.database, "delete", progress_delete)
    tables = ("auth_tokens", "join_codes", "user_auth_providers")
    for table in tables:
        assert await auth_manager.database.get_rows(table, {"user_id": user.user_id}) != []

    set_current_user(admin)
    await auth_manager.delete_user(user.user_id)

    for table in tables:
        assert await auth_manager.database.get_rows(table, {"user_id": user.user_id}) == []
    assert progress_delete.await_args_list == [
        call(DB_TABLE_MEDIA_PROGRESS, {"userid": user.user_id}),
        call(DB_TABLE_PLAY_HISTORY, {"userid": user.user_id}),
        call(DB_TABLE_BOOKMARKS, {"user_id": user.user_id}),
    ]


async def test_delete_user_releases_its_playlists(auth_manager: AuthenticationManager) -> None:
    """
    Test that the playlists of a deleted user are released.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="playlistadmin", role=UserRole.ADMIN)
    leaver = await auth_manager.create_user(username="playlistleaver", role=UserRole.USER)

    set_current_user(admin)
    await auth_manager.delete_user(leaver.user_id)

    release = auth_manager.mass.music.playlists.release_user_playlists
    assert isinstance(release, AsyncMock)
    release.assert_awaited_once_with(leaver.user_id)


async def test_delete_user_releases_its_music_sources(auth_manager: AuthenticationManager) -> None:
    """
    Test that the music sources of a deleted user outlive it.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="sourceadmin", role=UserRole.ADMIN)
    leaver = await auth_manager.create_user(username="leaver", role=UserRole.USER)
    set_music_source_access(
        auth_manager.mass,
        {
            "spotify--owned": ProviderAccess(owner=leaver.user_id, sharing=ProviderSharing.MEMBERS),
            "qobuz--private": ProviderAccess(owner=leaver.user_id, sharing=ProviderSharing.PRIVATE),
            "tidal--shared": ProviderAccess(
                owner=admin.user_id,
                sharing=ProviderSharing.SELECTED,
                shared_users=[leaver.user_id, admin.user_id],
            ),
            "jellyfin--household": None,
        },
    )

    set_current_user(admin)
    await auth_manager.delete_user(leaver.user_id)

    # the sources it owned keep their sharing but lose their owner
    assert auth_manager.mass.config.get(f"{CONF_PROVIDERS}/spotify--owned/access") == {
        "owner": None,
        "sharing": "members",
        "shared_users": [],
        "shared_playback": "without_own",
    }
    # which leaves a private source visible to nobody until an admin sets its access
    assert auth_manager.mass.config.get(f"{CONF_PROVIDERS}/qobuz--private/access") == {
        "owner": None,
        "sharing": "private",
        "shared_users": [],
        "shared_playback": "without_own",
    }
    assert auth_manager.mass.config.get(f"{CONF_PROVIDERS}/tidal--shared/access") == {
        "owner": admin.user_id,
        "sharing": "selected",
        "shared_users": [admin.user_id],
        "shared_playback": "without_own",
    }
    assert auth_manager.mass.config.get(f"{CONF_PROVIDERS}/jellyfin--household/access") is None


async def test_user_reads_report_the_derived_music_sources(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that the provider filter an API client reads holds the user's music sources.

    :param auth_manager: AuthenticationManager instance.
    """
    owner = await auth_manager.create_user(username="owner", role=UserRole.USER)
    member = await auth_manager.create_user(username="member", role=UserRole.USER)
    set_music_source_access(
        auth_manager.mass,
        {
            "spotify--household": None,
            "tidal--private": ProviderAccess(owner=owner.user_id, sharing=ProviderSharing.PRIVATE),
        },
    )

    set_current_user(member)
    assert (await auth_manager.get_current_user_info()).provider_filter == ["spotify--household"]
    # a user that may see every source is reported as unrestricted
    set_current_user(owner)
    assert (await auth_manager.get_current_user_info()).provider_filter == []

    listed = {user.username: user.provider_filter for user in await auth_manager.list_users()}
    assert listed == {"owner": [], "member": ["spotify--household"]}
    user_info = await auth_manager.get_user_info(member.user_id)
    assert user_info is not None
    assert user_info.provider_filter == ["spotify--household"]
    # the internal lookup is not an api read path, so it stamps nothing
    internal_user = await auth_manager.get_user(member.user_id)
    assert internal_user is not None
    assert internal_user.provider_filter == []


async def test_prune_orphaned_user_rows(auth_manager: AuthenticationManager) -> None:
    """
    Test that rows left behind by an earlier user deletion are cleaned up.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="survivinguser", role=UserRole.USER)
    await auth_manager.create_token(user, "Keep Me", is_long_lived=False)
    # a live row in every table, so a sweep that is too broad cannot go unnoticed
    await auth_manager.database.insert(
        "user_auth_providers",
        {
            "link_id": "live-link",
            "user_id": user.user_id,
            "provider_type": AuthProviderType.BUILTIN.value,
            "provider_user_id": "live-provider-uid",
            "created_at": utc().isoformat(),
        },
    )
    await auth_manager.database.insert(
        "join_codes",
        {
            "code_id": "live-code",
            "code": "LIVECODE1234",
            "user_id": user.user_id,
            "created_at": utc().isoformat(),
            "expires_at": (utc() + timedelta(hours=1)).isoformat(),
        },
    )
    # rows a pre-fix delete_user would have left behind
    await auth_manager.database.insert(
        "auth_tokens",
        {
            "token_id": "orphan-token",
            "user_id": "deleted-user-id",
            "token_hash": "orphan-hash",
            "name": "Orphan",
            "created_at": utc().isoformat(),
            "expires_at": (utc() + timedelta(days=1)).isoformat(),
            "is_long_lived": 1,
        },
    )
    await auth_manager.database.insert(
        "user_auth_providers",
        {
            "link_id": "orphan-link",
            "user_id": "deleted-user-id",
            "provider_type": AuthProviderType.HOME_ASSISTANT.value,
            "provider_user_id": "ha-user-id",
            "created_at": utc().isoformat(),
        },
    )
    await auth_manager.database.insert(
        "join_codes",
        {
            "code_id": "orphan-code",
            "code": "ORPHANCODE12",
            "user_id": "deleted-user-id",
            "created_at": utc().isoformat(),
            "expires_at": (utc() + timedelta(hours=1)).isoformat(),
        },
    )

    await auth_manager._prune_orphaned_user_rows()

    for table in ("auth_tokens", "join_codes", "user_auth_providers"):
        assert await auth_manager.database.get_rows(table, {"user_id": "deleted-user-id"}) == []
        # the live user's rows are untouched
        assert await auth_manager.database.get_rows(table, {"user_id": user.user_id}) != []


async def test_cannot_delete_own_account(auth_manager: AuthenticationManager) -> None:
    """
    Test that users cannot delete their own account.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="selfdeleteadmin", role=UserRole.ADMIN)
    set_current_user(admin)

    # Try to delete own account
    with pytest.raises(InvalidDataError, match="Cannot delete your own account"):
        await auth_manager.delete_user(admin.user_id)


async def test_the_system_user_can_not_be_deleted_or_disabled(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that the Home Assistant system user can not be deleted or disabled."""
    admin = await auth_manager.create_user(username="systemadmin", role=UserRole.ADMIN)
    system_user = await auth_manager.get_homeassistant_system_user()
    set_current_user(admin)

    for command in (auth_manager.delete_user, auth_manager.disable_user):
        with pytest.raises(InvalidDataError) as excinfo:
            await command(system_user.user_id)
        assert excinfo.value.translation_key == "system_user_protected"

    assert await auth_manager.get_user(system_user.user_id) is not None


async def test_the_system_user_keeps_its_username_role_and_password(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that the username, role and password of the Home Assistant system user stay."""
    admin = await auth_manager.create_user(username="systemeditor", role=UserRole.ADMIN)
    system_user = await auth_manager.get_homeassistant_system_user()
    set_current_user(admin)

    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.update_user_profile(user_id=system_user.user_id, username="renamed")
    assert excinfo.value.translation_key == "system_user_protected"
    # an empty username would otherwise be stored along with the other field
    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.update_user_profile(
            user_id=system_user.user_id, username="", display_name="Renamed"
        )
    assert excinfo.value.translation_key == "system_user_protected"
    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.update_user_profile(user_id=system_user.user_id, role="user")
    assert excinfo.value.translation_key == "system_user_protected"
    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.update_user_profile(user_id=system_user.user_id, password="password123")
    assert excinfo.value.translation_key == "system_user_protected"
    # nor can the account rename itself
    set_current_user(system_user)
    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.update_user_profile(username="renamed")
    assert excinfo.value.translation_key == "system_user_protected"

    # the rest of its profile stays editable
    set_current_user(admin)
    updated_user = await auth_manager.update_user_profile(
        user_id=system_user.user_id, display_name="Home Assistant"
    )
    assert updated_user.display_name == "Home Assistant"
    assert updated_user.username == HOMEASSISTANT_SYSTEM_USER
    assert updated_user.role == UserRole.SERVICE
    assert not await auth_manager.database.get_rows(
        "user_auth_providers", {"user_id": system_user.user_id}
    )


async def test_update_user_profile_refuses_a_too_short_username(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that a too short username is refused without applying the rest of the update."""
    admin = await auth_manager.create_user(username="shortadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="shortuser", display_name="Short User")
    set_current_user(admin)

    for username in ("", "   ", "a"):
        with pytest.raises(InvalidDataError) as excinfo:
            await auth_manager.update_user_profile(
                user_id=user.user_id, username=username, display_name="Renamed", role="admin"
            )
        assert excinfo.value.translation_key == "username_too_short"

    unchanged_user = await auth_manager.get_user(user.user_id)
    assert unchanged_user is not None
    assert unchanged_user.username == "shortuser"
    assert unchanged_user.display_name == "Short User"
    assert unchanged_user.role == UserRole.USER


async def test_the_system_username_is_reserved(auth_manager: AuthenticationManager) -> None:
    """Test that no user can take the system username, also before that account exists."""
    admin = await auth_manager.create_user(username="reservedadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="renamer")
    assert await auth_manager.get_user_by_username(HOMEASSISTANT_SYSTEM_USER) is None

    set_current_user(admin)
    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.create_user_with_api(
            username=HOMEASSISTANT_SYSTEM_USER, password="password123"
        )
    assert excinfo.value.translation_key == "username_taken"

    set_current_user(user)
    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.update_user_profile(username=HOMEASSISTANT_SYSTEM_USER)
    assert excinfo.value.translation_key == "username_taken"
    unchanged_user = await auth_manager.get_user(user.user_id)
    assert unchanged_user is not None
    assert unchanged_user.username == "renamer"


async def test_update_user_profile_keeps_an_existing_short_username(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that an account with a too short username can still save its profile."""
    user = await auth_manager.create_user(username="x")
    set_current_user(user)

    for username, display_name in (("x", "Ex"), ("X", "Ex Again")):
        updated_user = await auth_manager.update_user_profile(
            username=username, display_name=display_name
        )
        assert updated_user.username == "x"
        assert updated_user.display_name == display_name


async def test_update_user_profile_renames_a_user(auth_manager: AuthenticationManager) -> None:
    """Test that a user can take a free username, which is stored normalized."""
    user = await auth_manager.create_user(username="oldname")
    set_current_user(user)

    updated_user = await auth_manager.update_user_profile(username=" NewName ")

    assert updated_user.username == "newname"
    assert await auth_manager.get_user_by_username("oldname") is None


async def test_update_user_profile_clears_the_display_name_and_avatar(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that a user can clear its display name and avatar url with an empty value."""
    user = await auth_manager.create_user(
        username="clearer", display_name="Clearer", avatar_url="https://example.com/a.jpg"
    )
    set_current_user(user)

    updated_user = await auth_manager.update_user_profile(display_name="")
    assert updated_user.display_name is None
    assert updated_user.avatar_url == "https://example.com/a.jpg"

    updated_user = await auth_manager.update_user_profile(avatar_url="")
    assert updated_user.display_name is None
    assert updated_user.avatar_url is None

    stored_user = await auth_manager.get_user(user.user_id)
    assert stored_user is not None
    assert stored_user.display_name is None
    assert stored_user.avatar_url is None


async def test_update_user_profile_without_changes_keeps_the_profile(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that an update without any fields leaves the profile as it is."""
    user = await auth_manager.create_user(
        username="keeper", display_name="Keeper", avatar_url="https://example.com/k.jpg"
    )
    set_current_user(user)

    updated_user = await auth_manager.update_user_profile()

    assert updated_user.username == "keeper"
    assert updated_user.display_name == "Keeper"
    assert updated_user.avatar_url == "https://example.com/k.jpg"


async def test_get_user_tokens(auth_manager: AuthenticationManager) -> None:
    """
    Test getting user's tokens.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="tokensuser", role=UserRole.USER)
    set_current_user(user)

    # Create some tokens
    await auth_manager.create_token(user, "Device 1", is_long_lived=False)
    await auth_manager.create_token(user, "Device 2", is_long_lived=True)

    # Get user tokens
    tokens = await auth_manager.get_user_tokens(user.user_id)

    assert len(tokens) == 2
    token_names = [t.name for t in tokens]
    assert "Device 1" in token_names
    assert "Device 2" in token_names


async def test_get_user_tokens_returns_newest_first(auth_manager: AuthenticationManager) -> None:
    """
    Test that the token listing is capped to the newest tokens instead of the oldest.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="tokenorderuser", role=UserRole.USER)
    set_current_user(user)

    # fill the table past the listing cap, all older than the token created below
    now = utc()
    for index in range(TOKEN_LIST_LIMIT):
        await auth_manager.database.insert(
            "auth_tokens",
            {
                "token_id": f"old-token-{index}",
                "user_id": user.user_id,
                "token_hash": f"old-hash-{index}",
                "name": f"Old Device {index}",
                "created_at": (now - timedelta(hours=index + 1)).isoformat(),
                "expires_at": (now + timedelta(days=TOKEN_SHORT_LIVED_EXPIRATION)).isoformat(),
                "is_long_lived": 0,
            },
        )
    await auth_manager.create_token(user, "Newest Device", is_long_lived=True)

    tokens = await auth_manager.get_user_tokens(user.user_id)

    assert len(tokens) == TOKEN_LIST_LIMIT
    assert tokens[0].name == "Newest Device"
    # the oldest row is the one that fell off the page, not the newest
    assert f"Old Device {TOKEN_LIST_LIMIT - 1}" not in [token.name for token in tokens]


async def test_cleanup_expired_tokens(auth_manager: AuthenticationManager) -> None:
    """
    Test that the periodic cleanup removes only expired short-lived tokens.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="prunetokensuser", role=UserRole.USER)
    await auth_manager.create_token(user, "Valid", is_long_lived=False)
    long_lived_token = await auth_manager.create_token(user, "Long Lived", is_long_lived=True)
    expired_token = await auth_manager.create_token(user, "Expired", is_long_lived=False)
    capped_token = await auth_manager.create_token(user, "Past Cap", is_long_lived=False)

    now = utc()
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": auth_manager.jwt_helper.get_token_id(expired_token)},
        {"expires_at": (now - timedelta(days=1)).isoformat()},
    )
    # renewed late in its life, so its sliding expiry outlives the absolute lifetime cap
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": auth_manager.jwt_helper.get_token_id(capped_token)},
        {
            "created_at": (now - timedelta(days=TOKEN_ABSOLUTE_MAX_EXPIRATION + 1)).isoformat(),
            "expires_at": (now + timedelta(days=TOKEN_SHORT_LIVED_EXPIRATION)).isoformat(),
        },
    )
    # an expired long-lived token stays listed so the user can still see and revoke it
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": auth_manager.jwt_helper.get_token_id(long_lived_token)},
        {"expires_at": (now - timedelta(days=1)).isoformat()},
    )

    await auth_manager._cleanup_expired_tokens()

    remaining = await auth_manager.database.get_rows("auth_tokens", {"user_id": user.user_id})
    assert {row["name"] for row in remaining} == {"Valid", "Long Lived"}


async def test_periodic_cleanup_schedules_token_sweep(
    auth_manager: AuthenticationManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test that the periodic cleanup scheduler runs the token sweep, not just the join codes.

    :param auth_manager: AuthenticationManager instance.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    user = await auth_manager.create_user(username="scheduledsweepuser", role=UserRole.USER)
    expired_token = await auth_manager.create_token(user, "Expired", is_long_lived=False)
    token_id = auth_manager.jwt_helper.get_token_id(expired_token)
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": token_id},
        {"expires_at": (utc() - timedelta(days=1)).isoformat()},
    )

    # capture what gets scheduled instead of racing the eagerly started tasks
    scheduled: list[Any] = []

    def _capture(target: Any, *_args: Any, **_kwargs: Any) -> None:
        scheduled.append(target)

    monkeypatch.setattr(auth_manager.mass, "create_task", _capture)
    monkeypatch.setattr(auth_manager.mass, "call_later", lambda *_args, **_kwargs: None)

    auth_manager._schedule_periodic_cleanup()
    for coro in scheduled:
        await coro

    assert await auth_manager.database.get_row("auth_tokens", {"token_id": token_id}) is None


async def test_get_login_providers(auth_manager: AuthenticationManager) -> None:
    """
    Test getting available login providers.

    :param auth_manager: AuthenticationManager instance.
    """
    providers = await auth_manager.get_login_providers()

    assert len(providers) > 0
    assert any(p["provider_id"] == "builtin" for p in providers)


class _FakeHassProvider:
    """Minimal stand-in for the Home Assistant provider."""

    domain = "hass"
    available = True

    def __init__(self, url: str | None) -> None:
        self._url = url

    @property
    def url(self) -> str | None:
        """Return the configured Home Assistant URL, or None if not configured."""
        return self._url


async def test_get_login_providers_with_ha_provider(
    auth_manager: AuthenticationManager, mass_minimal: MusicAssistant
) -> None:
    """
    Test that the HA OAuth login provider is registered when the HA provider has a URL.

    :param auth_manager: AuthenticationManager instance.
    :param mass_minimal: Minimal MusicAssistant instance.
    """
    mass_minimal._providers["hass"] = _FakeHassProvider("http://homeassistant.local:8123")  # type: ignore[assignment]

    providers = await auth_manager.get_login_providers()

    assert any(p["provider_id"] == "homeassistant" for p in providers)


async def test_get_login_providers_ha_provider_without_url(
    auth_manager: AuthenticationManager, mass_minimal: MusicAssistant
) -> None:
    """
    Test that a HA provider without a URL does not break the login providers endpoint.

    Regression test for the HA provider storing its URL in setup data instead of
    config: builtin login must remain available and the endpoint must not raise.

    :param auth_manager: AuthenticationManager instance.
    :param mass_minimal: Minimal MusicAssistant instance.
    """
    mass_minimal._providers["hass"] = _FakeHassProvider(None)  # type: ignore[assignment]

    providers = await auth_manager.get_login_providers()

    assert any(p["provider_id"] == "builtin" for p in providers)
    assert not any(p["provider_id"] == "homeassistant" for p in providers)


@pytest.fixture
def oauth_provider(auth_manager: AuthenticationManager) -> MagicMock:
    """
    Register a stub OAuth login provider as "oauth" on the auth manager.

    :param auth_manager: AuthenticationManager instance.
    """
    provider = MagicMock(requires_redirect=True)
    provider.get_authorization_url = AsyncMock(return_value="https://idp.example.com/authorize")
    auth_manager.login_providers["oauth"] = provider
    return provider


@pytest.mark.parametrize("return_url", ["javascript:alert(1)", "https:///no-host"])
async def test_get_auth_url_rejects_invalid_return_url(
    auth_manager: AuthenticationManager, oauth_provider: MagicMock, return_url: str
) -> None:
    """Test that an invalid return_url is rejected without asking the provider."""
    result = await auth_manager.get_auth_url("oauth", return_url)

    assert result == {"authorization_url": None, "error": "Invalid return_url"}
    oauth_provider.get_authorization_url.assert_not_called()


@pytest.mark.parametrize(
    "return_url", ["https://music.example.com/#/home", "musicassistant://auth/callback"]
)
async def test_get_auth_url_passes_valid_return_url(
    auth_manager: AuthenticationManager, oauth_provider: MagicMock, return_url: str
) -> None:
    """Test that a valid return_url is passed to the provider and its URL is returned."""
    result = await auth_manager.get_auth_url("oauth", return_url)

    assert result == {"authorization_url": "https://idp.example.com/authorize"}
    oauth_provider.get_authorization_url.assert_awaited_once_with(ANY, return_url)


@pytest.mark.parametrize(
    ("external_url", "return_url", "expected_callback_base"),
    [
        (None, "https://ma.example.com/#/home", "http://192.168.1.10:8095"),
        (None, "https://app.music-assistant.io/#/home", "http://192.168.1.10:8095"),
        ("https://ma.example.com", None, "http://192.168.1.10:8095"),
        ("https://ma.example.com", "http://192.168.1.10:8095/#/home", "http://192.168.1.10:8095"),
        ("https://ma.example.com", "https://ma.example.com/#/home", "https://ma.example.com"),
        ("https://example.com/ma", "https://example.com/ma/#/home", "https://example.com/ma"),
        (
            "https://ma.example.com",
            "https://app.music-assistant.io/#/home",
            "https://ma.example.com",
        ),
        ("https://ma.example.com", "https://other.example.com/#/home", "http://192.168.1.10:8095"),
    ],
    ids=[
        "no_external_url",
        "remote_app_without_external_url",
        "no_return_url",
        "local_return_url",
        "external_url_return_url",
        "external_url_with_path",
        "remote_app",
        "other_origin",
    ],
)
async def test_get_authorization_url_picks_callback_base(
    auth_manager: AuthenticationManager,
    oauth_provider: MagicMock,
    external_url: str | None,
    return_url: str | None,
    expected_callback_base: str,
) -> None:
    """
    Test that the OAuth callback is on the External URL for sign-ins started there or in the app.

    :param external_url: The configured External URL.
    :param return_url: The URL the sign-in returns to.
    :param expected_callback_base: The server URL the callback is expected on.
    """
    with (
        patch.object(
            WebserverController,
            "base_url",
            new_callable=PropertyMock,
            return_value="http://192.168.1.10:8095",
        ),
        patch.object(
            WebserverController,
            "external_url",
            new_callable=PropertyMock,
            return_value=external_url,
        ),
    ):
        await auth_manager.get_authorization_url("oauth", return_url)

    oauth_provider.get_authorization_url.assert_awaited_once_with(
        f"{expected_callback_base}/auth/callback?provider_id=oauth", return_url
    )


@pytest.mark.parametrize(
    ("external_url", "path", "headers", "expected_callback_base"),
    [
        (
            "https://ma.example.com",
            "/ws",
            {"Host": "192.168.1.10:8095"},
            "http://192.168.1.10:8095",
        ),
        ("https://ma.example.com", "/ws", {"Host": "ma.example.com"}, "https://ma.example.com"),
        (
            "https://ma.example.com",
            "/ws",
            {"Host": "127.0.0.1:8095", "X-Forwarded-Host": "MA.example.com"},
            "https://ma.example.com",
        ),
        (
            "https://ma.example.com",
            "/ws?webrtc_session_id=abc",
            {"Host": "127.0.0.1:8095"},
            "https://ma.example.com",
        ),
        (None, "/ws?webrtc_session_id=abc", {"Host": "127.0.0.1:8095"}, "http://192.168.1.10:8095"),
    ],
    ids=[
        "local",
        "external_url",
        "external_url_forwarded_host",
        "remote_access",
        "remote_access_without_external_url",
    ],
)
async def test_get_authorization_url_picks_callback_base_for_app(
    auth_manager: AuthenticationManager,
    oauth_provider: MagicMock,
    external_url: str | None,
    path: str,
    headers: dict[str, str],
    expected_callback_base: str,
) -> None:
    """
    Test that an app sign-in gets its callback on the External URL when it connected through it.

    :param external_url: The configured External URL.
    :param path: The websocket request path the app connected on.
    :param headers: The websocket request headers.
    :param expected_callback_base: The server URL the callback is expected on.
    """
    return_url = "musicassistant://auth/callback"
    request = make_mocked_request("GET", path, headers=headers, app=web.Application())
    client = WebsocketClientHandler(auth_manager.webserver, request)
    auth_manager.webserver.register_websocket_client(client)
    set_current_client_id(client.client_id)
    try:
        with (
            patch.object(
                WebserverController,
                "base_url",
                new_callable=PropertyMock,
                return_value="http://192.168.1.10:8095",
            ),
            patch.object(
                WebserverController,
                "external_url",
                new_callable=PropertyMock,
                return_value=external_url,
            ),
        ):
            await auth_manager.get_authorization_url("oauth", return_url)
    finally:
        set_current_client_id(None)

    oauth_provider.get_authorization_url.assert_awaited_once_with(
        f"{expected_callback_base}/auth/callback?provider_id=oauth", return_url
    )


async def test_create_user_with_api(auth_manager: AuthenticationManager) -> None:
    """
    Test creating user via API command.

    :param auth_manager: AuthenticationManager instance.
    """
    # Create admin user and set as current
    admin = await auth_manager.create_user(username="apiadmin", role=UserRole.ADMIN)
    set_current_user(admin)

    # Create user via API
    user = await auth_manager.create_user_with_api(
        username="apiuser",
        password="password123",
        role="user",
        display_name="API User",
    )

    assert user is not None
    assert user.username == "apiuser"
    assert user.role == UserRole.USER
    assert user.display_name == "API User"


async def test_create_user_api_validation(auth_manager: AuthenticationManager) -> None:
    """
    Test validation in create_user_with_api.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="validadmin", role=UserRole.ADMIN)
    set_current_user(admin)

    # Test username too short
    with pytest.raises(InvalidDataError, match="Username must be at least 2 characters") as excinfo:
        await auth_manager.create_user_with_api(
            username="a",
            password="password123",
        )
    assert excinfo.value.translation_key == "username_too_short"

    # Test 2-character username is accepted (minimum allowed)
    user_2char = await auth_manager.create_user_with_api(
        username="ab",
        password="password123",
    )
    assert user_2char.username == "ab"

    # Test password too short
    with pytest.raises(InvalidDataError, match="Password must be at least 8 characters"):
        await auth_manager.create_user_with_api(
            username="validuser",
            password="short",
        )


async def test_create_user_api_refuses_taken_username(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that creating a user refuses a username another account has, also a disabled one."""
    admin = await auth_manager.create_user(username="takenadmin", role=UserRole.ADMIN)
    set_current_user(admin)
    await auth_manager.create_user_with_api(username="taken", password="password123")
    disabled = await auth_manager.create_user_with_api(username="gone", password="password123")
    await auth_manager.disable_user(disabled.user_id)

    for username in (" Taken ", "gone"):
        with pytest.raises(InvalidDataError) as excinfo:
            await auth_manager.create_user_with_api(username=username, password="password123")
        assert excinfo.value.translation_key == "username_taken"


async def test_update_user_profile_refuses_taken_username(
    auth_manager: AuthenticationManager,
) -> None:
    """Test that renaming a user refuses a username another account has."""
    admin = await auth_manager.create_user(username="renameadmin", role=UserRole.ADMIN)
    set_current_user(admin)
    await auth_manager.create_user_with_api(username="taken", password="password123")
    user = await auth_manager.create_user_with_api(username="renamer", password="password123")

    with pytest.raises(InvalidDataError) as excinfo:
        await auth_manager.update_user_profile(
            user_id=user.user_id, username="Taken", role=UserRole.ADMIN
        )
    assert excinfo.value.translation_key == "username_taken"
    # the refused update leaves the other fields untouched
    unchanged = await auth_manager.get_user(user.user_id)
    assert unchanged is not None
    assert unchanged.role == UserRole.USER

    # the user's own name in another case is not taken
    renamed = await auth_manager.update_user_profile(user_id=user.user_id, username="Renamer")
    assert renamed.username == "renamer"


async def test_logout(auth_manager: AuthenticationManager) -> None:
    """
    Test logout functionality.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="logoutuser", role=UserRole.USER)
    token = await auth_manager.create_token(user, "Logout Test", is_long_lived=False)

    # Set current user and token
    set_current_user(user)
    set_current_token(token)

    # Token should work before logout
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is not None

    # Logout
    await auth_manager.logout()

    # Token should not work after logout
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is None


async def test_token_sliding_expiration(auth_manager: AuthenticationManager) -> None:
    """
    Test that short-lived tokens auto-renew on use.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="slideuser", role=UserRole.USER)
    token = await auth_manager.create_token(user, "Slide Test", is_long_lived=False)

    # Get initial expiration
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None
    initial_expires_at = token_row["expires_at"]

    # Use the token (authenticate)
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is not None

    # Check that expiration was updated
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None
    updated_expires_at = token_row["expires_at"]

    # Expiration should have been extended
    assert updated_expires_at != initial_expires_at


async def test_long_lived_token_no_auto_renewal(auth_manager: AuthenticationManager) -> None:
    """
    Test that long-lived tokens do NOT auto-renew on use.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="longuser", role=UserRole.USER)
    token = await auth_manager.create_token(user, "Long Test", is_long_lived=True)

    # Get initial expiration
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None
    initial_expires_at = token_row["expires_at"]

    # Use the token (authenticate)
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is not None

    # Check that expiration was NOT updated
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None
    updated_expires_at = token_row["expires_at"]

    # Expiration should remain the same for long-lived tokens
    assert updated_expires_at == initial_expires_at


async def test_long_lived_token_default_is_one_year() -> None:
    """Test that the long-lived token default lifetime is 365 days."""
    assert TOKEN_LONG_LIVED_EXPIRATION == 365


async def test_token_absolute_max_lifetime(auth_manager: AuthenticationManager) -> None:
    """
    Test that a short-lived token past its absolute max lifetime cannot be renewed.

    The sliding window keeps a session alive on use, but a token created longer than
    the absolute maximum ago must be rejected regardless of the sliding expiration.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="absmaxuser", role=UserRole.USER)
    token = await auth_manager.create_token(user, "Abs Max Test", is_long_lived=False)

    token_hash = hashlib.sha256(token.encode()).hexdigest()
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None

    # Created past the absolute max but with a future sliding expires_at, so only the cap can reject it.
    created_at = utc() - timedelta(days=TOKEN_ABSOLUTE_MAX_EXPIRATION + 1)
    future_expires = utc() + timedelta(days=TOKEN_SHORT_LIVED_EXPIRATION)
    await auth_manager.database.update(
        "auth_tokens",
        {"token_id": token_row["token_id"]},
        {"created_at": created_at.isoformat(), "expires_at": future_expires.isoformat()},
    )

    # Token must be rejected and the row deleted.
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is None

    deleted_row = await auth_manager.database.get_row(
        "auth_tokens", {"token_id": token_row["token_id"]}
    )
    assert deleted_row is None


async def test_legacy_token_absolute_max_lifetime(auth_manager: AuthenticationManager) -> None:
    """
    Test that the absolute max lifetime is also enforced on the legacy hash-token path.

    Legacy (non-JWT) tokens authenticate via a hash lookup that shares the same cap logic,
    so a hash token created past the absolute maximum must be rejected and its row deleted.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="legacyabsmax", role=UserRole.USER)

    # A non-JWT token string forces the legacy hash-based lookup path.
    raw_token = "legacy-hash-token-absmax"
    token_id = "legacy-absmax-token-id"
    # Created past the absolute max but with a future sliding expires_at, so only the cap can reject it.
    created_at = utc() - timedelta(days=TOKEN_ABSOLUTE_MAX_EXPIRATION + 1)
    future_expires = utc() + timedelta(days=TOKEN_SHORT_LIVED_EXPIRATION)
    await auth_manager.database.insert(
        "auth_tokens",
        {
            "token_id": token_id,
            "user_id": user.user_id,
            "token_hash": hashlib.sha256(raw_token.encode()).hexdigest(),
            "name": "Legacy Abs Max Test",
            "created_at": created_at.isoformat(),
            "expires_at": future_expires.isoformat(),
            "is_long_lived": 0,
        },
    )

    # Token must be rejected and the row deleted.
    assert await auth_manager.authenticate_with_token(raw_token) is None
    assert await auth_manager.database.get_row("auth_tokens", {"token_id": token_id}) is None


async def test_revoke_tokens_for_user_persists(auth_manager: AuthenticationManager) -> None:
    """
    Test that revoke_tokens_for_user commits so the tokens no longer authenticate.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="guestrevoke", role=UserRole.GUEST)
    token = await auth_manager.create_token(user, "Guest Token", is_long_lived=False)

    # Token works before revocation
    assert await auth_manager.authenticate_with_token(token) is not None

    revoked = await auth_manager.revoke_tokens_for_user(user)
    assert revoked == 1

    # Reopen the raw connection to roll back any uncommitted tx: an uncommitted DELETE would resurrect the row.
    await auth_manager.database._db.close()
    await auth_manager.database.setup()

    token_hash = hashlib.sha256(token.encode()).hexdigest()
    assert await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash}) is None
    assert await auth_manager.authenticate_with_token(token) is None


async def test_short_lived_jwt_exp_carries_absolute_max(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that a short-lived JWT's exp claim equals the absolute max lifetime.

    The database expires_at enforces the sliding idle window; an exp claim shorter
    than the absolute max would cut off active sessions before renewal can happen.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="jwtexpuser", role=UserRole.USER)
    token = await auth_manager.create_token(user, "JWT Exp Test", is_long_lived=False)

    token_hash = hashlib.sha256(token.encode()).hexdigest()
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None
    created_at = datetime.fromisoformat(token_row["created_at"])

    payload = auth_manager.jwt_helper.decode_token(token, verify_exp=False)
    expected = created_at + timedelta(days=TOKEN_ABSOLUTE_MAX_EXPIRATION)
    assert payload["exp"] == int(expected.timestamp())

    # The database keeps the shorter sliding window as source of truth
    expires_at = datetime.fromisoformat(token_row["expires_at"])
    assert expires_at - created_at == timedelta(days=TOKEN_SHORT_LIVED_EXPIRATION)


async def test_guest_token_fixed_short_lifetime(auth_manager: AuthenticationManager) -> None:
    """
    Test that guest tokens get a short fixed lifetime and never renew on use.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="guestexpiry", role=UserRole.GUEST)
    token = await auth_manager.create_token(user, "Guest Session", is_long_lived=False)

    token_hash = hashlib.sha256(token.encode()).hexdigest()
    token_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert token_row is not None
    created_at = datetime.fromisoformat(token_row["created_at"])
    expires_at = datetime.fromisoformat(token_row["expires_at"])
    assert expires_at - created_at == timedelta(days=TOKEN_GUEST_EXPIRATION)

    # The JWT exp claim must match the fixed window, not the absolute max
    payload = auth_manager.jwt_helper.decode_token(token, verify_exp=False)
    assert payload["exp"] == int(expires_at.timestamp())

    # Authenticating must not extend the expiration (no sliding window for guests)
    assert await auth_manager.authenticate_with_token(token) is not None
    updated_row = await auth_manager.database.get_row("auth_tokens", {"token_hash": token_hash})
    assert updated_row is not None
    assert updated_row["expires_at"] == token_row["expires_at"]


async def test_username_case_insensitive_creation(auth_manager: AuthenticationManager) -> None:
    """
    Test that usernames are normalized to lowercase on creation.

    :param auth_manager: AuthenticationManager instance.
    """
    # Create user with mixed case username
    user = await auth_manager.create_user(
        username="TestUser",
        role=UserRole.USER,
        display_name="Test User",
    )

    # Username should be stored in lowercase
    assert user.username == "testuser"


async def test_username_case_insensitive_duplicate_prevention(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that duplicate usernames with different cases are prevented.

    :param auth_manager: AuthenticationManager instance.
    """
    # Create user with lowercase username
    await auth_manager.create_user(username="admin", role=UserRole.USER)

    # Try to create user with same username but different case should fail
    # (SQLite UNIQUE constraint violation)
    with pytest.raises(IntegrityError, match="UNIQUE constraint failed"):
        await auth_manager.create_user(username="Admin", role=UserRole.USER)


async def test_username_case_insensitive_login(auth_manager: AuthenticationManager) -> None:
    """
    Test that login works with any case variation of username.

    :param auth_manager: AuthenticationManager instance.
    """
    builtin_provider = auth_manager.login_providers.get("builtin")
    assert builtin_provider is not None
    assert isinstance(builtin_provider, BuiltinLoginProvider)

    # Create user with lowercase username
    await builtin_provider.create_user_with_password(
        username="testadmin",
        password="SecurePassword123",
        role=UserRole.ADMIN,
    )

    # Test login with lowercase
    result = await auth_manager.authenticate_with_credentials(
        "builtin",
        {"username": "testadmin", "password": "SecurePassword123"},
    )
    assert result.success is True
    assert result.user is not None
    assert result.user.username == "testadmin"

    # Test login with uppercase
    result = await auth_manager.authenticate_with_credentials(
        "builtin",
        {"username": "TESTADMIN", "password": "SecurePassword123"},
    )
    assert result.success is True
    assert result.user is not None
    assert result.user.username == "testadmin"

    # Test login with mixed case
    result = await auth_manager.authenticate_with_credentials(
        "builtin",
        {"username": "TestAdmin", "password": "SecurePassword123"},
    )
    assert result.success is True
    assert result.user is not None
    assert result.user.username == "testadmin"


async def test_username_case_insensitive_lookup(auth_manager: AuthenticationManager) -> None:
    """
    Test that user lookup by username is case-insensitive.

    :param auth_manager: AuthenticationManager instance.
    """
    # Create user with lowercase username
    created_user = await auth_manager.create_user(username="lookupuser", role=UserRole.USER)

    # Lookup with lowercase
    user1 = await auth_manager.get_user_by_username("lookupuser")
    assert user1 is not None
    assert user1.user_id == created_user.user_id

    # Lookup with uppercase
    user2 = await auth_manager.get_user_by_username("LOOKUPUSER")
    assert user2 is not None
    assert user2.user_id == created_user.user_id

    # Lookup with mixed case
    user3 = await auth_manager.get_user_by_username("LookUpUser")
    assert user3 is not None
    assert user3.user_id == created_user.user_id


async def test_username_update_normalizes(auth_manager: AuthenticationManager) -> None:
    """
    Test that updating username normalizes it to lowercase.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="originaluser", role=UserRole.USER)

    # Update username with mixed case
    updated_user = await auth_manager.update_user(user, username="UpdatedUser")

    # Username should be normalized to lowercase
    assert updated_user is not None
    assert updated_user.username == "updateduser"


async def test_link_user_to_provider_idempotent(auth_manager: AuthenticationManager) -> None:
    """
    Test that linking user to provider is idempotent.

    This tests the fix for the bug where re-linking a user would cause
    IntegrityError due to UNIQUE constraint on (provider_type, provider_user_id).

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="hauser", role=UserRole.USER)

    # Link user to Home Assistant provider for the first time
    link1 = await auth_manager.link_user_to_provider(
        user,
        AuthProviderType.HOME_ASSISTANT,
        "ha_user_456",
    )

    assert link1 is not None
    assert link1.user_id == user.user_id
    assert link1.provider_type == AuthProviderType.HOME_ASSISTANT
    assert link1.provider_user_id == "ha_user_456"

    # Linking the same user again should return existing link without error
    link2 = await auth_manager.link_user_to_provider(
        user,
        AuthProviderType.HOME_ASSISTANT,
        "ha_user_456",
    )

    assert link2 is not None
    assert link2.link_id == link1.link_id  # Should be same link
    assert link2.user_id == user.user_id
    assert link2.provider_type == AuthProviderType.HOME_ASSISTANT
    assert link2.provider_user_id == "ha_user_456"


async def test_ingress_auth_existing_username(auth_manager: AuthenticationManager) -> None:
    """
    Test HA ingress auth when username exists but isn't linked to HA provider.

    This tests the scenario where a user is created during setup, and then
    tries to login via HA ingress with the same username.

    :param auth_manager: AuthenticationManager instance.
    """
    # Simulate user created during initial setup
    existing_user = await auth_manager.create_user(
        username="admin",
        role=UserRole.ADMIN,
        display_name="Admin User",
    )

    # Now simulate HA ingress trying to auto-create a user with same username
    # This should find the existing user and link it instead of creating new one
    user = await auth_manager.get_user_by_username("admin")
    assert user is not None
    assert user.user_id == existing_user.user_id

    # Link the existing user to HA provider (what ingress flow would do)
    link = await auth_manager.link_user_to_provider(
        user,
        AuthProviderType.HOME_ASSISTANT,
        "ha_admin_123",
    )

    assert link is not None
    assert link.user_id == existing_user.user_id

    # Verify we can retrieve user by provider link
    retrieved_user = await auth_manager.get_user_by_provider_link(
        AuthProviderType.HOME_ASSISTANT,
        "ha_admin_123",
    )

    assert retrieved_user is not None
    assert retrieved_user.user_id == existing_user.user_id
    assert retrieved_user.username == "admin"


# ==================== Join Code Tests ====================


async def test_generate_join_code(auth_manager: AuthenticationManager) -> None:
    """
    Test generating a join code for a user.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="joincodeuser", role=UserRole.GUEST)

    code, expires_at = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
        max_uses=0,
        device_name="Test Device",
    )

    assert code is not None
    assert len(code) == JOIN_CODE_LENGTH
    assert code.isalnum()
    assert expires_at is not None
    assert expires_at > utc()


async def test_get_join_code_expiry(auth_manager: AuthenticationManager) -> None:
    """
    Test looking up the expiry for a specific active join code.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="joinexpiryuser", role=UserRole.GUEST)

    code, expires_at = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
    )

    assert await auth_manager.get_join_code_expiry(code, user) == expires_at
    assert await auth_manager.get_join_code_expiry(code.lower(), user) == expires_at
    assert await auth_manager.get_join_code_expiry("BADCODE", user) is None


async def test_get_join_code_expiry_requires_matching_user(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that join code expiry lookup can be scoped to a specific user.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="joinexpiryowner", role=UserRole.GUEST)
    other_user = await auth_manager.create_user(
        username="joinexpiryother",
        role=UserRole.GUEST,
    )

    code, expires_at = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
    )

    assert await auth_manager.get_join_code_expiry(code, user) == expires_at
    assert await auth_manager.get_join_code_expiry(code) == expires_at
    assert await auth_manager.get_join_code_expiry(code, other_user) is None


async def test_get_join_code_expiry_expired(auth_manager: AuthenticationManager) -> None:
    """
    Test that expired join codes have no active expiry.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="joinexpiryexpired", role=UserRole.GUEST)

    code, _ = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
    )
    code_row = await auth_manager.database.get_row("join_codes", {"code": code})
    assert code_row is not None

    past_time = utc() - timedelta(hours=1)
    await auth_manager.database.update(
        "join_codes",
        {"code_id": code_row["code_id"]},
        {"expires_at": past_time.isoformat()},
    )

    assert await auth_manager.get_join_code_expiry(code, user) is None


async def test_generate_join_code_non_guest_rejected(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test that generating a join code for non-guest users is rejected.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="joinadmin", role=UserRole.ADMIN)
    user = await auth_manager.create_user(username="joinuser", role=UserRole.USER)

    with pytest.raises(ValueError, match="guest accounts"):
        await auth_manager.generate_join_code(user=admin)

    with pytest.raises(ValueError, match="guest accounts"):
        await auth_manager.generate_join_code(user=user)


async def test_exchange_join_code(auth_manager: AuthenticationManager) -> None:
    """
    Test exchanging a valid join code for a JWT token.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="exchangeuser", role=UserRole.GUEST)

    code, _ = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
        device_name="Exchange Test",
    )

    # Exchange code for token
    token = await auth_manager._exchange_join_code(code)

    assert token is not None
    assert len(token) > 0

    # Verify token works for authentication
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is not None
    assert authenticated_user.user_id == user.user_id
    assert authenticated_user.username == user.username


async def test_exchange_join_code_case_insensitive(auth_manager: AuthenticationManager) -> None:
    """
    Test that join codes are case-insensitive.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="caseuser", role=UserRole.GUEST)

    code, _ = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
    )

    # Exchange with lowercase version
    token = await auth_manager._exchange_join_code(code.lower())
    assert token is not None

    # Verify token works
    authenticated_user = await auth_manager.authenticate_with_token(token)
    assert authenticated_user is not None
    assert authenticated_user.user_id == user.user_id


async def test_exchange_join_code_invalid(auth_manager: AuthenticationManager) -> None:
    """
    Test that invalid join codes are rejected.

    :param auth_manager: AuthenticationManager instance.
    """
    token = await auth_manager._exchange_join_code("INVALID")
    assert token is None


async def test_exchange_join_code_expired(auth_manager: AuthenticationManager) -> None:
    """
    Test that expired join codes are rejected.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="expiredcodeuser", role=UserRole.GUEST)

    code, _ = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
    )

    # Manually expire the code by updating expires_at in database
    code_row = await auth_manager.database.get_row("join_codes", {"code": code})
    assert code_row is not None

    past_time = utc() - timedelta(hours=1)
    await auth_manager.database.update(
        "join_codes",
        {"code_id": code_row["code_id"]},
        {"expires_at": past_time.isoformat()},
    )

    # Try to exchange expired code
    token = await auth_manager._exchange_join_code(code)
    assert token is None


async def test_exchange_join_code_max_uses(auth_manager: AuthenticationManager) -> None:
    """
    Test that join codes respect max_uses limit.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="maxusesuser", role=UserRole.GUEST)

    code, _ = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
        max_uses=2,  # Only allow 2 uses
    )

    # First use should succeed
    token1 = await auth_manager._exchange_join_code(code)
    assert token1 is not None

    # Second use should succeed
    token2 = await auth_manager._exchange_join_code(code)
    assert token2 is not None

    # Third use should fail (max_uses=2 exceeded)
    token3 = await auth_manager._exchange_join_code(code)
    assert token3 is None


async def test_exchange_join_code_unlimited_uses(auth_manager: AuthenticationManager) -> None:
    """
    Test that join codes with max_uses=0 have unlimited uses.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="unlimiteduser", role=UserRole.GUEST)

    code, _ = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
        max_uses=0,  # Unlimited
    )

    # Should be able to use multiple times
    for _ in range(5):
        token = await auth_manager._exchange_join_code(code)
        assert token is not None


async def test_revoke_join_codes_for_user(auth_manager: AuthenticationManager) -> None:
    """
    Test revoking join codes for a specific user.

    :param auth_manager: AuthenticationManager instance.
    """
    user1 = await auth_manager.create_user(username="revokeuser1", role=UserRole.GUEST)
    user2 = await auth_manager.create_user(username="revokeuser2", role=UserRole.GUEST)

    # Create codes for both users
    code1, _ = await auth_manager.generate_join_code(user=user1)
    code2, _ = await auth_manager.generate_join_code(user=user2)

    # Revoke codes for user1 only
    revoked_count = await auth_manager.revoke_join_codes(user1)
    assert revoked_count == 1

    # User1's code should no longer work
    token1 = await auth_manager._exchange_join_code(code1)
    assert token1 is None

    # User2's code should still work
    token2 = await auth_manager._exchange_join_code(code2)
    assert token2 is not None


async def test_authenticate_with_join_code_api(auth_manager: AuthenticationManager) -> None:
    """
    Test the public API endpoint for join code authentication.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(
        username="apijoincodeuser",
        role=UserRole.GUEST,
        display_name="API Guest",
    )

    code, _ = await auth_manager.generate_join_code(
        user=user,
        expires_in_hours=24,
    )

    # Call the API endpoint
    result = _as_sent(await auth_manager.exchange_join_code(code))

    assert result["success"] is True
    assert "access_token" in result
    assert result["user"]["user_id"] == user.user_id
    assert result["user"]["username"] == user.username
    assert result["user"]["role"] == "guest"


async def test_authenticate_with_join_code_api_invalid(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Test the API endpoint with invalid join code.

    :param auth_manager: AuthenticationManager instance.
    """
    result = _as_sent(await auth_manager.exchange_join_code("BADCODE"))

    assert result["success"] is False
    assert "error" in result
    assert "access_token" not in result


async def test_list_join_codes(auth_manager: AuthenticationManager) -> None:
    """
    Test listing active join codes (admin only).

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="listcodesadmin", role=UserRole.ADMIN)
    guest1 = await auth_manager.create_user(username="listguest1", role=UserRole.GUEST)
    guest2 = await auth_manager.create_user(username="listguest2", role=UserRole.GUEST)
    set_current_user(admin)

    # Create codes for both guests
    await auth_manager.generate_join_code(user=guest1)
    await auth_manager.generate_join_code(user=guest2)

    # List all codes
    codes = await auth_manager.list_join_codes()
    assert len(codes) == 2

    # List codes for specific user
    codes = await auth_manager.list_join_codes(user_id=guest1.user_id)
    assert len(codes) == 1
    assert codes[0]["user_id"] == guest1.user_id


async def test_revoke_join_code_api(auth_manager: AuthenticationManager) -> None:
    """
    Test revoking a specific join code by code_id (admin only).

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="revokecodeadmin", role=UserRole.ADMIN)
    guest = await auth_manager.create_user(username="revokeguest", role=UserRole.GUEST)
    set_current_user(admin)

    code, _ = await auth_manager.generate_join_code(user=guest)

    # Get the code_id from the database
    codes = await auth_manager.list_join_codes(user_id=guest.user_id)
    assert len(codes) == 1
    code_id = codes[0]["code_id"]

    # Revoke the specific code
    await auth_manager.revoke_join_code(code_id)

    # Code should no longer work
    token = await auth_manager._exchange_join_code(code)
    assert token is None

    # List should be empty
    codes = await auth_manager.list_join_codes(user_id=guest.user_id)
    assert len(codes) == 0


async def test_revoke_join_code_api_not_found(auth_manager: AuthenticationManager) -> None:
    """
    Test revoking a non-existent join code raises error.

    :param auth_manager: AuthenticationManager instance.
    """
    admin = await auth_manager.create_user(username="revokenotfound", role=UserRole.ADMIN)
    set_current_user(admin)

    with pytest.raises(InvalidDataError, match="Join code not found"):
        await auth_manager.revoke_join_code("nonexistent-code-id")


async def test_system_user_allowed_admin_commands(auth_manager: AuthenticationManager) -> None:
    """
    Test the temporary stable-branch exemption for the Home Assistant system user.

    :param auth_manager: AuthenticationManager instance.
    """
    system_user = await auth_manager.get_homeassistant_system_user()
    standard_user = await auth_manager.create_user(username="user_a", role=UserRole.USER)

    assert is_system_user_allowed_admin_command(system_user, "players/remove")
    assert is_system_user_allowed_admin_command(system_user, "config/players/remove")
    # the integration lists users to resolve the calling Home Assistant user
    assert is_system_user_allowed_admin_command(system_user, "auth/users")
    # other admin commands remain off limits for the system user
    assert not is_system_user_allowed_admin_command(system_user, "config/core/save")
    # regular users are not exempt
    assert not is_system_user_allowed_admin_command(standard_user, "auth/users")
    assert not is_system_user_allowed_admin_command(standard_user, "players/remove")


async def test_username_workaround(auth_manager: AuthenticationManager) -> None:
    """
    Test the temporary stable-branch username argument on listing commands.

    :param auth_manager: AuthenticationManager instance.
    """
    mass = auth_manager.mass
    system_user = await auth_manager.get_homeassistant_system_user()
    admin_user = await auth_manager.create_user(username="admin", role=UserRole.ADMIN)
    standard_user = await auth_manager.create_user(username="user_a", role=UserRole.USER)

    # no username argument present is a no-op and leaves other args untouched
    set_current_user(system_user)
    args: dict[str, str | int] = {"limit": 10}
    await resolve_username_workaround(mass, "music/tracks/library_items", args)
    assert args == {"limit": 10}
    assert get_current_user() == system_user

    # the system user may execute listing commands as another user
    args = {"limit": 10, "username": "user_a"}
    await resolve_username_workaround(mass, "music/tracks/library_items", args)
    assert args == {"limit": 10}
    assert get_current_user() == standard_user

    # admin users may do the same (also on music/search)
    set_current_user(admin_user)
    await resolve_username_workaround(mass, "music/search", {"username": "user_a"})
    assert get_current_user() == standard_user

    # the username argument is ignored on other commands
    set_current_user(system_user)
    args = {"username": "user_a"}
    await resolve_username_workaround(mass, "player_queues/items", args)
    assert args == {"username": "user_a"}
    assert get_current_user() == system_user

    # an unknown username must raise
    with pytest.raises(InvalidDataError):
        await resolve_username_workaround(mass, "music/search", {"username": "nobody"})

    # a regular user may not execute listing commands as another user
    set_current_user(standard_user)
    with pytest.raises(InsufficientPermissions):
        await resolve_username_workaround(mass, "music/search", {"username": "admin"})
    # but passing their own username is a no-op
    await resolve_username_workaround(mass, "music/search", {"username": "user_a"})
    assert get_current_user() == standard_user


async def test_join_code_length_at_least_12() -> None:
    """Verify join codes are long enough to resist brute force (security finding 7.3.2)."""
    assert JOIN_CODE_LENGTH >= 12


async def test_exchange_join_code_party_burst_not_throttled(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Verify a party-scale burst of bad codes does not throttle the shared bucket.

    All guests share one rate limit key, so a handful of mistyped or stale codes must
    never lock out the guests holding a valid one.

    :param auth_manager: AuthenticationManager instance.
    """
    user = await auth_manager.create_user(username="partyguest", role=UserRole.GUEST)
    code, _ = await auth_manager.generate_join_code(user=user, expires_in_hours=24, max_uses=0)

    for _ in range(30):
        result = await auth_manager.exchange_join_code("WRONGCODE123")
        assert result["success"] is False
        assert "invalid" in result["error"].lower()

    # A guest with a valid code still gets in.
    assert (await auth_manager.exchange_join_code(code))["success"] is True


async def test_exchange_join_code_rate_limited_at_ceiling(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Verify failed join code exchanges are still throttled once the ceiling is reached.

    :param auth_manager: AuthenticationManager instance.
    """
    _lower_join_code_ceiling(auth_manager)

    for _ in range(3):
        result = _as_sent(await auth_manager.exchange_join_code("WRONGCODE123"))
        assert result["success"] is False

    # The next attempt must be rejected for rate limiting, not just "invalid".
    result = _as_sent(await auth_manager.exchange_join_code("WRONGCODE123"))
    assert result["success"] is False
    assert "too many" in result["error"].lower()


async def test_join_code_ceiling_far_above_party_scale() -> None:
    """Verify the shipped ceiling leaves room for a large party's worth of failures."""
    # 100 devices retrying 5 times each must stay well inside the ceiling.
    assert JOIN_CODE_FAILURE_CEILING >= 2 * 100 * 5


async def test_exchange_join_code_rate_limit_concurrent_burst(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Verify concurrent failed exchanges cannot race past the rate limiter.

    Without serialization, parallel requests all pass the rate limit check
    before any of them records a failure, allowing brute-force bursts.

    :param auth_manager: AuthenticationManager instance.
    """
    _lower_join_code_ceiling(auth_manager)

    results = await asyncio.gather(
        *(auth_manager.exchange_join_code("WRONGCODE123") for _ in range(10))
    )

    assert all(result["success"] is False for result in results)
    # Only the first 3 attempts may reach the actual code check; the rest must be throttled.
    invalid_count = sum(1 for result in results if "invalid" in result["error"].lower())
    throttled_count = sum(1 for result in results if "too many" in result["error"].lower())
    assert invalid_count == 3
    assert throttled_count == 7


async def test_exchange_join_code_success_does_not_reset_rate_limit(
    auth_manager: AuthenticationManager,
) -> None:
    """
    Verify a successful exchange does not clear the failed-attempt counter.

    The rate limit key is shared by every caller, so clearing on success would let an
    attacker holding any valid code reset the counter at will and bypass throttling.

    :param auth_manager: AuthenticationManager instance.
    """
    _lower_join_code_ceiling(auth_manager)
    user = await auth_manager.create_user(username="norstuser", role=UserRole.GUEST)
    code, _ = await auth_manager.generate_join_code(user=user, expires_in_hours=24, max_uses=0)

    # A couple of failures, still below the throttle threshold.
    for _ in range(2):
        assert (_as_sent(await auth_manager.exchange_join_code("NOPE12345678")))["success"] is False

    # A valid exchange still succeeds but must not wipe the counter.
    assert (_as_sent(await auth_manager.exchange_join_code(code)))["success"] is True

    # The third failure trips the threshold, throttling further attempts.
    assert (_as_sent(await auth_manager.exchange_join_code("NOPE12345678")))["success"] is False
    result = _as_sent(await auth_manager.exchange_join_code(code))
    assert result["success"] is False
    assert "too many" in result["error"].lower()


async def test_login_rate_limiter_default_tiers_unchanged() -> None:
    """Verify the interactive login path keeps its progressive delays."""
    limiter = LoginRateLimiter()

    expected = {2: 0, 3: 30, 5: 30, 6: 60, 9: 60, 10: 120, 14: 120, 15: 300, 40: 300}
    recorded = 0
    for count, delay in sorted(expected.items()):
        while recorded < count:
            await limiter.record_failed_attempt("someuser")
            recorded += 1
        assert limiter.get_delay("someuser") == delay


async def test_login_rate_limiter_single_tier_is_a_flat_ceiling() -> None:
    """Verify a one-tier limiter stays free below the ceiling, then applies a flat delay."""
    limiter = LoginRateLimiter(delay_tiers=((4, 60),))

    for _ in range(3):
        await limiter.record_failed_attempt("shared")
        assert limiter.get_delay("shared") == 0

    await limiter.record_failed_attempt("shared")
    assert limiter.get_delay("shared") == 60
    await limiter.record_failed_attempt("shared")
    assert limiter.get_delay("shared") == 60


async def test_default_login_delay_tiers_ascending() -> None:
    """Verify the default tiers are ordered, since get_delay takes the highest match."""
    counts = [count for count, _ in DEFAULT_LOGIN_DELAY_TIERS]
    delays = [delay for _, delay in DEFAULT_LOGIN_DELAY_TIERS]
    assert counts == sorted(counts)
    assert delays == sorted(delays)


def _lower_join_code_ceiling(auth_manager: AuthenticationManager, ceiling: int = 3) -> None:
    """
    Swap in a join code rate limiter with a low ceiling so throttling is reachable in a test.

    :param auth_manager: AuthenticationManager instance to patch.
    :param ceiling: Failure count at which the cooldown starts applying.
    """
    auth_manager._join_code_rate_limiter = LoginRateLimiter(
        delay_tiers=((ceiling, JOIN_CODE_COOLDOWN_SECONDS),),
        warn_threshold=ceiling,
        alert_threshold=ceiling * 2,
        subject="rate limit key",
    )
